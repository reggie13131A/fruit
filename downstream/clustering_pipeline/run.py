from __future__ import annotations

import argparse
import json
import os
import re
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from downstream.downstream_utils import load_pretrained_backbone
from downstream.fruit_dataset import FruitOriginal

from .cluster import ClusterResult, ClustererFactory
from .clustering_utils import (
    ExperimentRecord,
    WeightedMetricsAccumulator,
    align_clusters_by_hungarian,
    ensure_dir,
    pretty_print_metrics,
    print_experiment_header,
    save_json,
    set_global_seed,
    summarize_records,
)
from .dimension_reduction import ReducerFactory
from .feature_extraction import ExtractedFeatures, build_eval_transform, extract_features
from .visualization import VisualizationManager


@dataclass
class DataConfig:
    data_root: str = "/home/xyc/GNN_FFFFFF/base/GT/datasets/FruitsOriginal"
    quality_mode: str = "binary"
    batch_size: int = 128
    num_workers: int = 4
    resize_size: int = 256
    crop_size: int = 224
    return_path: bool = False
    verbose: bool = True


@dataclass
class BackboneConfig:
    ckpt_path: str = "/home/xyc/GNN_FFFFFF/base/GT/outputs/ssl_pretrain/checkpoints/byol.ckpt"
    algo: str = "BYOL"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    l2_normalize: bool = True


@dataclass
class ReducerConfig:
    name: str = "identity"
    n_components: Optional[int] = None
    random_state: int = 42
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ClusterConfig:
    name: str = "kmeans++"
    params: Dict[str, Any] = field(
        default_factory=lambda: {
            "n_init": 10,
            "random_state": 42,
        }
    )


@dataclass
class VisualizationConfig:
    enabled: bool = True
    output_dir: str = "./outputs/clustering_pipeline"
    reducer_name: str = "pca"
    reducer_n_components: int = 2
    reducer_random_state: int = 42
    reducer_params: Dict[str, Any] = field(default_factory=dict)
    plot_gt_scatter: bool = True
    plot_pred_scatter: bool = True
    plot_distribution: bool = True
    plot_feature_hist: bool = True


@dataclass
class ExperimentConfig:
    combined_label: bool = True
    combined_random_init: bool = True
    fruit_only: bool = True
    quality_only: bool = True
    oracle_per_fruit_quality: bool = True
    predicted_two_stage: bool = True


@dataclass
class RuntimeConfig:
    seed: int = 42
    save_features: bool = False
    save_records: bool = True


@dataclass
class PipelineConfig:
    data: DataConfig = field(default_factory=DataConfig)
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    reduction: ReducerConfig = field(default_factory=ReducerConfig)
    cluster: ClusterConfig = field(default_factory=ClusterConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)
    experiments: ExperimentConfig = field(default_factory=ExperimentConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "PipelineConfig":
        return cls(
            data=DataConfig(**payload.get("data", {})),
            backbone=BackboneConfig(**payload.get("backbone", {})),
            reduction=ReducerConfig(**payload.get("reduction", {})),
            cluster=ClusterConfig(**payload.get("cluster", {})),
            visualization=VisualizationConfig(**payload.get("visualization", {})),
            experiments=ExperimentConfig(**payload.get("experiments", {})),
            runtime=RuntimeConfig(**payload.get("runtime", {})),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class PipelineRunner:
    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.records: List[ExperimentRecord] = []
        self.visualizer = VisualizationManager(
            output_dir=config.visualization.output_dir,
            enabled=config.visualization.enabled,
        )
        ensure_dir(config.visualization.output_dir)

    def run(self) -> None:
        set_global_seed(self.config.runtime.seed)
        save_json(
            self.config.to_dict(),
            os.path.join(self.config.visualization.output_dir, "resolved_config.json"),
        )

        dataset, loader = self._build_dataset_and_loader()
        meta = dataset.get_class_names()
        label_maps = self._build_label_maps(meta)
        self._print_dataset_meta(dataset, meta)

        backbone, _ = load_pretrained_backbone(
            self.config.backbone.ckpt_path,
            self.config.backbone.algo,
        )

        extracted = extract_features(
            loader,
            backbone,
            device=self.config.backbone.device,
            normalize=self.config.backbone.l2_normalize,
        )

        print("\nFeature extraction done.")
        print(f"features.shape = {extracted.features.shape}")
        print(f"fruit_labels.shape = {extracted.fruit_labels.shape}")
        print(f"quality_labels.shape = {extracted.quality_labels.shape}")
        print(f"combined_labels.shape = {extracted.combined_labels.shape}")

        reduced_features = self._reduce_features(extracted.features)
        if self.config.runtime.save_features:
            np.savez_compressed(
                os.path.join(self.config.visualization.output_dir, "features.npz"),
                raw_features=extracted.features,
                reduced_features=reduced_features,
                fruit_labels=extracted.fruit_labels,
                quality_labels=extracted.quality_labels,
                combined_labels=extracted.combined_labels,
            )

        if self.config.visualization.enabled and self.config.visualization.plot_feature_hist:
            self.visualizer.plot_histogram_grid(
                reduced_features,
                title="Feature distribution after clustering-stage reduction",
                filename="global_feature_hist.png",
            )

        self._run_configured_experiments(
            features=reduced_features,
            extracted=extracted,
            label_maps=label_maps,
        )

        if self.config.runtime.save_records:
            save_json(
                summarize_records(self.records),
                os.path.join(self.config.visualization.output_dir, "experiment_records.json"),
            )

    def _build_dataset_and_loader(self) -> tuple[FruitOriginal, DataLoader]:
        transform = build_eval_transform(
            resize_size=self.config.data.resize_size,
            crop_size=self.config.data.crop_size,
        )
        dataset = FruitOriginal(
            root_dir=self.config.data.data_root,
            transform=transform,
            quality_mode=self.config.data.quality_mode,
            return_combined_label=True,
            return_path=self.config.data.return_path,
            verbose=self.config.data.verbose,
        )
        loader = DataLoader(
            dataset,
            batch_size=self.config.data.batch_size,
            shuffle=False,
            num_workers=self.config.data.num_workers,
            pin_memory=True,
        )
        return dataset, loader

    def _reduce_features(self, features: np.ndarray) -> np.ndarray:
        reducer = ReducerFactory.create(
            name=self.config.reduction.name,
            n_components=self.config.reduction.n_components,
            random_state=self.config.reduction.random_state,
            **self.config.reduction.params,
        )
        print_experiment_header(
            f"Feature reduction | reducer={self.config.reduction.name}, n_components={self.config.reduction.n_components}"
        )
        reduced = reducer.fit_transform(features)
        print(f"raw feature shape     : {features.shape}")
        print(f"reduced feature shape : {reduced.shape}")
        return reduced

    def _build_visualization_embedding(self, features: np.ndarray) -> np.ndarray:
        reducer = ReducerFactory.create(
            name=self.config.visualization.reducer_name,
            n_components=self.config.visualization.reducer_n_components,
            random_state=self.config.visualization.reducer_random_state,
            **self.config.visualization.reducer_params,
        )
        return reducer.fit_transform(features)

    def _run_configured_experiments(
        self,
        features: np.ndarray,
        extracted: ExtractedFeatures,
        label_maps: Dict[str, Dict[int, str]],
    ) -> None:
        num_fruits = len(np.unique(extracted.fruit_labels))
        num_quality = len(np.unique(extracted.quality_labels))
        num_combined = len(np.unique(extracted.combined_labels))

        exp_cfg = self.config.experiments

        if exp_cfg.combined_label:
            self._run_single_experiment(
                experiment_name=f"combined_label_k={num_combined}",
                features=features,
                labels=extracted.combined_labels,
                n_clusters=num_combined,
                label_name_map=label_maps["combined"],
            )

        if exp_cfg.combined_random_init:
            self._run_single_experiment(
                experiment_name=f"combined_label_random_init_k={num_combined}",
                features=features,
                labels=extracted.combined_labels,
                n_clusters=num_combined,
                label_name_map=label_maps["combined"],
                clusterer_name="kmeans-random",
            )

        if exp_cfg.fruit_only:
            self._run_single_experiment(
                experiment_name=f"fruit_only_k={num_fruits}",
                features=features,
                labels=extracted.fruit_labels,
                n_clusters=num_fruits,
                label_name_map=label_maps["fruit"],
            )

        if exp_cfg.quality_only:
            self._run_single_experiment(
                experiment_name=f"quality_only_k={num_quality}",
                features=features,
                labels=extracted.quality_labels,
                n_clusters=num_quality,
                label_name_map=label_maps["quality"],
            )

        if exp_cfg.oracle_per_fruit_quality:
            self._run_oracle_per_fruit_quality(
                features=features,
                fruit_labels=extracted.fruit_labels,
                quality_labels=extracted.quality_labels,
                num_quality=num_quality,
                fruit_name_map=label_maps["fruit"],
                quality_name_map=label_maps["quality"],
            )

        if exp_cfg.predicted_two_stage:
            self._run_predicted_two_stage(
                features=features,
                fruit_labels=extracted.fruit_labels,
                quality_labels=extracted.quality_labels,
                num_fruits=num_fruits,
                num_quality=num_quality,
                fruit_name_map=label_maps["fruit"],
                quality_name_map=label_maps["quality"],
            )

    def _run_single_experiment(
        self,
        experiment_name: str,
        features: np.ndarray,
        labels: np.ndarray,
        n_clusters: Optional[int],
        label_name_map: Optional[Dict[int, str]] = None,
        clusterer_name: Optional[str] = None,
        clusterer_params: Optional[Dict[str, Any]] = None,
    ) -> ClusterResult:
        clusterer = self._build_clusterer(
            name=clusterer_name or self.config.cluster.name,
            n_clusters=n_clusters,
            override_params=clusterer_params,
        )

        print_experiment_header(experiment_name)
        print(f"clusterer : {clusterer.name}")
        if n_clusters is not None:
            print(f"n_clusters: {n_clusters}")

        result = clusterer.run(features, labels=labels, experiment_name=experiment_name)
        if result.metrics is not None:
            pretty_print_metrics(result.metrics)

        self._append_record(experiment_name, clusterer.name, features, n_clusters, result)
        self._visualize_if_needed(
            experiment_name=experiment_name,
            features=features,
            gt_labels=labels,
            pred_labels=result.predictions,
            label_name_map=label_name_map,
        )
        return result

    def _run_oracle_per_fruit_quality(
        self,
        features: np.ndarray,
        fruit_labels: np.ndarray,
        quality_labels: np.ndarray,
        num_quality: int,
        fruit_name_map: Dict[int, str],
        quality_name_map: Dict[int, str],
    ) -> None:
        print_experiment_header("Oracle intra-fruit quality clustering")
        accumulator = WeightedMetricsAccumulator()

        for fruit_id in sorted(np.unique(fruit_labels)):
            mask = fruit_labels == fruit_id
            sub_features = features[mask]
            sub_quality = quality_labels[mask]
            fruit_name = fruit_name_map.get(int(fruit_id), str(fruit_id))

            if len(np.unique(sub_quality)) < num_quality:
                print(
                    f"{fruit_name:<12s} | only {len(np.unique(sub_quality))} quality classes present, skip"
                )
                continue
            if len(sub_features) < num_quality * 5:
                print(f"{fruit_name:<12s} | too few samples ({len(sub_features)}), skip")
                continue

            result = self._run_single_experiment(
                experiment_name=f"oracle_quality_inside_{fruit_name}",
                features=sub_features,
                labels=sub_quality,
                n_clusters=num_quality,
                label_name_map=quality_name_map,
            )
            if result.metrics is not None:
                accumulator.add(result.metrics, weight=len(sub_features))

        avg_metrics = accumulator.average()
        if avg_metrics is None:
            print("No valid fruit subsets for oracle quality clustering.")
            return

        print("\n" + "-" * 80)
        print("Weighted average over valid fruits")
        print("-" * 80)
        pretty_print_metrics(avg_metrics)
        summary_result = ClusterResult(
            experiment_name="oracle_per_fruit_quality_summary",
            clusterer_name=self.config.cluster.name,
            predictions=np.array([], dtype=np.int64),
            metrics=avg_metrics,
            info={"summary": True},
        )
        self._append_record(
            experiment_name="oracle_per_fruit_quality_summary",
            clusterer_name=self.config.cluster.name,
            features=features,
            n_clusters=num_quality,
            result=summary_result,
        )

    def _run_predicted_two_stage(
        self,
        features: np.ndarray,
        fruit_labels: np.ndarray,
        quality_labels: np.ndarray,
        num_fruits: int,
        num_quality: int,
        fruit_name_map: Dict[int, str],
        quality_name_map: Dict[int, str],
    ) -> None:
        print_experiment_header("Two-stage clustering: predicted fruit clusters -> quality clustering")

        stage1 = self._run_single_experiment(
            experiment_name="two_stage_stage1_fruit",
            features=features,
            labels=fruit_labels,
            n_clusters=num_fruits,
            label_name_map=fruit_name_map,
        )

        pred_cluster_to_gt_fruit = align_clusters_by_hungarian(fruit_labels, stage1.predictions)
        accumulator = WeightedMetricsAccumulator()

        print("\n" + "-" * 80)
        print("Stage 2: quality clustering inside each predicted fruit cluster")
        print("-" * 80)

        for cluster_id in sorted(np.unique(stage1.predictions)):
            mask = stage1.predictions == cluster_id
            cluster_size = int(mask.sum())
            if cluster_size < max(10, num_quality * 5):
                print(f"Pred cluster {cluster_id}: size={cluster_size} | too small, skip")
                continue

            sub_features = features[mask]
            sub_quality = quality_labels[mask]
            if len(np.unique(sub_quality)) < 2:
                print(f"Pred cluster {cluster_id}: size={cluster_size} | only one quality present, skip")
                continue

            matched_gt = pred_cluster_to_gt_fruit.get(int(cluster_id))
            matched_name = fruit_name_map.get(int(matched_gt), "Unmatched") if matched_gt is not None else "Unmatched"

            result = self._run_single_experiment(
                experiment_name=f"two_stage_stage2_cluster_{cluster_id}_{matched_name}",
                features=sub_features,
                labels=sub_quality,
                n_clusters=num_quality,
                label_name_map=quality_name_map,
            )
            if result.metrics is not None:
                accumulator.add(result.metrics, weight=cluster_size)

        avg_metrics = accumulator.average()
        if avg_metrics is None:
            print("No valid predicted fruit clusters for stage-2 quality clustering.")
            return

        print("\n" + "-" * 80)
        print("Weighted average over valid predicted fruit clusters")
        print("-" * 80)
        pretty_print_metrics(avg_metrics)
        summary_result = ClusterResult(
            experiment_name="predicted_two_stage_summary",
            clusterer_name=self.config.cluster.name,
            predictions=np.array([], dtype=np.int64),
            metrics=avg_metrics,
            info={"summary": True},
        )
        self._append_record(
            experiment_name="predicted_two_stage_summary",
            clusterer_name=self.config.cluster.name,
            features=features,
            n_clusters=num_quality,
            result=summary_result,
        )

    def _visualize_if_needed(
        self,
        experiment_name: str,
        features: np.ndarray,
        gt_labels: np.ndarray,
        pred_labels: np.ndarray,
        label_name_map: Optional[Dict[int, str]],
    ) -> None:
        if not self.config.visualization.enabled:
            return

        stem = self._sanitize_filename(experiment_name)
        embedding_2d = self._build_visualization_embedding(features)

        if self.config.visualization.plot_gt_scatter:
            self.visualizer.plot_scatter_2d(
                embedding_2d,
                gt_labels,
                title=f"{experiment_name} | GT labels",
                filename=f"{stem}_gt.png",
                label_names=label_name_map,
            )

        if self.config.visualization.plot_pred_scatter:
            self.visualizer.plot_side_by_side_scatter(
                embedding_2d,
                gt_labels,
                pred_labels,
                title=experiment_name,
                filename=f"{stem}_compare.png",
                gt_label_names=label_name_map,
            )

        if self.config.visualization.plot_distribution:
            self.visualizer.plot_label_distribution(
                pred_labels,
                title=f"{experiment_name} | predicted label distribution",
                filename=f"{stem}_pred_distribution.png",
            )

    def _append_record(
        self,
        experiment_name: str,
        clusterer_name: str,
        features: np.ndarray,
        n_clusters: Optional[int],
        result: ClusterResult,
    ) -> None:
        if result.metrics is None:
            return
        self.records.append(
            ExperimentRecord(
                experiment_name=experiment_name,
                clusterer_name=clusterer_name,
                n_samples=int(features.shape[0]),
                n_features=int(features.shape[1]),
                n_clusters=n_clusters,
                metrics=result.metrics,
                extra=result.info,
            )
        )

    def _build_clusterer(
        self,
        name: Optional[str],
        n_clusters: Optional[int],
        override_params: Optional[Dict[str, Any]] = None,
    ):
        params = deepcopy(self.config.cluster.params)
        if override_params:
            params.update(override_params)
        return ClustererFactory.create(name=name or self.config.cluster.name, n_clusters=n_clusters, **params)

    @staticmethod
    def _sanitize_filename(text: str) -> str:
        return re.sub(r"[^a-zA-Z0-9_\-]+", "_", text).strip("_").lower()

    @staticmethod
    def _build_label_maps(meta: Dict[str, Any]) -> Dict[str, Dict[int, str]]:
        fruit_map = {int(k): v for k, v in meta["idx_to_fruit"].items()}
        quality_map = {int(k): v for k, v in meta["idx_to_quality"].items()}
        combined_map = {}
        for fruit_idx, fruit_name in fruit_map.items():
            for quality_idx, quality_name in quality_map.items():
                combined_idx = fruit_idx * len(quality_map) + quality_idx
                combined_map[combined_idx] = f"{fruit_name}-{quality_name}"
        return {
            "fruit": fruit_map,
            "quality": quality_map,
            "combined": combined_map,
        }

    @staticmethod
    def _print_dataset_meta(dataset: FruitOriginal, meta: Dict[str, Any]) -> None:
        num_fruits = len(meta["fruit_to_idx"])
        num_quality = len(meta["quality_to_idx"])
        num_combined = num_fruits * num_quality

        print_experiment_header("Dataset meta")
        print(f"num_samples      = {len(dataset)}")
        print(f"num_fruits       = {num_fruits}")
        print(f"num_quality      = {num_quality}")
        print(f"num_combined     = {num_combined}")
        print(f"fruit_to_idx     = {meta['fruit_to_idx']}")
        print(f"quality_to_idx   = {meta['quality_to_idx']}")


def deep_update(base: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
    merged = deepcopy(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_update(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(config_path: Optional[str]) -> PipelineConfig:
    base = PipelineConfig().to_dict()
    if config_path is None:
        return PipelineConfig.from_dict(base)

    with open(config_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    merged = deep_update(base, payload)
    return PipelineConfig.from_dict(merged)


def apply_cli_overrides(config: PipelineConfig, args: argparse.Namespace) -> PipelineConfig:
    if args.ckpt_path is not None:
        config.backbone.ckpt_path = args.ckpt_path
    if args.algo is not None:
        config.backbone.algo = args.algo
    if args.device is not None:
        config.backbone.device = args.device
    if args.data_root is not None:
        config.data.data_root = args.data_root
    if args.quality_mode is not None:
        config.data.quality_mode = args.quality_mode
    if args.reducer is not None:
        config.reduction.name = args.reducer
    if args.reducer_dim is not None:
        config.reduction.n_components = args.reducer_dim
    if args.clusterer is not None:
        config.cluster.name = args.clusterer
    if args.output_dir is not None:
        config.visualization.output_dir = args.output_dir
    if args.seed is not None:
        config.runtime.seed = args.seed
    if args.visualize is not None:
        config.visualization.enabled = args.visualize
    if args.exp_combined_label is not None:
        config.experiments.combined_label = args.exp_combined_label
    if args.exp_combined_random is not None:
        config.experiments.combined_random_init = args.exp_combined_random
    if args.exp_fruit_only is not None:
        config.experiments.fruit_only = args.exp_fruit_only
    if args.exp_quality_only is not None:
        config.experiments.quality_only = args.exp_quality_only
    if args.exp_oracle is not None:
        config.experiments.oracle_per_fruit_quality = args.exp_oracle
    if args.exp_two_stage is not None:
        config.experiments.predicted_two_stage = args.exp_two_stage
    return config


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Modular clustering pipeline runner")
    parser.add_argument("--config", type=str, default=None, help="Path to JSON config file")
    parser.add_argument("--ckpt_path", type=str, default=None)
    parser.add_argument("--algo", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument("--quality_mode", type=str, choices=["binary", "three_class"], default=None)
    parser.add_argument("--reducer", type=str, default=None)
    parser.add_argument("--reducer_dim", type=int, default=None)
    parser.add_argument("--clusterer", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)

    bool_action = argparse.BooleanOptionalAction
    parser.add_argument("--visualize", action=bool_action, default=None)
    parser.add_argument("--exp_combined_label", action=bool_action, default=None)
    parser.add_argument("--exp_combined_random", action=bool_action, default=None)
    parser.add_argument("--exp_fruit_only", action=bool_action, default=None)
    parser.add_argument("--exp_quality_only", action=bool_action, default=None)
    parser.add_argument("--exp_oracle", action=bool_action, default=None)
    parser.add_argument("--exp_two_stage", action=bool_action, default=None)
    return parser


def main() -> None:
    parser = build_argparser()
    args = parser.parse_args()
    config = load_config(args.config)
    config = apply_cli_overrides(config, args)
    runner = PipelineRunner(config)
    runner.run()


if __name__ == "__main__":
    main()
