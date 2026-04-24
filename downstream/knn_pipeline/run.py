from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from downstream.downstream_utils import load_pretrained_backbone
from downstream.fruit_dataset import FruitOriginal

from .feature_extraction import (
    DatasetWithIndex,
    ExtractedFeatures,
    build_eval_transform,
    extract_features,
)
from .knn_model import StandardKNNClassifier, TwoStageKNNClassifier
from .knn_utils import (
    ExperimentRecord,
    ensure_dir,
    pretty_print_metrics,
    print_experiment_header,
    save_json,
    set_global_seed,
    summarize_records,
)
from .visualization import VisualizationManager


@dataclass
class DataConfig:
    train_root: str = "/home/xyc/GNN_FFFFFF/base/GT/datasets/Fruits Original"
    test_root: Optional[str] = None
    use_same_dataset_for_train_test: bool = True
    batch_size: int = 128
    num_workers: int = 4
    resize_size: int = 256
    crop_size: int = 224
    quality_mode: Optional[str] = None
    return_path: bool = False
    verbose: bool = True


@dataclass
class BackboneConfig:
    ckpt_path: str = "/home/xyc/GNN_FFFFFF/base/GT/outputs/ssl_pretrain/checkpoints/byol.ckpt"
    algo: str = "BYOL"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    l2_normalize: bool = True


@dataclass
class KNNConfig:
    fruit_k: int = 50
    quality_k: int = 30
    two_stage_fruit_k: int = 50
    two_stage_quality_k: int = 30
    min_neighbors: int = 5
    temperature: float = 0.07
    exclude_self: bool = True


@dataclass
class VisualizationConfig:
    enabled: bool = True
    output_dir: str = "./outputs/knn_pipeline"
    embedding_method: str = "pca"
    plot_gt_scatter: bool = True
    plot_pred_scatter: bool = True
    plot_label_distribution: bool = True
    plot_confidence_histogram: bool = True
    plot_confusion_matrix: bool = True


@dataclass
class ExperimentConfig:
    run_fruit_knn: bool = True
    run_quality_knn: bool = True
    run_two_stage_knn: bool = True


@dataclass
class RuntimeConfig:
    seed: int = 42
    save_features: bool = False
    save_records: bool = True


@dataclass
class PipelineConfig:
    data: DataConfig = field(default_factory=DataConfig)
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    knn: KNNConfig = field(default_factory=KNNConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)
    experiments: ExperimentConfig = field(default_factory=ExperimentConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "PipelineConfig":
        return cls(
            data=DataConfig(**payload.get("data", {})),
            backbone=BackboneConfig(**payload.get("backbone", {})),
            knn=KNNConfig(**payload.get("knn", {})),
            visualization=VisualizationConfig(**payload.get("visualization", {})),
            experiments=ExperimentConfig(**payload.get("experiments", {})),
            runtime=RuntimeConfig(**payload.get("runtime", {})),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class KNNPipelineRunner:
    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.records: List[ExperimentRecord] = []
        self.visualizer = VisualizationManager(
            output_dir=config.visualization.output_dir,
            enabled=config.visualization.enabled,
        )

    def run(self) -> None:
        set_global_seed(self.config.runtime.seed)
        ensure_dir(self.config.visualization.output_dir)
        save_json(
            self.config.to_dict(),
            os.path.join(self.config.visualization.output_dir, "resolved_config.json"),
        )

        train_dataset, train_loader, test_dataset, test_loader = self._build_datasets_and_loaders()
        label_maps = self._build_label_maps(train_dataset)

        print_experiment_header("Loading backbone")
        backbone, _ = load_pretrained_backbone(
            self.config.backbone.ckpt_path,
            self.config.backbone.algo,
        )

        print_experiment_header("Extracting train features")
        train_extracted = extract_features(
            dataloader=train_loader,
            backbone=backbone,
            device=self.config.backbone.device,
            normalize=self.config.backbone.l2_normalize,
        )
        print(f"train features shape = {tuple(train_extracted.features.shape)}")

        print_experiment_header("Extracting test features")
        test_extracted = extract_features(
            dataloader=test_loader,
            backbone=backbone,
            device=self.config.backbone.device,
            normalize=self.config.backbone.l2_normalize,
        )
        print(f"test features shape = {tuple(test_extracted.features.shape)}")

        if self.config.runtime.save_features:
            self._save_features(train_extracted, "train_features.pt")
            self._save_features(test_extracted, "test_features.pt")

        if self.config.visualization.enabled:
            self._run_base_visualizations(test_extracted, label_maps)

        exp_cfg = self.config.experiments
        if exp_cfg.run_fruit_knn:
            self._run_fruit_knn(train_extracted, test_extracted, label_maps)
        if exp_cfg.run_quality_knn:
            self._run_quality_knn(train_extracted, test_extracted, label_maps)
        if exp_cfg.run_two_stage_knn:
            self._run_two_stage_knn(train_extracted, test_extracted, label_maps)

        if self.config.runtime.save_records:
            save_json(
                summarize_records(self.records),
                os.path.join(self.config.visualization.output_dir, "experiment_records.json"),
            )

    def _save_features(self, extracted: ExtractedFeatures, filename: str) -> None:
        path = os.path.join(self.config.visualization.output_dir, filename)
        torch.save(
            {
                "features": extracted.features,
                "fruit_labels": extracted.fruit_labels,
                "quality_labels": extracted.quality_labels,
                "indices": extracted.indices,
                "paths": extracted.paths,
            },
            path,
        )

    def _build_datasets_and_loaders(self):
        transform = build_eval_transform(
            resize_size=self.config.data.resize_size,
            crop_size=self.config.data.crop_size,
        )

        dataset_kwargs = {
            "transform": transform,
            "return_path": self.config.data.return_path,
            "verbose": self.config.data.verbose,
        }
        if self.config.data.quality_mode is not None:
            dataset_kwargs["quality_mode"] = self.config.data.quality_mode

        train_dataset_raw = FruitOriginal(root_dir=self.config.data.train_root, **dataset_kwargs)
        train_dataset = DatasetWithIndex(train_dataset_raw)

        if self.config.data.use_same_dataset_for_train_test:
            test_dataset_raw = train_dataset_raw
        else:
            test_root = self.config.data.test_root or self.config.data.train_root
            test_dataset_raw = FruitOriginal(root_dir=test_root, **dataset_kwargs)
        test_dataset = DatasetWithIndex(test_dataset_raw)

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.data.batch_size,
            shuffle=False,
            num_workers=self.config.data.num_workers,
            pin_memory=True,
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=self.config.data.batch_size,
            shuffle=False,
            num_workers=self.config.data.num_workers,
            pin_memory=True,
        )
        return train_dataset_raw, train_loader, test_dataset_raw, test_loader

    def _build_label_maps(self, dataset) -> Dict[str, Dict[int, str]]:
        meta = dataset.get_class_names() if hasattr(dataset, "get_class_names") else {}
        return {
            "fruit": meta.get("idx_to_fruit", {}),
            "quality": meta.get("idx_to_quality", {}),
        }

    def _run_base_visualizations(
        self,
        extracted: ExtractedFeatures,
        label_maps: Dict[str, Dict[int, str]],
    ) -> None:
        print_experiment_header("Generating base visualizations")
        embedding = self.visualizer.reduce_for_plot(
            extracted.features.numpy(),
            method=self.config.visualization.embedding_method,
            random_state=self.config.runtime.seed,
        )
        if self.config.visualization.plot_gt_scatter:
            self.visualizer.plot_scatter_2d(
                embedding,
                extracted.fruit_labels.numpy(),
                title="Feature embedding colored by fruit label",
                filename="embedding_gt_fruit.png",
                label_names=label_maps["fruit"],
            )
            self.visualizer.plot_scatter_2d(
                embedding,
                extracted.quality_labels.numpy(),
                title="Feature embedding colored by quality label",
                filename="embedding_gt_quality.png",
                label_names=label_maps["quality"],
            )
        if self.config.visualization.plot_label_distribution:
            self.visualizer.plot_label_distribution(
                extracted.fruit_labels.numpy(),
                title="Fruit label distribution",
                filename="fruit_distribution.png",
                label_names=label_maps["fruit"],
            )
            self.visualizer.plot_label_distribution(
                extracted.quality_labels.numpy(),
                title="Quality label distribution",
                filename="quality_distribution.png",
                label_names=label_maps["quality"],
            )

    def _run_fruit_knn(
        self,
        train_extracted: ExtractedFeatures,
        test_extracted: ExtractedFeatures,
        label_maps,
    ) -> None:
        print_experiment_header("Experiment: fruit k-NN")
        model = StandardKNNClassifier(
            k=self.config.knn.fruit_k,
            temperature=self.config.knn.temperature,
            exclude_self=self.config.knn.exclude_self and self.config.data.use_same_dataset_for_train_test,
            device=self.config.backbone.device,
        )
        model.fit(
            train_features=train_extracted.features,
            train_labels=train_extracted.fruit_labels,
            train_indices=train_extracted.indices,
        )
        result = model.evaluate(
            query_features=test_extracted.features,
            y_true=test_extracted.fruit_labels,
            experiment_name="fruit_knn",
            query_indices=test_extracted.indices,
        )
        pretty_print_metrics(result.metrics)
        self.records.append(
            ExperimentRecord(
                experiment_name="fruit_knn",
                model_name=model.name,
                n_train=len(train_extracted.features),
                n_test=len(test_extracted.features),
                metrics=result.metrics,
                extra=result.info,
            )
        )
        self._save_single_result(
            "fruit_knn",
            result.metrics.to_dict(),
            result.predictions,
            result.confidences,
        )
        self._visualize_predictions(
            task_name="fruit_knn",
            extracted=test_extracted,
            y_true=test_extracted.fruit_labels.numpy(),
            y_pred=result.predictions,
            confidences=result.confidences,
            label_names=label_maps["fruit"],
        )

    def _run_quality_knn(
        self,
        train_extracted: ExtractedFeatures,
        test_extracted: ExtractedFeatures,
        label_maps,
    ) -> None:
        print_experiment_header("Experiment: quality k-NN")
        model = StandardKNNClassifier(
            k=self.config.knn.quality_k,
            temperature=self.config.knn.temperature,
            exclude_self=self.config.knn.exclude_self and self.config.data.use_same_dataset_for_train_test,
            device=self.config.backbone.device,
        )
        model.fit(
            train_features=train_extracted.features,
            train_labels=train_extracted.quality_labels,
            train_indices=train_extracted.indices,
        )
        result = model.evaluate(
            query_features=test_extracted.features,
            y_true=test_extracted.quality_labels,
            experiment_name="quality_knn",
            query_indices=test_extracted.indices,
        )
        pretty_print_metrics(result.metrics)
        self.records.append(
            ExperimentRecord(
                experiment_name="quality_knn",
                model_name=model.name,
                n_train=len(train_extracted.features),
                n_test=len(test_extracted.features),
                metrics=result.metrics,
                extra=result.info,
            )
        )
        self._save_single_result(
            "quality_knn",
            result.metrics.to_dict(),
            result.predictions,
            result.confidences,
        )
        self._visualize_predictions(
            task_name="quality_knn",
            extracted=test_extracted,
            y_true=test_extracted.quality_labels.numpy(),
            y_pred=result.predictions,
            confidences=result.confidences,
            label_names=label_maps["quality"],
        )

    def _run_two_stage_knn(
        self,
        train_extracted: ExtractedFeatures,
        test_extracted: ExtractedFeatures,
        label_maps,
    ) -> None:
        print_experiment_header("Experiment: two-stage k-NN")
        model = TwoStageKNNClassifier(
            fruit_k=self.config.knn.two_stage_fruit_k,
            quality_k=self.config.knn.two_stage_quality_k,
            min_neighbors=self.config.knn.min_neighbors,
            exclude_self=self.config.knn.exclude_self and self.config.data.use_same_dataset_for_train_test,
            device=self.config.backbone.device,
        )
        model.fit_two_stage(
            train_features=train_extracted.features,
            train_fruit_labels=train_extracted.fruit_labels,
            train_quality_labels=train_extracted.quality_labels,
            train_indices=train_extracted.indices,
        )
        pred_fruit, pred_quality, fruit_conf, quality_conf = model.predict_two_stage(
            query_features=test_extracted.features,
            query_indices=test_extracted.indices,
        )

        from .knn_utils import compute_classification_metrics

        fruit_metrics = compute_classification_metrics(
            y_true=test_extracted.fruit_labels.numpy(),
            y_pred=pred_fruit,
            extra={"mean_confidence": float(np.mean(fruit_conf)) if len(fruit_conf) else None},
        )
        quality_metrics = compute_classification_metrics(
            y_true=test_extracted.quality_labels.numpy(),
            y_pred=pred_quality,
            extra={"mean_confidence": float(np.mean(quality_conf)) if len(quality_conf) else None},
        )

        print("\n[Fruit prediction metrics]")
        pretty_print_metrics(fruit_metrics, prefix="  ")
        print("\n[Quality prediction metrics]")
        pretty_print_metrics(quality_metrics, prefix="  ")

        self.records.append(
            ExperimentRecord(
                experiment_name="two_stage_knn_fruit",
                model_name=model.name,
                n_train=len(train_extracted.features),
                n_test=len(test_extracted.features),
                metrics=fruit_metrics,
                extra=model.get_model_info(),
            )
        )
        self.records.append(
            ExperimentRecord(
                experiment_name="two_stage_knn_quality",
                model_name=model.name,
                n_train=len(train_extracted.features),
                n_test=len(test_extracted.features),
                metrics=quality_metrics,
                extra=model.get_model_info(),
            )
        )

        save_json(
            {
                "fruit_metrics": fruit_metrics.to_dict(),
                "quality_metrics": quality_metrics.to_dict(),
                "model_info": model.get_model_info(),
            },
            os.path.join(self.config.visualization.output_dir, "two_stage_knn_metrics.json"),
        )
        np.save(
            os.path.join(self.config.visualization.output_dir, "two_stage_fruit_predictions.npy"),
            pred_fruit,
        )
        np.save(
            os.path.join(self.config.visualization.output_dir, "two_stage_quality_predictions.npy"),
            pred_quality,
        )
        np.save(
            os.path.join(self.config.visualization.output_dir, "two_stage_fruit_confidence.npy"),
            fruit_conf,
        )
        np.save(
            os.path.join(self.config.visualization.output_dir, "two_stage_quality_confidence.npy"),
            quality_conf,
        )

        self._visualize_predictions(
            task_name="two_stage_knn_fruit",
            extracted=test_extracted,
            y_true=test_extracted.fruit_labels.numpy(),
            y_pred=pred_fruit,
            confidences=fruit_conf,
            label_names=label_maps["fruit"],
        )
        self._visualize_predictions(
            task_name="two_stage_knn_quality",
            extracted=test_extracted,
            y_true=test_extracted.quality_labels.numpy(),
            y_pred=pred_quality,
            confidences=quality_conf,
            label_names=label_maps["quality"],
        )

    def _save_single_result(
        self,
        prefix: str,
        metrics: Dict[str, Any],
        predictions: np.ndarray,
        confidences: np.ndarray,
    ) -> None:
        save_json(
            metrics,
            os.path.join(self.config.visualization.output_dir, f"{prefix}_metrics.json"),
        )
        np.save(
            os.path.join(self.config.visualization.output_dir, f"{prefix}_predictions.npy"),
            predictions,
        )
        np.save(
            os.path.join(self.config.visualization.output_dir, f"{prefix}_confidence.npy"),
            confidences,
        )

    def _visualize_predictions(
        self,
        task_name: str,
        extracted: ExtractedFeatures,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        confidences: np.ndarray,
        label_names: Dict[int, str],
    ) -> None:
        if not self.config.visualization.enabled:
            return
        embedding = self.visualizer.reduce_for_plot(
            extracted.features.numpy(),
            method=self.config.visualization.embedding_method,
            random_state=self.config.runtime.seed,
        )
        if self.config.visualization.plot_pred_scatter:
            self.visualizer.plot_side_by_side_scatter(
                features_2d=embedding,
                gt_labels=y_true,
                pred_labels=y_pred,
                title=f"{task_name}: GT vs Prediction",
                filename=f"{task_name}_gt_vs_pred.png",
                gt_label_names=label_names,
            )
        if self.config.visualization.plot_confidence_histogram:
            self.visualizer.plot_confidence_histogram(
                confidences,
                title=f"{task_name}: confidence histogram",
                filename=f"{task_name}_confidence_hist.png",
            )
        if self.config.visualization.plot_confusion_matrix:
            from sklearn.metrics import confusion_matrix

            cm = confusion_matrix(y_true, y_pred)
            self.visualizer.plot_confusion_matrix(
                cm=cm,
                title=f"{task_name}: confusion matrix",
                filename=f"{task_name}_confusion_matrix.png",
                label_names=label_names,
            )


def load_config(path: Optional[str]) -> PipelineConfig:
    if path is None:
        return PipelineConfig()
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return PipelineConfig.from_dict(payload)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="k-NN pipeline for fruit feature evaluation")
    parser.add_argument("--config", type=str, default=None, help="Path to JSON config file")
    parser.add_argument("--ckpt_path", type=str, default=None)
    parser.add_argument("--algo", type=str, default=None)
    parser.add_argument("--train_root", type=str, default=None)
    parser.add_argument("--test_root", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--visualize", action="store_true")
    return parser.parse_args()


def apply_cli_overrides(config: PipelineConfig, args: argparse.Namespace) -> PipelineConfig:
    if args.ckpt_path:
        config.backbone.ckpt_path = args.ckpt_path
    if args.algo:
        config.backbone.algo = args.algo
    if args.train_root:
        config.data.train_root = args.train_root
    if args.test_root:
        config.data.test_root = args.test_root
        config.data.use_same_dataset_for_train_test = False
    if args.device:
        config.backbone.device = args.device
    if args.output_dir:
        config.visualization.output_dir = args.output_dir
    if args.visualize:
        config.visualization.enabled = True
    return config


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    config = apply_cli_overrides(config, args)
    runner = KNNPipelineRunner(config)
    runner.run()


if __name__ == "__main__":
    main()
