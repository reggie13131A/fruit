from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Iterable, Optional

import matplotlib.pyplot as plt
import numpy as np

from .clustering_utils import ensure_dir


@dataclass
class VisualizationManager:
    output_dir: str
    enabled: bool = True
    dpi: int = 180

    def __post_init__(self) -> None:
        if self.enabled:
            ensure_dir(self.output_dir)

    def _resolve_path(self, filename: str) -> str:
        path = os.path.join(self.output_dir, filename)
        ensure_dir(os.path.dirname(path))
        return path

    def _save_and_close(self, filename: str) -> str:
        path = self._resolve_path(filename)
        plt.tight_layout()
        plt.savefig(path, dpi=self.dpi, bbox_inches="tight")
        plt.close()
        return path

    def plot_scatter_2d(
        self,
        features_2d: np.ndarray,
        labels: np.ndarray,
        title: str,
        filename: str,
        label_names: Optional[Dict[int, str]] = None,
        alpha: float = 0.80,
        s: float = 14.0,
    ) -> Optional[str]:
        # 这里是接受labels，画出 GT 的分布图 
        if not self.enabled:
            return None
        if features_2d.shape[1] != 2:
            raise ValueError("plot_scatter_2d expects a 2D embedding.")

        plt.figure(figsize=(8, 6))
        unique_labels = sorted(np.unique(labels))
        cmap = plt.cm.get_cmap("tab20", len(unique_labels))

        for idx, label in enumerate(unique_labels):
            mask = labels == label
            name = label_names.get(int(label), str(label)) if label_names else str(label)
            plt.scatter(
                features_2d[mask, 0],
                features_2d[mask, 1],
                s=s,
                alpha=alpha,
                label=name,
                color=cmap(idx),
            )

        plt.title(title)
        plt.xlabel("Component 1")
        plt.ylabel("Component 2")
        plt.legend(loc="best", fontsize=8, markerscale=1.3)
        return self._save_and_close(filename)

    def plot_side_by_side_scatter(
        self,
        features_2d: np.ndarray,
        gt_labels: np.ndarray,
        pred_labels: np.ndarray,
        title: str,
        filename: str,
        gt_label_names: Optional[Dict[int, str]] = None,
    ) -> Optional[str]:
        if not self.enabled:
            return None
        if features_2d.shape[1] != 2:
            raise ValueError("plot_side_by_side_scatter expects a 2D embedding.")

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        for ax, labels, subtitle, names in [
            (axes[0], gt_labels, "Ground Truth", gt_label_names),
            (axes[1], pred_labels, "Cluster Prediction", None),
        ]:
            unique_labels = sorted(np.unique(labels))
            cmap = plt.cm.get_cmap("tab20", len(unique_labels))
            for idx, label in enumerate(unique_labels):
                mask = labels == label
                name = names.get(int(label), str(label)) if names else str(label)
                ax.scatter(
                    features_2d[mask, 0],
                    features_2d[mask, 1],
                    s=14,
                    alpha=0.80,
                    label=name,
                    color=cmap(idx),
                )
            ax.set_title(subtitle)
            ax.set_xlabel("Component 1")
            ax.set_ylabel("Component 2")

        fig.suptitle(title)
        axes[0].legend(loc="best", fontsize=8, markerscale=1.2)
        return self._save_and_close(filename)

    def plot_label_distribution(
        self,
        labels: np.ndarray,
        title: str,
        filename: str,
        label_names: Optional[Dict[int, str]] = None,
    ) -> Optional[str]:
        if not self.enabled:
            return None

        values, counts = np.unique(labels, return_counts=True)
        names = [label_names.get(int(v), str(v)) for v in values] if label_names else [str(v) for v in values]

        plt.figure(figsize=(8, 5))
        plt.bar(names, counts)
        plt.xticks(rotation=30, ha="right")
        plt.title(title)
        plt.ylabel("Count")
        return self._save_and_close(filename)

    def plot_histogram_grid(
        self,
        features: np.ndarray,
        title: str,
        filename: str,
        max_dims: int = 8,
        bins: int = 30,
    ) -> Optional[str]:
        if not self.enabled:
            return None

        dims = min(max_dims, features.shape[1])
        rows = int(np.ceil(dims / 2))
        fig, axes = plt.subplots(rows, 2, figsize=(12, 3.5 * rows))
        axes = np.array(axes).reshape(-1)

        for dim in range(dims):
            axes[dim].hist(features[:, dim], bins=bins, alpha=0.85)
            axes[dim].set_title(f"Feature dim {dim}")
            axes[dim].set_xlabel("Value")
            axes[dim].set_ylabel("Count")

        for dim in range(dims, len(axes)):
            axes[dim].axis("off")

        fig.suptitle(title)
        return self._save_and_close(filename)

    def plot_grouped_score_histogram(
        self,
        score_groups: Dict[str, np.ndarray],
        title: str,
        filename: str,
        bins: int = 40,
        alpha: float = 0.50,
    ) -> Optional[str]:
        if not self.enabled:
            return None

        plt.figure(figsize=(8, 5))
        for group_name, scores in score_groups.items():
            plt.hist(scores, bins=bins, alpha=alpha, label=group_name)

        plt.title(title)
        plt.xlabel("Score")
        plt.ylabel("Count")
        plt.legend(loc="best")
        return self._save_and_close(filename)
