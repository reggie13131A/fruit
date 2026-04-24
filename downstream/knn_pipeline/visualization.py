from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from .knn_utils import ensure_dir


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
        plt.savefig(path, dpi=self.dpi, bbox_inches='tight')
        plt.close()
        return path

    def reduce_for_plot(self, features: np.ndarray, method: str = 'pca', random_state: int = 42) -> np.ndarray:
        method = method.lower()
        if method == 'pca':
            return PCA(n_components=2, random_state=random_state).fit_transform(features)
        if method == 'tsne':
            return TSNE(n_components=2, random_state=random_state, init='pca', learning_rate='auto').fit_transform(features)
        raise ValueError(f'Unsupported visualization reducer: {method}')

    def plot_scatter_2d(
        self,
        features_2d: np.ndarray,
        labels: np.ndarray,
        title: str,
        filename: str,
        label_names: Optional[Dict[int, str]] = None,
    ) -> Optional[str]:
        if not self.enabled:
            return None

        plt.figure(figsize=(8, 6))
        unique_labels = sorted(np.unique(labels))
        cmap = plt.cm.get_cmap('tab20', len(unique_labels))
        for idx, label in enumerate(unique_labels):
            mask = labels == label
            label_name = label_names.get(int(label), str(label)) if label_names else str(label)
            plt.scatter(features_2d[mask, 0], features_2d[mask, 1], s=14, alpha=0.8, label=label_name, color=cmap(idx))
        plt.title(title)
        plt.xlabel('Component 1')
        plt.ylabel('Component 2')
        plt.legend(loc='best', fontsize=8, markerscale=1.2)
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

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        entries = [
            (axes[0], gt_labels, 'Ground Truth', gt_label_names),
            (axes[1], pred_labels, 'Prediction', None),
        ]
        for ax, labels, subtitle, label_names in entries:
            unique_labels = sorted(np.unique(labels))
            cmap = plt.cm.get_cmap('tab20', len(unique_labels))
            for idx, label in enumerate(unique_labels):
                mask = labels == label
                label_name = label_names.get(int(label), str(label)) if label_names else str(label)
                ax.scatter(features_2d[mask, 0], features_2d[mask, 1], s=14, alpha=0.8, label=label_name, color=cmap(idx))
            ax.set_title(subtitle)
            ax.set_xlabel('Component 1')
            ax.set_ylabel('Component 2')
        fig.suptitle(title)
        axes[0].legend(loc='best', fontsize=8, markerscale=1.2)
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
        plt.xticks(rotation=30, ha='right')
        plt.title(title)
        plt.ylabel('Count')
        return self._save_and_close(filename)

    def plot_confidence_histogram(
        self,
        confidences: np.ndarray,
        title: str,
        filename: str,
        bins: int = 30,
    ) -> Optional[str]:
        if not self.enabled:
            return None

        plt.figure(figsize=(8, 5))
        plt.hist(confidences, bins=bins, alpha=0.85)
        plt.title(title)
        plt.xlabel('Confidence')
        plt.ylabel('Count')
        return self._save_and_close(filename)

    def plot_confusion_matrix(
        self,
        cm: np.ndarray,
        title: str,
        filename: str,
        label_names: Optional[Dict[int, str]] = None,
    ) -> Optional[str]:
        if not self.enabled:
            return None

        plt.figure(figsize=(7, 6))
        plt.imshow(cm, interpolation='nearest', cmap='Blues')
        plt.title(title)
        plt.colorbar()
        tick_marks = np.arange(cm.shape[0])
        tick_labels = [label_names.get(int(i), str(i)) for i in tick_marks] if label_names else [str(i) for i in tick_marks]
        plt.xticks(tick_marks, tick_labels, rotation=30, ha='right')
        plt.yticks(tick_marks, tick_labels)
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')

        thresh = cm.max() / 2.0 if cm.size > 0 else 0.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                plt.text(j, i, format(cm[i, j], 'd'), ha='center', va='center', color='white' if cm[i, j] > thresh else 'black')
        return self._save_and_close(filename)
