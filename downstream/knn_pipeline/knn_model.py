from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np
import torch

from .feature_extraction import ExtractedFeatures
from .knn_utils import ClassificationMetrics, compute_classification_metrics


@dataclass
class KNNResult:
    experiment_name: str
    model_name: str
    predictions: np.ndarray
    metrics: Optional[ClassificationMetrics] = None
    confidences: Optional[np.ndarray] = None
    info: Dict[str, Any] = field(default_factory=dict)


class BaseKNNClassifier(ABC):
    def __init__(self, name: str, device: str = 'cpu') -> None:
        self.name = name
        self.device = device
        self.train_features: Optional[torch.Tensor] = None
        self.train_labels: Optional[torch.Tensor] = None
        self.train_indices: Optional[torch.Tensor] = None

    def fit(self, train_features: torch.Tensor, train_labels: torch.Tensor, train_indices: Optional[torch.Tensor] = None) -> None:
        self.train_features = train_features.to(self.device)
        self.train_labels = train_labels.to(self.device)
        self.train_indices = train_indices.to(self.device) if train_indices is not None else None

    @abstractmethod
    def predict(
        self,
        query_features: torch.Tensor,
        query_indices: Optional[torch.Tensor] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def evaluate(
        self,
        query_features: torch.Tensor,
        y_true: torch.Tensor,
        experiment_name: str,
        query_indices: Optional[torch.Tensor] = None,
    ) -> KNNResult:
        preds, confs = self.predict(query_features=query_features, query_indices=query_indices)
        metrics = compute_classification_metrics(
            y_true=y_true.cpu().numpy(),
            y_pred=preds,
            extra={'mean_confidence': float(np.mean(confs)) if len(confs) else None},
        )
        return KNNResult(
            experiment_name=experiment_name,
            model_name=self.name,
            predictions=preds,
            metrics=metrics,
            confidences=confs,
            info=self.get_model_info(),
        )

    def get_model_info(self) -> Dict[str, Any]:
        return {'device': self.device}


class StandardKNNClassifier(BaseKNNClassifier):
    def __init__(
        self,
        k: int = 20,
        temperature: float = 1.0,
        exclude_self: bool = False,
        device: str = 'cpu',
    ) -> None:
        super().__init__(name='standard_knn', device=device)
        self.k = k
        self.temperature = temperature
        self.exclude_self = exclude_self

    def _vote_single(self, sims: torch.Tensor, neighbor_labels: torch.Tensor) -> tuple[int, float]:
        unique_labels = torch.unique(neighbor_labels)
        best_label = int(neighbor_labels[0].item())
        best_score = -1.0
        for label in unique_labels:
            mask = neighbor_labels == label
            # 温度缩放后的 soft vote，兼顾相似度和票数
            score = torch.exp(sims[mask] / self.temperature).sum().item()
            if score > best_score:
                best_score = score
                best_label = int(label.item())
        total_score = torch.exp(sims / self.temperature).sum().item() + 1e-12
        confidence = float(best_score / total_score)
        return best_label, confidence

    def predict(
        self,
        query_features: torch.Tensor,
        query_indices: Optional[torch.Tensor] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.train_features is None or self.train_labels is None:
            raise ValueError('Call fit() before predict().')

        query_features = query_features.to(self.device)
        if query_indices is not None:
            query_indices = query_indices.to(self.device)

        sim = query_features @ self.train_features.T
        k = min(self.k, self.train_features.shape[0])

        preds = []
        confs = []
        for row_idx in range(sim.shape[0]):
            sims_row = sim[row_idx].clone()
            if self.exclude_self and query_indices is not None and self.train_indices is not None:
                same_mask = self.train_indices == query_indices[row_idx]
                sims_row[same_mask] = -1e9

            top_vals, top_idx = torch.topk(sims_row, k=k, dim=0)
            neighbor_labels = self.train_labels[top_idx]
            pred, conf = self._vote_single(top_vals, neighbor_labels)
            preds.append(pred)
            confs.append(conf)
        return np.asarray(preds), np.asarray(confs, dtype=np.float32)

    def get_model_info(self) -> Dict[str, Any]:
        return {
            'k': self.k,
            'temperature': self.temperature,
            'exclude_self': self.exclude_self,
            'device': self.device,
        }


class TwoStageKNNClassifier(BaseKNNClassifier):
    def __init__(
        self,
        fruit_k: int = 50,
        quality_k: int = 30,
        min_neighbors: int = 5,
        exclude_self: bool = False,
        device: str = 'cpu',
    ) -> None:
        super().__init__(name='two_stage_knn', device=device)
        self.fruit_k = fruit_k
        self.quality_k = quality_k
        self.min_neighbors = min_neighbors
        self.exclude_self = exclude_self
        self.train_fruit_labels: Optional[torch.Tensor] = None
        self.train_quality_labels: Optional[torch.Tensor] = None

    def fit_two_stage(
        self,
        train_features: torch.Tensor,
        train_fruit_labels: torch.Tensor,
        train_quality_labels: torch.Tensor,
        train_indices: Optional[torch.Tensor] = None,
    ) -> None:
        self.train_features = train_features.to(self.device)
        self.train_fruit_labels = train_fruit_labels.to(self.device)
        self.train_quality_labels = train_quality_labels.to(self.device)
        self.train_indices = train_indices.to(self.device) if train_indices is not None else None

    def fit(self, train_features: torch.Tensor, train_labels: torch.Tensor, train_indices: Optional[torch.Tensor] = None) -> None:
        raise NotImplementedError('Use fit_two_stage() for TwoStageKNNClassifier.')

    def _majority_vote(self, labels: torch.Tensor) -> int:
        return Counter(labels.tolist()).most_common(1)[0][0]

    def predict_two_stage(
        self,
        query_features: torch.Tensor,
        query_indices: Optional[torch.Tensor] = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if self.train_features is None or self.train_fruit_labels is None or self.train_quality_labels is None:
            raise ValueError('Call fit_two_stage() before predict_two_stage().')

        query_features = query_features.to(self.device)
        if query_indices is not None:
            query_indices = query_indices.to(self.device)

        sim = query_features @ self.train_features.T
        k1 = min(self.fruit_k, self.train_features.shape[0])

        pred_fruits = []
        pred_qualities = []
        fruit_confidences = []
        quality_confidences = []

        for row_idx in range(sim.shape[0]):
            sims_row = sim[row_idx].clone()
            if self.exclude_self and query_indices is not None and self.train_indices is not None:
                same_mask = self.train_indices == query_indices[row_idx]
                sims_row[same_mask] = -1e9

            top_vals, top_idx = torch.topk(sims_row, k=k1, dim=0)
            top_fruit_labels = self.train_fruit_labels[top_idx]
            pred_fruit = self._majority_vote(top_fruit_labels)
            fruit_conf = float((top_fruit_labels == pred_fruit).float().mean().item())

            same_fruit_mask = top_fruit_labels == pred_fruit
            same_fruit_positions = torch.where(same_fruit_mask)[0]
            if len(same_fruit_positions) >= self.min_neighbors:
                chosen_positions = same_fruit_positions[: min(self.quality_k, len(same_fruit_positions))]
                chosen_idx = top_idx[chosen_positions]
                qual_labels = self.train_quality_labels[chosen_idx]
            else:
                chosen_idx = top_idx[: min(self.quality_k, len(top_idx))]
                qual_labels = self.train_quality_labels[chosen_idx]

            pred_quality = self._majority_vote(qual_labels)
            quality_conf = float((qual_labels == pred_quality).float().mean().item())

            pred_fruits.append(pred_fruit)
            pred_qualities.append(pred_quality)
            fruit_confidences.append(fruit_conf)
            quality_confidences.append(quality_conf)

        return (
            np.asarray(pred_fruits),
            np.asarray(pred_qualities),
            np.asarray(fruit_confidences, dtype=np.float32),
            np.asarray(quality_confidences, dtype=np.float32),
        )

    def predict(self, query_features: torch.Tensor, query_indices: Optional[torch.Tensor] = None):
        pred_fruits, _, fruit_conf, _ = self.predict_two_stage(query_features, query_indices)
        return pred_fruits, fruit_conf

    def get_model_info(self) -> Dict[str, Any]:
        return {
            'fruit_k': self.fruit_k,
            'quality_k': self.quality_k,
            'min_neighbors': self.min_neighbors,
            'exclude_self': self.exclude_self,
            'device': self.device,
        }
