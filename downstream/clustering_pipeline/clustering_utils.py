from __future__ import annotations

import json
import os
import random
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (
    adjusted_rand_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.metrics.cluster import contingency_matrix


@dataclass
class ClusterMetrics:
    acc: float
    ari: float
    nmi: float
    silhouette: Optional[float] = None
    davies_bouldin: Optional[float] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ExperimentRecord:
    experiment_name: str
    clusterer_name: str
    n_samples: int
    n_features: int
    n_clusters: Optional[int]
    metrics: ClusterMetrics
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["metrics"] = self.metrics.to_dict()
        return data


class WeightedMetricsAccumulator:
    def __init__(self) -> None:
        self._records: List[tuple[ClusterMetrics, int]] = []

    def add(self, metrics: ClusterMetrics, weight: int) -> None:
        if weight <= 0:
            return
        self._records.append((metrics, weight))

    def average(self) -> Optional[ClusterMetrics]:
        if not self._records:
            return None

        total_weight = sum(weight for _, weight in self._records)
        acc = sum(m.acc * weight for m, weight in self._records) / total_weight
        ari = sum(m.ari * weight for m, weight in self._records) / total_weight
        nmi = sum(m.nmi * weight for m, weight in self._records) / total_weight

        silhouettes = [m.silhouette for m, _ in self._records if m.silhouette is not None]
        db_scores = [m.davies_bouldin for m, _ in self._records if m.davies_bouldin is not None]

        silhouette = None
        if silhouettes:
            silhouette = sum(
                m.silhouette * weight
                for m, weight in self._records
                if m.silhouette is not None
            ) / sum(weight for m, weight in self._records if m.silhouette is not None)

        davies_bouldin = None
        if db_scores:
            davies_bouldin = sum(
                m.davies_bouldin * weight
                for m, weight in self._records
                if m.davies_bouldin is not None
            ) / sum(weight for m, weight in self._records if m.davies_bouldin is not None)

        return ClusterMetrics(
            acc=acc,
            ari=ari,
            nmi=nmi,
            silhouette=silhouette,
            davies_bouldin=davies_bouldin,
        )


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def save_json(data: Any, path: str) -> None:
    ensure_dir(os.path.dirname(path) or ".")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def cluster_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Hungarian-matched clustering accuracy."""
    cm = contingency_matrix(y_true, y_pred)
    row_ind, col_ind = linear_sum_assignment(-cm)
    return float(cm[row_ind, col_ind].sum() / cm.sum())


def align_clusters_by_hungarian(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[int, int]:
    cm = contingency_matrix(y_true, y_pred)
    row_ind, col_ind = linear_sum_assignment(-cm)
    return {int(pred): int(gt) for gt, pred in zip(row_ind, col_ind)}


def _safe_internal_cluster_metrics(
    features: Optional[np.ndarray],
    y_pred: np.ndarray,
) -> Dict[str, Optional[float]]:
    if features is None:
        return {"silhouette": None, "davies_bouldin": None}

    unique_clusters = np.unique(y_pred)
    if len(unique_clusters) < 2:
        return {"silhouette": None, "davies_bouldin": None}

    if len(unique_clusters) >= len(features):
        return {"silhouette": None, "davies_bouldin": None}

    try:
        silhouette = float(silhouette_score(features, y_pred))
    except Exception:
        silhouette = None

    try:
        davies_bouldin = float(davies_bouldin_score(features, y_pred))
    except Exception:
        davies_bouldin = None

    return {
        "silhouette": silhouette,
        "davies_bouldin": davies_bouldin,
    }


def compute_cluster_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    features: Optional[np.ndarray] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> ClusterMetrics:
    base = _safe_internal_cluster_metrics(features, y_pred)
    return ClusterMetrics(
        acc=cluster_accuracy(y_true, y_pred),
        ari=float(adjusted_rand_score(y_true, y_pred)),
        nmi=float(normalized_mutual_info_score(y_true, y_pred)),
        silhouette=base["silhouette"],
        davies_bouldin=base["davies_bouldin"],
        extra=extra or {},
    )


def pretty_print_metrics(metrics: ClusterMetrics, prefix: str = "") -> None:
    print(f"{prefix}ACC : {metrics.acc:.4f}")
    print(f"{prefix}ARI : {metrics.ari:.4f}")
    print(f"{prefix}NMI : {metrics.nmi:.4f}")
    if metrics.silhouette is not None:
        print(f"{prefix}Silhouette : {metrics.silhouette:.4f}")
    if metrics.davies_bouldin is not None:
        print(f"{prefix}DBI : {metrics.davies_bouldin:.4f}")


def print_experiment_header(title: str, width: int = 80) -> None:
    print("\n" + "=" * width)
    print(title)
    print("=" * width)


def summarize_records(records: Iterable[ExperimentRecord]) -> List[Dict[str, Any]]:
    return [record.to_dict() for record in records]
