from __future__ import annotations

import json
import os
import random
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


@dataclass
class ClassificationMetrics:
    accuracy: float
    macro_f1: float
    macro_precision: float
    macro_recall: float
    confusion_matrix: Optional[List[List[int]]] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ExperimentRecord:
    experiment_name: str
    model_name: str
    n_train: int
    n_test: int
    metrics: ClassificationMetrics
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["metrics"] = self.metrics.to_dict()
        return data


@dataclass
class TwoStageMetrics:
    fruit_metrics: ClassificationMetrics
    quality_metrics: ClassificationMetrics

    def to_dict(self) -> Dict[str, Any]:
        return {
            "fruit_metrics": self.fruit_metrics.to_dict(),
            "quality_metrics": self.quality_metrics.to_dict(),
        }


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


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    include_confusion_matrix: bool = True,
    extra: Optional[Dict[str, Any]] = None,
) -> ClassificationMetrics:
    cm = None
    if include_confusion_matrix:
        cm = confusion_matrix(y_true, y_pred).astype(int).tolist()

    return ClassificationMetrics(
        accuracy=float(accuracy_score(y_true, y_pred)),
        macro_f1=float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        macro_precision=float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        macro_recall=float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        confusion_matrix=cm,
        extra=extra or {},
    )


def pretty_print_metrics(metrics: ClassificationMetrics, prefix: str = "") -> None:
    print(f"{prefix}Accuracy        : {metrics.accuracy:.4f}")
    print(f"{prefix}Macro F1        : {metrics.macro_f1:.4f}")
    print(f"{prefix}Macro Precision : {metrics.macro_precision:.4f}")
    print(f"{prefix}Macro Recall    : {metrics.macro_recall:.4f}")


def print_experiment_header(title: str, width: int = 80) -> None:
    print("\n" + "=" * width)
    print(title)
    print("=" * width)


def summarize_records(records: Iterable[ExperimentRecord]) -> List[Dict[str, Any]]:
    return [record.to_dict() for record in records]
