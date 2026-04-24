from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np
from sklearn.cluster import DBSCAN, KMeans, SpectralClustering
from sklearn.mixture import GaussianMixture

from .clustering_utils import ClusterMetrics, compute_cluster_metrics


@dataclass
class ClusterResult:
    experiment_name: str
    clusterer_name: str
    predictions: np.ndarray
    metrics: Optional[ClusterMetrics] = None
    info: Dict[str, Any] = field(default_factory=dict)


class BaseClusterer(ABC):
    def __init__(self, name: str) -> None:
        self.name = name
        self.model: Any = None
        self.last_result: Optional[ClusterResult] = None

    @abstractmethod
    def fit_predict(self, features: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def run(
        self,
        features: np.ndarray,
        labels: Optional[np.ndarray] = None,
        experiment_name: str = "",
    ) -> ClusterResult:
        predictions = self.fit_predict(features)
        metrics = None
        if labels is not None:
            metrics = compute_cluster_metrics(labels, predictions, features=features)
        result = ClusterResult(
            experiment_name=experiment_name,
            clusterer_name=self.name,
            predictions=predictions,
            metrics=metrics,
            info=self.get_model_info(),
        )
        self.last_result = result
        return result

    def get_model_info(self) -> Dict[str, Any]:
        return {}


class KMeansClusterer(BaseClusterer):
    def __init__(
        self,
        n_clusters: int,
        init: str = "k-means++",
        n_init: int = 10,
        max_iter: int = 300,
        random_state: int = 42,
        **kwargs: Any,
    ) -> None:
        super().__init__(name=f"kmeans[{init}]")
        self.model = KMeans(
            n_clusters=n_clusters,
            init=init,
            n_init=n_init,
            max_iter=max_iter,
            random_state=random_state,
            **kwargs,
        )
        self.n_clusters = n_clusters
        self.init = init
        self.n_init = n_init
        self.max_iter = max_iter
        self.random_state = random_state

    def fit_predict(self, features: np.ndarray) -> np.ndarray:
        return self.model.fit_predict(features)

    def get_model_info(self) -> Dict[str, Any]:
        return {
            "n_clusters": self.n_clusters,
            "init": self.init,
            "n_init": self.n_init,
            "max_iter": self.max_iter,
            "random_state": self.random_state,
            "inertia": float(self.model.inertia_) if hasattr(self.model, "inertia_") else None,
        }


class KMeansPlusPlusClusterer(KMeansClusterer):
    def __init__(self, n_clusters: int, **kwargs: Any) -> None:
        super().__init__(n_clusters=n_clusters, init="k-means++", **kwargs)
        self.name = "kmeans++"


class RandomInitKMeansClusterer(KMeansClusterer):
    def __init__(self, n_clusters: int, **kwargs: Any) -> None:
        super().__init__(n_clusters=n_clusters, init="random", **kwargs)
        self.name = "kmeans[random]"


class GMMClusterer(BaseClusterer):
    def __init__(
        self,
        n_clusters: int,
        covariance_type: str = "full",
        n_init: int = 1,
        random_state: int = 42,
        **kwargs: Any,
    ) -> None:
        super().__init__(name="gmm")
        self.model = GaussianMixture(
            n_components=n_clusters,
            covariance_type=covariance_type,
            n_init=n_init,
            random_state=random_state,
            **kwargs,
        )
        self.n_clusters = n_clusters
        self.covariance_type = covariance_type
        self.n_init = n_init
        self.random_state = random_state

    def fit_predict(self, features: np.ndarray) -> np.ndarray:
        self.model.fit(features)
        return self.model.predict(features)

    def get_model_info(self) -> Dict[str, Any]:
        return {
            "n_clusters": self.n_clusters,
            "covariance_type": self.covariance_type,
            "n_init": self.n_init,
            "random_state": self.random_state,
            "lower_bound": float(self.model.lower_bound_) if hasattr(self.model, "lower_bound_") else None,
        }


class DBSCANClusterer(BaseClusterer):
    def __init__(
        self,
        eps: float = 0.1,
        min_samples: int = 5,
        metric: str = "euclidean",
        **kwargs: Any,
    ) -> None:
        super().__init__(name="dbscan")
        supported_params = ['eps', 'min_samples', 'metric', 'algorithm', 
                           'leaf_size', 'p', 'n_jobs']
        filtered_kwargs = {k: v for k, v in kwargs.items() 
                          if k in supported_params}
        
        self.model = DBSCAN(
            eps=eps,
            min_samples=min_samples,
            metric=metric,
            **filtered_kwargs,
        )
        self.eps = eps
        self.min_samples = min_samples
        self.metric = metric

    def fit_predict(self, features: np.ndarray) -> np.ndarray:
        return self.model.fit_predict(features)

    def get_model_info(self) -> Dict[str, Any]:
        return {
            "eps": self.eps,
            "min_samples": self.min_samples,
            "metric": self.metric,
        }


class ClustererFactory:
    @staticmethod
    def create(
        name: str,
        n_clusters: Optional[int] = None,
        **kwargs: Any,
    ) -> BaseClusterer:
        normalized = name.strip().lower()

        if normalized in {"kmeans", "k-means"}:
            if n_clusters is None:
                raise ValueError("KMeans requires `n_clusters`.")
            return KMeansClusterer(n_clusters=n_clusters, **kwargs)
        if normalized in {"kmeans++", "k-means++"}:
            if n_clusters is None:
                raise ValueError("KMeans++ requires `n_clusters`.")
            return KMeansPlusPlusClusterer(n_clusters=n_clusters, **kwargs)
        if normalized in {"kmeans-random", "kmeans_random", "random-kmeans"}:
            if n_clusters is None:
                raise ValueError("Random-init KMeans requires `n_clusters`.")
            return RandomInitKMeansClusterer(n_clusters=n_clusters, **kwargs)
        if normalized == "gmm":
            if n_clusters is None:
                raise ValueError("GMM requires `n_clusters`.")
            return GMMClusterer(n_clusters=n_clusters, **kwargs)
        if normalized == "dbscan":
            return DBSCANClusterer(**kwargs)

        raise ValueError(f"Unsupported clusterer: {name}")
