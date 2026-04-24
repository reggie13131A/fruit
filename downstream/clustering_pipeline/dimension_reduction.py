from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

import numpy as np
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.manifold import TSNE


class BaseReducer(ABC):
    def __init__(
        self,
        name: str,
        n_components: Optional[int] = None,
        random_state: int = 42,
        **kwargs: Any,
    ) -> None:
        self.name = name
        self.n_components = n_components
        self.random_state = random_state
        self.kwargs = kwargs

    def fit(self, features: np.ndarray, labels: Optional[np.ndarray] = None) -> "BaseReducer":
        return self

    @abstractmethod
    def transform(self, features: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def fit_transform(
        self,
        features: np.ndarray,
        labels: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        self.fit(features, labels)
        return self.transform(features)


class IdentityReducer(BaseReducer):
    def __init__(self) -> None:
        super().__init__(name="identity", n_components=None)

    def transform(self, features: np.ndarray) -> np.ndarray:
        return features


class PCAReducer(BaseReducer):
    def __init__(
        self,
        n_components: int,
        random_state: int = 42,
        whiten: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            name="pca",
            n_components=n_components,
            random_state=random_state,
            whiten=whiten,
            **kwargs,
        )
        self.model = PCA(
            n_components=n_components,
            whiten=whiten,
            random_state=random_state,
            **kwargs,
        )

    def fit(self, features: np.ndarray, labels: Optional[np.ndarray] = None) -> "PCAReducer":
        self.model.fit(features)
        return self

    def transform(self, features: np.ndarray) -> np.ndarray:
        return self.model.transform(features)


class SVDReducer(BaseReducer):
    def __init__(
        self,
        n_components: int,
        random_state: int = 42,
        **kwargs: Any,
    ) -> None:
        super().__init__(name="svd", n_components=n_components, random_state=random_state, **kwargs)
        self.model = TruncatedSVD(
            n_components=n_components,
            random_state=random_state,
            **kwargs,
        )

    def fit(self, features: np.ndarray, labels: Optional[np.ndarray] = None) -> "SVDReducer":
        self.model.fit(features)
        return self

    def transform(self, features: np.ndarray) -> np.ndarray:
        return self.model.transform(features)


class TSNEReducer(BaseReducer):
    def __init__(
        self,
        n_components: int = 2,
        random_state: int = 42,
        perplexity: float = 30.0,
        learning_rate: str | float = "auto",
        init: str = "pca",
        **kwargs: Any,
    ) -> None:
        super().__init__(
            name="tsne",
            n_components=n_components,
            random_state=random_state,
            perplexity=perplexity,
            learning_rate=learning_rate,
            init=init,
            **kwargs,
        )
        self.model = TSNE(
            n_components=n_components,
            random_state=random_state,
            perplexity=perplexity,
            learning_rate=learning_rate,
            init=init,
            **kwargs,
        )
        self._embedding: Optional[np.ndarray] = None

    def transform(self, features: np.ndarray) -> np.ndarray:
        raise RuntimeError("t-SNE does not support a stable standalone transform in sklearn. Use fit_transform().")

    def fit_transform(
        self,
        features: np.ndarray,
        labels: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        self._embedding = self.model.fit_transform(features)
        return self._embedding


class UMAPReducer(BaseReducer):
    def __init__(
        self,
        n_components: int = 2,
        random_state: int = 42,
        n_neighbors: int = 15,
        min_dist: float = 0.1,
        metric: str = "euclidean",
        **kwargs: Any,
    ) -> None:
        super().__init__(
            name="umap",
            n_components=n_components,
            random_state=random_state,
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            metric=metric,
            **kwargs,
        )
        try:
            import umap  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "UMAP is not installed. Please run `pip install umap-learn` first."
            ) from exc

        self.model = umap.UMAP(
            n_components=n_components,
            random_state=random_state,
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            metric=metric,
            **kwargs,
        )

    def fit(self, features: np.ndarray, labels: Optional[np.ndarray] = None) -> "UMAPReducer":
        self.model.fit(features)
        return self

    def transform(self, features: np.ndarray) -> np.ndarray:
        return self.model.transform(features)


class ReducerFactory:
    @staticmethod
    def create(
        name: str,
        n_components: Optional[int] = None,
        random_state: int = 42,
        **kwargs: Any,
    ) -> BaseReducer:
        normalized = name.strip().lower()

        if normalized in {"identity", "none", "raw"}:
            return IdentityReducer()
        if normalized == "pca":
            if n_components is None:
                raise ValueError("PCA reducer requires `n_components`.")
            return PCAReducer(n_components=n_components, random_state=random_state, **kwargs)
        if normalized == "svd":
            if n_components is None:
                raise ValueError("SVD reducer requires `n_components`.")
            return SVDReducer(n_components=n_components, random_state=random_state, **kwargs)
        if normalized == "tsne":
            return TSNEReducer(
                n_components=2 if n_components is None else n_components,
                random_state=random_state,
                **kwargs,
            )
        if normalized == "umap":
            return UMAPReducer(
                n_components=2 if n_components is None else n_components,
                random_state=random_state,
                **kwargs,
            )

        raise ValueError(f"Unsupported reducer: {name}")
