from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import IntegerArray, NumericArray

from ....result import ClusteringLabels
from ..processor import ClusteringProcessor
from .protocols.transductive import TransductiveClusteringLike


@dataclass
class TransductiveClusteringProcessor(ClusteringProcessor):
    """
    Wraps cluster estimators that only support labeling their training data.

    It deliberately offers no ``predict``, so labeling unseen data with these
    estimators is rejected by the type checker instead of at runtime.

    Used for AgglomerativeClustering, DBSCAN, HDBSCAN,
    SharedNearestNeighborClustering, and similar estimators.

    Attributes
    ----------
    processor : TransductiveClusteringLike
        The underlying estimator (structural type).
    is_precomputed_metric : bool
        Whether the estimator is configured with a precomputed distance metric.
    min_clusterable_samples : int
        The fewest samples the estimator can find a cluster among. Fewer are all
        labeled as noise without running it, since density-based estimators raise
        an error when a neighborhood is larger than the data.
    """

    processor: TransductiveClusteringLike
    is_precomputed_metric: bool
    min_clusterable_samples: int = 1

    def __post_init__(self) -> None:
        if self.min_clusterable_samples <= 0:
            raise ValueError("min_clusterable_samples must be greater than 0")

    @property
    @override
    def is_precomputed_input_required(self) -> bool:
        """
        Check if the input data must be a precomputed distance matrix.

        Returns
        -------
        bool
            True when the estimator is configured with a precomputed distance metric.
        """
        return self.is_precomputed_metric

    @override
    def _fit_predict_labels(self, X: NumericArray) -> IntegerArray:
        n_samples = len(X)
        if n_samples >= self.min_clusterable_samples:
            return self.processor.fit_predict(X)
        self._validate_shape(X)
        return np.full(n_samples, ClusteringLabels.noise_label, dtype=np.int64)

    def _validate_shape(self, X: NumericArray) -> None:
        if X.ndim != 2:
            raise ValueError("X must be a 2-D array")
        if len(X) == 0:
            raise ValueError("X must not be empty")
        if self.is_precomputed_metric and len(X.T) != len(X):
            raise ValueError(
                "X must be a square distance matrix when metric is precomputed"
            )
