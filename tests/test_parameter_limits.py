from __future__ import annotations

import unittest
from dataclasses import replace
from typing import TYPE_CHECKING

from clustering import (
    AgglomerativeClusteringParameters,
    CannotLinkAgglomerativeClusteringParameters,
    DBSCANParameters,
    GMMParameters,
    HDBSCANParameters,
    KMeansParameters,
    KReciprocalReranker,
)
from clustering.algorithms.standard.methods.snn import SNNParameters

if TYPE_CHECKING:
    from _typeshed import DataclassInstance


class TestParameterLimits(unittest.TestCase):
    def test_a_parameter_is_accepted_up_to_its_limit(self) -> None:
        by_count = AgglomerativeClusteringParameters(n_clusters=2)
        by_distance = AgglomerativeClusteringParameters(distance_threshold=1.0)
        snn = SNNParameters(n_neighbors=5, min_shared_neighbors=1, min_samples=1)
        # Parameters, field, the last accepted value and the first rejected one.
        limits: list[tuple[DataclassInstance, str, float, float]] = [
            (by_count, "n_clusters", 1, 0),
            (by_distance, "distance_threshold", 1e-9, 0.0),
            (
                CannotLinkAgglomerativeClusteringParameters(),
                "distance_threshold",
                1e-9,
                0.0,
            ),
            (DBSCANParameters(), "eps", 1e-9, 0.0),
            (DBSCANParameters(), "min_samples", 1, 0),
            (DBSCANParameters(), "leaf_size", 1, 0),
            (GMMParameters(), "n_components", 1, 0),
            (HDBSCANParameters(), "min_cluster_size", 1, 0),
            (HDBSCANParameters(), "min_samples", 1, 0),
            (HDBSCANParameters(), "leaf_size", 1, 0),
            (HDBSCANParameters(), "cluster_selection_epsilon", 0.0, -1e-9),
            (HDBSCANParameters(), "max_cluster_size", 1, 0),
            (HDBSCANParameters(), "alpha", 1e-9, 0.0),
            (KMeansParameters(), "n_clusters", 1, 0),
            (KMeansParameters(), "max_iter", 1, 0),
            (KMeansParameters(), "tol", 0.0, -1e-9),
            (KReciprocalReranker(), "n_reciprocal_neighbors", 1, 0),
            (KReciprocalReranker(), "n_expansion_neighbors", 1, 0),
            (KReciprocalReranker(), "original_distance_weight", 0.0, -0.1),
            (KReciprocalReranker(), "original_distance_weight", 1.0, 1.1),
            (snn, "min_shared_neighbors", 0, -1),
            (snn, "min_shared_neighbors", 4, 5),
            (snn, "min_samples", 1, 0),
            (snn, "min_samples", 5, 6),
            (snn, "n_neighbors", 2, 1),
        ]
        for parameters, name, accepted, rejected in limits:
            with self.subTest(
                type=type(parameters).__name__, name=name, limit=accepted
            ):
                changed = replace(parameters, **{name: accepted})
                self.assertEqual(getattr(changed, name), accepted)
                with self.assertRaisesRegex(ValueError, name):
                    _ = replace(parameters, **{name: rejected})
