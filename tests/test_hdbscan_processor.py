from __future__ import annotations

import unittest

import numpy as np
from sklearn.cluster import HDBSCAN

from clustering.algorithms.standard.methods import HDBSCANParameters
from clustering.algorithms.standard.methods.hdbscan import HDBSCANMetric
from tests.helpers import two_blobs


class TestHDBSCANProcessor(unittest.TestCase):
    def test_parameter_validation(self) -> None:
        with self.assertRaises(ValueError):
            _ = HDBSCANParameters(min_cluster_size=0)
        with self.assertRaises(ValueError):
            _ = HDBSCANParameters(min_samples=0)
        with self.assertRaises(ValueError):
            _ = HDBSCANParameters(leaf_size=0)
        with self.assertRaises(ValueError):
            _ = HDBSCANParameters(cluster_selection_epsilon=-1)
        with self.assertRaises(ValueError):
            _ = HDBSCANParameters(max_cluster_size=0)
        with self.assertRaises(ValueError):
            _ = HDBSCANParameters(alpha=0)

    def test_fit_predict(self) -> None:
        x = two_blobs()
        proc = HDBSCANParameters(min_cluster_size=5, min_samples=3).build_processor()
        out = proc.fit_predict(x)
        self.assertEqual(out.labels.shape[0], x.shape[0])
        self.assertGreaterEqual(out.num_clusters(is_noise_allowed=False), 1)

    def test_fit_then_labels(self) -> None:
        x = two_blobs()
        proc = HDBSCANParameters(min_cluster_size=5, min_samples=3).build_processor()
        proc.fit(x)
        self.assertEqual(proc.labels.labels.shape[0], x.shape[0])

    def test_too_few_samples_are_all_noise(self) -> None:
        for parameters, minimum in (
            (HDBSCANParameters(min_cluster_size=5), 5),
            (HDBSCANParameters(min_cluster_size=5, min_samples=3), 3),
            (HDBSCANParameters(min_cluster_size=3, min_samples=6), 6),
            (HDBSCANParameters(min_cluster_size=5, min_samples=1), 2),
        ):
            for n_samples in range(1, minimum):
                with self.subTest(parameters=parameters, n_samples=n_samples):
                    out = parameters.build_processor().fit_predict(
                        two_blobs()[:n_samples]
                    )
                    np.testing.assert_array_equal(out.labels, [-1] * n_samples)

    def test_fewest_samples_are_clustered_by_the_estimator(self) -> None:
        x = np.array([[0.0], [0.1], [5.0], [5.1], [9.0]])
        out = (
            HDBSCANParameters(min_cluster_size=2, min_samples=5)
            .build_processor()
            .fit_predict(x)
        )
        expected = HDBSCAN(min_cluster_size=2, min_samples=5, copy=True).fit_predict(x)
        np.testing.assert_array_equal(out.labels, expected)

    def test_too_few_samples_of_a_non_square_precomputed_matrix_raise(self) -> None:
        proc = HDBSCANParameters(metric=HDBSCANMetric.PRECOMPUTED).build_processor()
        with self.assertRaises(ValueError):
            _ = proc.fit_predict(np.zeros((3, 2)))

    def test_no_samples_raise(self) -> None:
        with self.assertRaises(ValueError):
            _ = HDBSCANParameters().build_processor().fit_predict(np.empty((0, 2)))

    def test_predict_is_not_offered(self) -> None:
        proc = HDBSCANParameters(min_cluster_size=5).build_processor()
        self.assertFalse(hasattr(proc, "predict"))


if __name__ == "__main__":
    _ = unittest.main()
