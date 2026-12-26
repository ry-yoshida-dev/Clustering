from __future__ import annotations

import unittest
from importlib.resources import files
from importlib.resources.abc import Traversable

import numpy as np
from dictconfig_handler import DictConfigHandler
from omegaconf import DictConfig, OmegaConf
from scipy.spatial.distance import cdist

from clustering import (
    AgglomerativeClusteringParameters,
    CannotLinkAgglomerativeClusteringParameters,
    CannotLinkClusteringConfigLoader,
    ClusteringConfigLoader,
    ClusteringMethod,
    ClusteringParameters,
    DBSCANParameters,
    GMMParameters,
    HDBSCANParameters,
    KMeansParameters,
    KReciprocalReranker,
    SNNParameters,
)
from tests.helpers import two_blobs

_CONFIG: Traversable = files("clustering") / "config"


def _load(preset: Traversable) -> DictConfig:
    cfg = OmegaConf.create(preset.read_text())
    assert isinstance(cfg, DictConfig)
    return cfg


class TestConfigPresets(unittest.TestCase):
    def test_standard_presets_hold_the_parameter_defaults(self) -> None:
        expected: dict[str, ClusteringParameters] = {
            "kmeans": KMeansParameters(),
            "gmm": GMMParameters(),
            "agglomerative_distance_threshold": AgglomerativeClusteringParameters(
                distance_threshold=0.3
            ),
            "agglomerative_n_clusters": AgglomerativeClusteringParameters(n_clusters=2),
            "dbscan": DBSCANParameters(),
            "hdbscan": HDBSCANParameters(),
            "snn": SNNParameters(),
        }
        presets = sorted(
            preset.name.removesuffix(".yaml")
            for preset in (_CONFIG / "standard").iterdir()
            if preset.name.endswith(".yaml")
        )
        self.assertEqual(presets, sorted(expected))
        for name, parameters in expected.items():
            with self.subTest(preset=name):
                loader = ClusteringConfigLoader(
                    _load(_CONFIG / "standard" / f"{name}.yaml")
                )
                self.assertEqual(loader.build_parameters(), parameters)

    def test_standard_presets_build_working_processors(self) -> None:
        x = two_blobs()
        distances = cdist(x, x)
        for preset in (_CONFIG / "standard").iterdir():
            with self.subTest(preset=preset.name):
                processor = ClusteringConfigLoader(_load(preset)).build_processor()
                inputs = distances if processor.is_precomputed_input_required else x
                labels = processor.fit_predict(inputs).labels
                self.assertEqual(labels.shape, (len(x),))

    def test_cannot_link_preset_builds_a_working_processor(self) -> None:
        loader = CannotLinkClusteringConfigLoader(
            _load(_CONFIG / "cannot_link" / "agglomerative.yaml")
        )
        self.assertEqual(
            loader.build_parameters(), CannotLinkAgglomerativeClusteringParameters()
        )
        x = two_blobs()
        negative_matrix = np.zeros((len(x), len(x)), dtype=np.bool_)
        labels = loader.build_processor().fit_predict(cdist(x, x), negative_matrix)
        self.assertEqual(labels.labels.shape, (len(x),))

    def test_reranking_preset_holds_the_reranker_defaults(self) -> None:
        cfg = OmegaConf.create(
            {"reranking": _load(_CONFIG / "reranking" / "k_reciprocal.yaml")}
        )
        reranker = DictConfigHandler(cfg).build_dataclass(
            KReciprocalReranker, "reranking"
        )
        self.assertEqual(reranker, KReciprocalReranker())

    def test_section_inside_an_application_config(self) -> None:
        cfg = OmegaConf.create(
            {"clustering": {"method": "DBSCAN", "parameters": {"eps": 0.8}}}
        )
        section = DictConfigHandler(cfg).get_value("clustering")
        assert isinstance(section, DictConfig)
        processor = ClusteringConfigLoader(section).build_processor()
        self.assertIs(processor.method, ClusteringMethod.DBSCAN)
        self.assertEqual(
            ClusteringConfigLoader(section).build_parameters(),
            DBSCANParameters(eps=0.8),
        )

    def test_missing_parameters_take_the_defaults(self) -> None:
        cfg = OmegaConf.create({"method": "KMeans"})
        self.assertEqual(
            ClusteringConfigLoader(cfg).build_parameters(), KMeansParameters()
        )

    def test_unknown_method_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _ = ClusteringConfigLoader(
                OmegaConf.create({"method": "Spectral"})
            ).build_parameters()
        with self.assertRaises(KeyError):
            _ = ClusteringConfigLoader(OmegaConf.create({})).build_parameters()

    def test_cannot_link_rejects_methods_without_a_variant(self) -> None:
        with self.assertRaises(ValueError):
            _ = CannotLinkClusteringConfigLoader(
                OmegaConf.create({"method": "KMeans"})
            ).build_parameters()


if __name__ == "__main__":
    _ = unittest.main()
