from dataclasses import dataclass

from omegaconf import DictConfig

from ...method import ClusteringMethod
from ...parameter_builder import build_method_parameters
from .methods import (
    AgglomerativeClusteringParameters,
    DBSCANParameters,
    GMMParameters,
    HDBSCANParameters,
    KMeansParameters,
    SNNParameters,
)
from .parameter import ClusteringParameters
from .processor import ClusteringProcessor


@dataclass(frozen=True)
class ClusteringConfigLoader:
    """
    Build clustering from a config section that names the method and its parameters.

    Attributes
    ----------
    cfg : DictConfig
        The section, such as ``{method: DBSCAN, parameters: {eps: 0.5}}``.
    """

    cfg: DictConfig

    def build_parameters(self) -> ClusteringParameters:
        """
        Build the parameters of the named method.

        Returns
        -------
        ClusteringParameters
            The parameters.
        """
        parameters_types: dict[ClusteringMethod, type[ClusteringParameters]] = {
            ClusteringMethod.KMEANS: KMeansParameters,
            ClusteringMethod.GMM: GMMParameters,
            ClusteringMethod.AGGLOMERATIVE: AgglomerativeClusteringParameters,
            ClusteringMethod.DBSCAN: DBSCANParameters,
            ClusteringMethod.HDBSCAN: HDBSCANParameters,
            ClusteringMethod.SNN: SNNParameters,
        }
        return build_method_parameters(self.cfg, parameters_types)

    def build_processor(self) -> ClusteringProcessor:
        """
        Build the processor of the named method.

        Returns
        -------
        ClusteringProcessor
            The processor.
        """
        return self.build_parameters().build_processor()
