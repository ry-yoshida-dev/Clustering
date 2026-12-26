from dataclasses import dataclass

from omegaconf import DictConfig

from ...method import ClusteringMethod
from ...parameter_builder import build_method_parameters
from .methods import CannotLinkAgglomerativeClusteringParameters
from .parameter import CannotLinkClusteringParameters
from .processor import CannotLinkClusteringProcessor


@dataclass(frozen=True)
class CannotLinkClusteringConfigLoader:
    """
    Build cannot-link clustering from a config section that names the method and its parameters.

    Attributes
    ----------
    cfg : DictConfig
        The section, such as ``{method: Agglomerative, parameters: {distance_threshold: 0.5}}``.
    """

    cfg: DictConfig

    def build_parameters(self) -> CannotLinkClusteringParameters:
        """
        Build the parameters of the named method.

        Returns
        -------
        CannotLinkClusteringParameters
            The parameters.

        Raises
        ------
        ValueError
            If the method has no cannot-link variant.
        """
        return build_method_parameters(
            self.cfg,
            {
                ClusteringMethod.AGGLOMERATIVE: CannotLinkAgglomerativeClusteringParameters
            },
        )

    def build_processor(self) -> CannotLinkClusteringProcessor:
        """
        Build the processor of the named method.

        Returns
        -------
        CannotLinkClusteringProcessor
            The processor.

        Raises
        ------
        ValueError
            If the method has no cannot-link variant.
        """
        return self.build_parameters().build_processor()
