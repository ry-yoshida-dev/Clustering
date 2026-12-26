from collections.abc import Mapping

from dictconfig_handler import DictConfigHandler
from omegaconf import DictConfig

from .method import ClusteringMethod


def build_method_parameters[P](
    cfg: DictConfig, parameters_types: Mapping[ClusteringMethod, type[P]]
) -> P:
    """
    Build the parameters of the method a config section names.

    The section holds ``method``, a ``ClusteringMethod`` value such as
    ``DBSCAN``, and ``parameters``, the fields of that method's parameter
    dataclass. A missing ``parameters`` section takes every default.

    Parameters
    ----------
    cfg : DictConfig
        The section with ``method`` and ``parameters`` keys.
    parameters_types : Mapping[ClusteringMethod, type[P]]
        The parameter dataclass of each supported method.

    Returns
    -------
    P
        The parameters.

    Raises
    ------
    KeyError
        If ``method`` is missing.
    ValueError
        If ``method`` is not a ``ClusteringMethod`` value or not supported.
    """
    handler = DictConfigHandler(cfg)
    method = ClusteringMethod(handler.get_str_value("method"))
    if method not in parameters_types:
        raise ValueError(f"{method.value} is not supported here")
    return handler.build_dataclass(
        parameters_types[method], "parameters", is_empty_allowed=True
    )
