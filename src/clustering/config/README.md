# config

## Overview

YAML presets holding every parameter at its default, one folder per group in [algorithms/](../algorithms/README.md). Presets of `standard/` and `cannot_link/` name the method and its parameters and are built by `ClusteringConfigLoader` and `CannotLinkClusteringConfigLoader`; the `reranking/` preset holds the fields of `KReciprocalReranker`. Copy a preset into an application config to change it.

## Components

| Component | Presets |
|-----------|---------|
| [standard/](./standard) | `kmeans`, `gmm`, `agglomerative_distance_threshold`, `agglomerative_n_clusters`, `dbscan`, `hdbscan`, `snn` |
| [cannot_link/](./cannot_link) | `agglomerative` |
| [reranking/](./reranking) | `k_reciprocal` |

## Examples

```yaml
clustering:
  method: DBSCAN
  parameters:
    eps: 0.5
    min_samples: 4
```

```python
processor = ClusteringConfigLoader(cfg.clustering).build_processor()
```
