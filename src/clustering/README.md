# clustering

## Overview

Unified clustering interface: the algorithms, the shared types they use, and YAML presets that build them.

## Components

| Component | Description |
|-----------|-------------|
| [method.py](./method.py) | `ClusteringMethod` enum of available clustering methods. |
| [result.py](./result.py) | `ClusteringLabels`, the shared label result type. |
| [parameter_builder.py](./parameter_builder.py) | `build_method_parameters`, building the parameters of the method a config section names. |
| [algorithms/](./algorithms/README.md) | Unconstrained clustering, cannot-link clustering, and distance re-ranking. |
| [config/](./config/README.md) | YAML presets of every algorithm, one folder per algorithm group. |
