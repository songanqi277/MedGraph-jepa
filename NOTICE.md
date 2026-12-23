# Source and acknowledgements

The training project was developed from [Hongyang Lei et al., M3-JEPA](https://proceedings.mlr.press/v267/lei25b.html) and the [M3-JEPA source tree](https://github.com/HongyangLL/M3-JEPA). The upstream Apache License 2.0 text is preserved in [LICENSE.txt](LICENSE.txt). Original copyright notices are retained in the source files.

MedGraph-jepa includes changes for patient graphs, external mutation evidence, orthogonal factors, graph-level masked prediction, survival training, ablation settings and evaluation. This distribution reorganizes preprocessing and baseline entry points, makes paths relative to the project, removes machine-specific job scheduling and updates the M3Care adaptation to exclude training self-matches. Historical experiment directories, input data, external model weights and third-party packages are excluded.

The comparison models are research adaptations. See [the baseline notes](baselines/README.md) for implementation differences. External data, software and weights remain subject to their own terms.
