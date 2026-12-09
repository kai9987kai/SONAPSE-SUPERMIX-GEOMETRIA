# Component status

Legend: **tested** = implemented with unit/property tests; **evaluated** = measured on a task with recorded evidence; **reproduced** = external or historical result re-obtained here; **planned** = not implemented.

## Milestone 1: research infrastructure (this release)

| Directive section | Item | State |
|---|---|---|
| 2.1, 5 | Plücker coordinates, antisymmetry, zero self-wedge, normalisation, degenerate blades | tested |
| 5 | Principal angles, geodesic and chordal Grassmann distance, oriented blade similarity | tested |
| 5 | Factorised antisymmetric operator (no N = r(r−1)/2 intermediate) | tested |
| 2.1, 5 | Causal multiscale mixer: full/factorised, adaptive offset weights, gating, streaming | tested; operator latency measured once; not evaluated on a task |
| 2.1 | Future-token leakage audit of the reference architecture | done by inspection (see LITERATURE_REVIEW.md); our mixer has prefix-invariance and zero-future-gradient tests |
| 12 | INT8/4/3/2, ternary, binary row-wise quantisation; bit packing | tested |
| 12 | Binary low-rank factorisation (Dual-SVID init, residual path, ALS scale refinement), packed matvec without dense reconstruction | tested; post-training screening evaluated on PICO-1 |
| 13 | Orthogonal latent rotation: random, joint ITQ; product invariance | tested; screening evaluated |
| 14 | Spectral diagnostics (stable rank, energy at rank k, hypercube alignment) | tested |
| 14 | Effective bits-per-weight: formula and actual exported bytes | tested (formula equals exported bits exactly for a single path) |
| 22 | GMTR v1 container: checksum, bounds, element budget, unsupported-encoding detection | tested |
| 20, 28A | PICO baseline reproduction (teacher, 4,572 B student, filters, experts) | reproduced (9/9 counts) |
| 33 | Append-only evidence records with git commit, config hash, seed, split, hardware, versions, peak RSS, duration, artifacts with SHA-256 | tested |
| 3 | Repository registry: commit, licence line, model-like artifacts with bytes and SHA-256 | implemented (35 repos) |
| 3 | Hugging Face inventory | listed only; no checkpoint downloaded or inspected |

## Milestone 2: first measurable prototype

| Item | State |
|---|---|
| BC + DAgger trainer against the MapperExpert (`geometria/training/dagger.py`) | implemented, used |
| GeoGRUPolicy: GRU with optional causal Grassmann read-out over hidden-state history, streaming inference | implemented, tested via training/eval |
| Symmetric-feature ablation mode in the mixer | tested |
| 5-seed, parameter- and byte-matched comparison | evaluated: **null result** (NEGATIVE_RESULTS.md N3) |
| Grassmann mixing inside the recurrence (rather than as a read-out), longer offsets, memory-critical task | planned |

## Not implemented yet (planned, by milestone)

| Milestone | Items |
|---|---|
| 3 | Quantisation-aware training of binary factors (straight-through estimator), distillation recovery, adaptive per-matrix rank, Pareto planner using task degradation |
| 4 | GULI adapters (linear, MLP, Procrustes, CCA, contrastive), intermediate-layer injection, binary adapters, leakage controls |
| 5 | GCRE residual state prediction, mean-shift baselines, regulatory gating; small public perturbation dataset |
| 6 | Integrated configurable architecture and profiles (NANO … CORE) |
| 7 | C99 and WASM runtimes for GMTR, parity suites |
| 8 | Connectome comparisons, memory/plasticity, neurogenesis, multimodal, disk-backed PLE, Twin-Lab job manifests |
| 9 | Dashboard, scientific report, replication package |

CLI commands from the directive that do not exist yet: `data prepare`, `align`, `transfer train`, `biology train`, `connectome train`, `world train`, `train`, `evaluate`, `ablate`, `export`, `parity`, `profile`, `campaign run/resume`, `report`, `dashboard`.

Documentation from the directive not yet written: ARCHITECTURE, RESEARCH_FOUNDATIONS, BIOLOGICAL_MODELLING, LATENT_TRANSFER, GEOMETRIC_COMPUTATION, SPECTRAL_COMPRESSION, PICO_COMPATIBILITY, TRAINING_GUIDE, REPRODUCIBILITY, DATASET_PROVENANCE, MODEL_REGISTRY, FUTURE_RESEARCH. They will be written when there is something real to document.
