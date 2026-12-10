# Component status

Legend: **tested** = implemented with unit/property tests; **evaluated** = measured on a task with recorded evidence; **reproduced** = external or historical result re-obtained here; **planned** = not implemented.

## Milestone 1: research infrastructure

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
| Grassmann mixing inside the recurrence (rather than as a read-out), memory-critical task | evaluated in v0.3 (M5a/M5a-2) |

## v0.3: Milestones 3–5 (partial), runtimes, live modes

| Item | State |
|---|---|
| QAT of binary factors with STE, FP16-STE scales, teacher KD (`geometria/training/qat.py`, `dagger.py`) | implemented; evaluated (M3, 3 seeds): recovers binary factors from collapse; vs INT4 at equal bytes **inconclusive** (N4) |
| GULI adapters: ridge, Procrustes, CCA, MLP, binary (rank 8), controls random / zero (mean state) / shuffled / mismatched episode (`geometria/transfer/`) | implemented; evaluated (M4 dev screening + M4-C validation confirmation) |
| Hidden-state grafting between architectures, incl. a non-neural algorithmic source (MapperExpert map) | implemented; see M4 / M4-C results |
| Temporal-order memory task; GRU with antisymmetric wedge features inside the recurrence + symmetric control (`geometria/world_models/order_task.py`) | implemented; evaluated (M5a, M5a-2): **null / not supported** (N5, N6) |
| GCRE-style residual next-observation model: persistence, mean-shift, direct, residual, two-stage ranked change decoding, memory-context variants (`geometria/regulation/gcre.py`) | implemented; evaluated (M5b) |
| C99 GMTR runtime (`runtime_c99/`), all encodings, packed binary-factor matvec, SHA-256, bounded JSON parser | tested: 0 action mismatches vs Python on every model tried; corrupt/truncated rejection |
| JavaScript GMTR runtime (`runtime_js/`, browser + Node) | tested: 0 action mismatches vs Python (Node CLI) and in headless Chrome |
| Offline dashboard (`geometria dashboard`): live agent with a real GMTR model, keyboard play, hidden-state view, real dev-episode replay with in-browser parity check, Plücker and binary-factor calculators, evidence / negative-results browser | tested (build, self-containment, headless replay check) |
| `geometria live`: terminal live mode on real split seeds with action probabilities and hidden-state sparkline | tested |
| `geometria parity` (C99 / JS vs Python) | tested |
| Twin-Lab-style sharded campaigns with atomic, hash-checked receipts and validated merge (`python -m geometria.twin`) | tested |

## Not implemented yet (planned, by milestone)

| Milestone | Items |
|---|---|
| 3 | Adaptive per-matrix rank, Pareto planner using task degradation, 5-seed confirmation of the bf64 vs INT4 comparison |
| 4 | Intermediate-layer injection, contrastive adapters, receivers with several checkpoints and fitting seeds |
| 5 | Regulatory gating; a small public perturbation dataset (CellGemma itself is blocked on CPU) |
| 6 | Integrated configurable architecture and profiles (NANO … CORE) |
| 7 | WASM build of the C99 runtime (the JS runtime covers browsers today) |
| 8 | Connectome comparisons, memory/plasticity, neurogenesis, multimodal, disk-backed PLE |
| 9 | Scientific report, replication package |

CLI commands from the directive that do not exist yet: `data prepare`, `align`, `transfer train`, `biology train`, `connectome train`, `world train`, `train`, `evaluate`, `ablate`, `export`, `profile`, `campaign run/resume` (the Twin-Lab runner covers sharded runs of M5a), `report`.

Documentation from the directive not yet written: ARCHITECTURE, RESEARCH_FOUNDATIONS, BIOLOGICAL_MODELLING, LATENT_TRANSFER, GEOMETRIC_COMPUTATION, SPECTRAL_COMPRESSION, PICO_COMPATIBILITY, TRAINING_GUIDE, REPRODUCIBILITY, DATASET_PROVENANCE, MODEL_REGISTRY, FUTURE_RESEARCH. They will be written when there is something real to document.
