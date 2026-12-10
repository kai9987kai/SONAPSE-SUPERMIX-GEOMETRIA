# SONAPSE-SUPERMIX-GEOMETRIA

**Geometrically Structured, Biologically Regulated, Cross-Architecture Adaptive Intelligence with Extreme Latent Compression**

GEOMETRIA is a CPU-first research platform that asks whether geometric computation, biologically inspired regulation, cross-architecture transfer and extreme compression improve the frontier between task performance, bytes, memory and compute. Every one of those is a hypothesis here, not a result.

> **Status: v0.3.0, Milestones 1–4 evaluated, 5 in part, runtimes and live modes.** Read [docs/STATUS.md](docs/STATUS.md) for what is implemented, tested, evaluated or only planned. Read [NEGATIVE_RESULTS.md](NEGATIVE_RESULTS.md) and [LIMITATIONS.md](LIMITATIONS.md) before quoting numbers.

## What works today

| Component | State |
|---|---|
| Exterior product, Plücker coordinates, normalisation, degenerate handling, principal angles, Grassmann distance | implemented and tested |
| Factorised antisymmetric operator `g_k(u,v) = (a_k·u)(b_k·v) − (b_k·u)(a_k·v)` (proved and tested equal to `<a_k∧b_k, u∧v>`) | implemented and tested |
| Strictly causal multiscale Grassmann mixer (full / factorised, adaptive offset weights, streaming step) | implemented and tested (prefix invariance, zero future gradient, stream = batch); not yet evaluated on a task |
| Row-wise INT8/4/3/2, ternary, binary quantisers, exact bit packing | implemented and tested |
| LittleBit-style binary low-rank factorisation (Dual-SVID, residual path, scale refinement) | independently implemented from the paper's equations and tested |
| LittleBit-2-style latent rotation (joint ITQ) | our reading of the method; implemented and tested (product invariance, monotone ITQ loss) |
| GMTR v1 container (versioned, checksummed, bounds-checked, every byte accounted) | implemented and tested, incl. corrupt-file rejection |
| PICO baseline import (vendored, hash-pinned ASCENT env/runtime) | all 9 historical counts reproduced |
| Append-only evidence registry (JSONL) | implemented and tested |
| Source/model registry (35 repositories, 695 model-like files hashed; HF inventory listed) | implemented |
| QAT of binary factors (STE) with teacher distillation; GMTR export | implemented, evaluated (M3) |
| GULI adapters (ridge, Procrustes, CCA, MLP, binary) and hidden-state grafting with controls | implemented, evaluated (M4, M4-C) |
| Wedge features inside a GRU recurrence; temporal-order memory task | implemented, evaluated (M5a, M5a-2) |
| GCRE-style residual / two-stage next-observation prediction, memory-context variants | implemented, evaluated (M5b) |
| C99 and JavaScript GMTR runtimes, parity-tested against Python | implemented and tested (0 action mismatches) |
| Offline dashboard and terminal live mode | implemented and tested |
| Twin-Lab-style sharded campaigns with hash-checked receipts | implemented and tested |

## v0.3 results (each pre-registered in docs/BENCHMARK_PROTOCOL.md)

* **QAT rescues binary factors.** A GRU-256 with 1-bit factors initialised from PICO-1 goes from 0.2–9% (post-training) to 71.8 ± 2.0% at 16,458 B, and 77.0 ± 2.3% at 23,032 B (bf64), on 1,024 validation layouts. Against INT4 GRUs of equal bytes (70.0% / 71.5%) the gain is +1.8 / +5.5 pp but the 3-seed CIs include 0: **inconclusive**. Initialising from the teacher beats random init by +8.7 pp (CI excludes 0). [reports/m3_qat_binary.md](reports/m3_qat_binary.md)
* **Cross-architecture state grafting: screening passed, confirmation failed.** On dev, ridge-mapped states from another network (or from the algorithmic MapperExpert's map) restored a wiped GRU memory in 7 of 8 pairs. On the held-out validation split only 1 of 5 pairs met the criterion and none beat a mean-state graft by the pre-registered 3 pp. NEGATIVE_RESULTS N7.
* **Antisymmetric wedge features inside the recurrence: null.** At full budget every arm saturates (null). At a 300-step budget the bilinear arms average +17–20 pp over a plain GRU, but with a CI that includes 0, and the symmetric control does as well as the antisymmetric one. N5, N6.
* **GCRE-style residual prediction does not beat direct prediction here (−0.4 and −4.6 pp change-F1), but adding a memory context helps (+4.1 pp, exact-frame accuracy 25% → 49%).** N8.
* **Runtimes agree with the reference.** The C99 and JavaScript runtimes reproduce the Python actions on every closed-loop step tested (max logit difference ~1e-5); a bf32 GRU-256 needs 17.9 KB resident in C.

## GUI and live modes

**Open the GUI:** run `geometria gui` (or double-click `GEOMETRIA-GUI.cmd` on Windows, `./geometria-gui.sh` elsewhere). It builds the offline dashboard if needed and opens it in your browser.

Released models: https://huggingface.co/Kai9987kai/SONAPSE-SUPERMIX-GEOMETRIA (model card, hashes; every model file is also in `artifacts/` here).


* `geometria dashboard` writes `dashboard/index.html`, one offline file: a real exported model playing live in the browser (or you, with the arrow keys), its action probabilities and hidden state, real dev-episode replays with an in-browser parity check, Plücker and binary-factor size calculators, and a browser for every report and negative result. Live layouts are labelled as simulations.
* `geometria live MODEL.gmtr` animates the agent on real split seeds in the terminal.

## First measured results (v0.1–0.2, screening, dev split, n = 512)

* **Baselines reproduce exactly** in GEOMETRIA's own code path: PICO-1 teacher 166/200 on TEST0, 201/256 on the fresh set, 24/256 at 5% noise and 187/256 with the original ego-consensus gate; the 4,572 B student 92/200, 77/128, 141/256, 35/256 and 121/256.
* **Post-training binary factorisation of PICO-1 fails.** With no retraining, every binary-factor variant from 0.25 to 0.87 bits/weight scores 0 to 4.7% success (teacher: 83.2%). Joint-ITQ rotation lowers the reconstruction error of `w_hh` at every rank (for example 0.764 to 0.638 at rank 128) but that does not translate into task success. Distilled ASCENT students at 2.5 to 9.8 KB score 65 to 78%. At this scale, training small is far better than compressing big after the fact. Full table: [reports/c01_pico1_ptq_sweep.md](reports/c01_pico1_ptq_sweep.md).
* **Grassmann read-out does not help a matched GRU policy (5 seeds, pre-registered).** GRU-32 70.1 ± 1.3% vs GRU-26 + factorised Grassmann read-out 69.2 ± 2.3% on 1,024 validation layouts; difference −0.98 pp, 95% CI [−3.85, +1.90]. The symmetric-feature control, the full-Plücker variant and a byte-matched GRU-35 are all within noise. Table: [reports/m2_grassmann_policy.md](reports/m2_grassmann_policy.md).
* **Operator cost.** At sequence length 256 and width 64 on 4 CPU threads, the Grassmann mixers are slower per forward pass (2.8 to 8.7 ms) than PyTorch's fused causal attention (1.9 ms). See [reports/geometry_bench_seq256_d64.json](reports/geometry_bench_seq256_d64.json). This is one machine and one shape.

## Quick start

POSIX:
```sh
python -m pip install -e ".[test]"          # numpy + torch + pytest + hypothesis
python -m pytest -q                          # full suite (C / browser tests skip without gcc / node / Chrome)
geometria doctor
geometria baseline reproduce                 # prints ALL HISTORICAL COUNTS REPRODUCED
geometria geometry check
python experiments/c01_pico1_ptq_sweep.py    # about 30 s on 4 cores
python experiments/m2_grassmann_policy.py    # about 15 min on 4 cores (25 training runs)
python experiments/m3_qat_binary.py          # about 45 min on 4 cores
python experiments/m4_latent_transfer.py     # about 30 min (add --split validation --n-dev 1024 for M4-C)
python experiments/m5_order_recurrence.py    # about 6 min (add --steps 300 for M5a-2)
python experiments/m5b_gcre_world_model.py   # about 25 min
geometria dashboard && open dashboard/index.html
geometria live artifacts/m3/Q2_bf64_teacherinit_s0.gmtr
geometria parity artifacts/m3/*.gmtr         # C99 + JS vs Python
```

PowerShell:
```powershell
python -m pip install -e ".[test]"
python -m pytest -q
geometria doctor
geometria baseline reproduce
python experiments\c01_pico1_ptq_sweep.py
```

The 4,572 B student is downloaded by SHA-256 from its original publication on first use and is not redistributed (see [docs/LICENSING_AUDIT.md](docs/LICENSING_AUDIT.md)). Use `--offline` to forbid network access.

## Commands

`geometria doctor | registry scan | baseline reproduce | geometry check | geometry benchmark | compress | inspect | evidence list | parity | dashboard | gui | live`, plus `python -m geometria.twin plan|run|merge`. Every listed command is implemented. The other commands named in the directive are planned and are not listed as operational.

## Layout

```
geometria/geometry/      exterior algebra, causal Grassmann mixer, checks, benchmark
geometria/compression/   quantisers, binary factorisation + rotation, spectral metrics, PICO compression sweep
geometria/formats/       GMTR v1 container
geometria/baselines/     vendored ASCENT modules (hash-pinned), rollout, Campaign A reproduction
geometria/policy/        NumPy GRU agent for binary factors; PyTorch GRU + Grassmann read-out policy
geometria/training/      BC + DAgger trainer (with KD), QAT layers and FactorGRU
geometria/transfer/      GULI adapters and hidden-state grafting
geometria/world_models/  temporal-order memory task, wedge-in-recurrence cells
geometria/regulation/    GCRE-style residual next-observation prediction
geometria/runtime/       C99 / JS runtime build and parity harness
geometria/dashboard/     offline dashboard builder and template
geometria/twin/          sharded campaigns with receipts
runtime_c99/             portable C99 GMTR runtime + CLI
runtime_js/              JavaScript GMTR runtime (browser, Node) + CLI
geometria/evaluation/    paired statistics
geometria/evidence/      append-only run records
geometria/registry/      repository and artifact scanner
model_registry/          repositories.json (35 repos, pinned commits, hashes), hf_inventory.json
experiments/             runnable experiment scripts
reports/                 generated result tables
evidence/runs/           JSONL evidence records
docs/                    status, literature review, licensing audit, benchmark protocol, maths
```

## Licence

MIT, see [LICENSE](LICENSE). Vendored ASCENT modules are MIT (Kai Piper and contributors). No code from SamsungLabs/LittleBit (CC BY-NC 4.0) is included.
