# Directive coverage audit

Every numbered section of the GEOMETRIA directive, mapped to what exists in this repository. Nothing has been removed from earlier releases. States: **done** (implemented and tested), **evaluated** (measured with evidence), **partial**, **planned** (not implemented), **blocked** (needs something this environment lacks). Updated with each release; the newest state wins.

| § | Topic | State | Where / note |
|---|---|---|---|
| 1 | Research questions as hypotheses | partial | Q "geometric computation vs attention": evaluated twice (N2, N3, M2-R). Q "sub-1-bit": evaluated (N1, M3). Q "small core + disk-resident banks": planned. Others planned. |
| 2.1 | Grassmann flows review, leakage audit, causal offsets, prefix tests | done | LITERATURE_REVIEW.md; `geometria/geometry/mixer.py`; tests |
| 2.2 | CellGemma review | done (review) | LITERATURE_REVIEW.md. Running the 8B model: blocked (CPU, 15 GB RAM) |
| 2.3 | RuxyTrace review | done (review) | Method used in §4 adapters |
| 2.4–2.5 | LittleBit / LittleBit-2 review, licence | done | independent implementation, LICENSING_AUDIT.md |
| 3 | Ecosystem consolidation, registry | partial | 35 repos at pinned commits, 695 files hashed; HF listed. Missing: per-model architecture, dims, capabilities for non-PICO checkpoints |
| 4 | GULI cross-architecture latent interface | evaluated (v0.3) | `geometria/transfer/`: ridge, Procrustes, CCA, MLP, binary adapters; random / mean-state / shuffled / mismatched controls. M4 dev screening + M4-C validation confirmation (reports/m4_*). Contrastive adapters, intermediate-layer injection: planned |
| 5 | Geometric engine: wedge, Plücker, normalisation, degeneracy, principal angles, distance, gated multiscale causal mixing, adaptive offsets, recurrent propagation, factorised operator | done | `geometria/geometry/`. Higher-order products, sparse/adaptive rank, geometric memory: planned |
| 5 | Comparisons vs bilinear, MLP mixer, recurrent, local attention, Transformer | partial | vs causal attention (latency), vs GRU (M2 task), wedge-in-recurrence vs GRU / LSTM / symmetric bilinear (M5a, M5a-2); MLP mixer, local attention, Transformer: planned |
| 6 | Adaptive geometric connectome | planned | |
| 7 | GCRE regulatory engine, residual prediction, mean-shift, two-stage ranked prediction | evaluated on a GridWorld analogue (v0.3) | `geometria/regulation/gcre.py`, M5b. Regulatory gating: planned |
| 8 | Biological datasets, CellGemma connector | planned / blocked | CellGemma needs a GPU-class machine; public small datasets planned |
| 9 | Residual geometric world model, rollouts, perturbations | partial (v0.3) | one-step next-observation models (M5b, `geometria/regulation/gcre.py`) with memory-context variants; temporal-order testbed in `geometria/world_models/`. Multi-step rollouts: planned (SONAPSE-ONEIRIS found long imagined rollouts drift) |
| 10 | Geometric memory and plasticity | planned | |
| 11 | Spectral neurogenesis | planned | |
| 12 | GSCE: FP32…binary, SVD, binary factors, Dual-SVID, residual paths, STE QAT, distillation recovery, bit-packed storage, byte accounting | done / evaluated | `geometria/compression/`, `geometria/training/qat.py`; randomised SVD and per-layer adaptive rank: planned |
| 13 | Latent rotation, joint ITQ, coherence, hypercube alignment | done / evaluated | random and ITQ rotations compared in C01 |
| 14 | Adaptive spectral planner | partial | per-matrix spectral description and actual bytes in C01; automatic Pareto selection: planned |
| 15 | Compression-aware training | partial | QAT with STE (M3). Spectral/geometric regularisers: planned |
| 16 | Plastic binary synapses | planned | |
| 17 | Disk-backed PLE / memory-mapped banks | planned | |
| 18 | Unified architecture and profiles | planned | |
| 19 | Multimodal | planned | |
| 20 | PICO / AI Village results | evaluated | all 9 historical counts reproduced; directive discrepancies recorded |
| 21 | PICO compression challenge at 1 KiB … 5 MiB | partial | points at 12–41 KB (C01, M3) plus ASCENT references at 2.5–9.8 KB |
| 22 | Portable runtimes: Python, NumPy, C99, packed binary factors, parity, corrupt-file handling | done (v0.3) | `runtime_c99/` + `runtime_js/` (browser/Node), `geometria parity`; WASM build of the C runtime and WebGPU: planned |
| 23 | Configurable composite loss | partial | CE + KD in `training/dagger.py`; others planned |
| 24 | Twelve original hypotheses | planned except 24.1 (partly, C01) | |
| 25 | Falsification controls, ≥5 seeds, CIs, paired tests, leakage audits | done for M2, M5a, M5a-2; 3 seeds for M3, M5b; M4 confirmed on a held-out split | BENCHMARK_PROTOCOL.md |
| 26 | WordNet semantic falsification | planned | MICROLEX data not yet imported |
| 27 | Metrics | partial | success, bytes, bpw, reconstruction, parity, latency, peak RSS, resident model RAM (C) |
| 28 | Campaigns A–I | A done; B, C, D, E evaluated in part (v0.3); F–I planned | evidence/runs/campaign-*.jsonl |
| 29 | Twin-Lab distributed jobs | done for M5a (v0.3) | `python -m geometria.twin plan/run/merge`: shard by seed, atomic hash-checked receipts, validated merge (design from SONAPSE-Twin-Lab) |
| 30 | Repository structure, pyproject, CI, licences | done | missing directories are created when their code exists |
| 31 | CLI | partial | 13 commands (adds `parity`, `dashboard`, `gui`, `live`); the rest planned (STATUS.md) |
| 32 | Dashboard | done (v0.3) | `geometria dashboard` → `dashboard/index.html`: offline, live agent, real-episode replay with parity check, calculators, evidence browser. Plus `geometria live` in the terminal |
| 33 | Evidence registry | done | append-only JSONL |
| 34 | Acceptance gates | done for M2, M3, M4, M4-C, M5a, M5a-2, M5b | pre-registered in BENCHMARK_PROTOCOL.md (with disclosures where a smoke run was seen first) |
| 35 | Required tests | partial | see tests/; graph, plasticity, neurogenesis, disk-backed, distributed tests planned with those features |
| 36 | Documentation set | partial | README, STATUS, LITERATURE_REVIEW, LICENSING_AUDIT, BENCHMARK_PROTOCOL, MATHEMATICAL_SPECIFICATION, NEGATIVE_RESULTS, LIMITATIONS, CHANGELOG, CITATION, SECURITY, CONTRIBUTING |
| 37 | GitHub / HF release | done (v0.3.0, 2026-12-10) | pushed to github.com/kai9987kai/SONAPSE-SUPERMIX-GEOMETRIA; models on huggingface.co/Kai9987kai/SONAPSE-SUPERMIX-GEOMETRIA (Kai asked for both on 2026-12-10) |
| 38 | Milestones | M1, M2 done; M3, M4 evaluated; M5 evaluated in part (no regulatory gating, no biology data); M7 runtimes done except WASM; M9 dashboard done; M6, M8 planned | |
