# Changelog

## 0.3.0 (2026-12-10): Milestones 3–4, part of 5, runtimes, live modes
- QAT of binary factors (STE, FP16-STE scales) with teacher KD; M3 evaluated (N4: inconclusive vs INT4; teacher init helps).
- GULI adapters and hidden-state grafting with controls; M4 dev screening and M4-C validation confirmation (N7: not confirmed).
- Temporal-order task; antisymmetric wedge features inside a GRU recurrence; M5a and M5a-2 (N5, N6: null / not supported).
- GCRE-style residual and two-stage next-observation models; M5b (N8: GCRE framing hurts, memory context helps).
- C99 and JavaScript GMTR runtimes with parity tests; `geometria parity`.
- Offline dashboard (`geometria dashboard`) and terminal live mode (`geometria live`).
- Twin-Lab-style sharded campaigns (`python -m geometria.twin`).
- Directive coverage audit (docs/DIRECTIVE_COVERAGE.md).
- `geometria gui` launcher (+ GEOMETRIA-GUI.cmd / geometria-gui.sh); Hugging Face model card and upload script.
- Fixes: M5b verdict rule (correction in NEGATIVE_RESULTS.md); M4-C evidence status.

## 0.2.0 (2026-12-09): Milestone 2, first measurable prototype
- BC + DAgger trainer; GRU policy with optional causal Grassmann read-out; symmetric ablation mode.
- 5-seed pre-registered comparison: null result (NEGATIVE_RESULTS.md N3).
- Fix: McNemar p-values in C01 (correction note in NEGATIVE_RESULTS.md); C01 re-run.

## 0.1.0 (2026-12-09): Milestone 1, research infrastructure
- Exterior-algebra primitives, factorised antisymmetric operator, strictly causal Grassmann mixer.
- Quantisers, bit packing, LittleBit-inspired binary factorisation, joint-ITQ latent rotation, spectral metrics.
- GMTR v1 container with exact byte accounting.
- Hash-pinned import of SONAPSE-PICO-ASCENT environment and runtime; all historical PICO counts reproduced.
- Append-only evidence records; repository registry (35 repositories); HF inventory.
- First screening experiment C01 (negative result, see NEGATIVE_RESULTS.md).
- 44 tests.
