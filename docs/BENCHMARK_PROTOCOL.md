# Benchmark protocol

## PICO GridWorld splits (layout seeds)

| Split | Seeds | Use |
|---|---|---|
| train | 10,000 – 899,999 | training data, DAgger |
| dev | 1,000,000 – 1,000,511 | screening and selection |
| validation | 1,500,000 – 1,501,023 | selection |
| hist_* | 2,000,000+, 2,100,000+, 2,473,000+ | reproduction of earlier reports only; publicly examined |
| **geometria_locked** | **7,300,000 – 7,304,095** | held out. Opened only for frozen finalists whose SHA-256 is written down beforehand. Not used by SONAPSE-PICO, PICO2 or ASCENT (grep of their sources at the pinned commits). |

`geometria.compression.pico_sweep` refuses non-selection splits. A test asserts the locked range is disjoint from every other range.

Note: ASCENT's `dev`/`validation` sets were used to select the ASCENT finalists, so their dev-split scores here are optimistic for those models.

## Rules

1. Acceptance criteria are written before an evaluation is run.
2. Screening may use 1–3 seeds and must say so. Final comparisons use at least 5 training seeds.
3. Binary success: Wilson 95% intervals; paired comparisons on the same layouts with exact McNemar tests.
4. Compression results report actual file bytes. Effective bits per weight is computed from exported payload bytes.
5. Every run appends an evidence record; failed runs are recorded, not dropped.
6. No hyperparameter is chosen on `geometria_locked`.

## Pre-registered Milestone 2 criteria (written before any Milestone 2 run)

* Comparison: GRU-H policy vs GRU-H' + Grassmann mixer over the last k hidden states, with H' chosen so parameter counts match within 5%, and a second comparison matched on exported bytes.
* Training: same data, same DAgger rounds, same optimiser budget; 5 seeds each.
* Primary metric: closed-loop success on `validation` (1,024 layouts), paired by layout.
* "Grassmann helps" requires a seed-mean improvement of at least 5 percentage points with a paired 95% CI excluding 0. Otherwise the result is reported as null or negative.

### Implementation of the Milestone 2 design (fixed before the full run, 2026-12-09)

* Primary: A = GRU-32 (8,676 params) vs B = GRU-26 + factorised Grassmann read-out over hidden-state history (r = 8, K = 8, offsets 1, 2, 4, 8, gated; 8,538 params, −1.6%). Metric: fp32 closed-loop success on all 1,024 `validation` layouts. Criterion as above.
* Byte-matched secondary: A2 = GRU-35 (INT8 export 11,312 B) vs B (INT8 export 11,198 B), on INT8 success.
* Ablations (secondary): C = B with symmetric features (same params) to test antisymmetry; D = GRU-25 + full Plücker read-out (28 coordinates, 8,462 params).
* Training: BC + DAgger, MapperExpert labels, 6 rounds × 768 `train` episodes, 12 epochs/round, Adam 3e-3, batch 64, at most 4,000 episodes kept. Training seed s uses the same expert-data seed blocks in every arm. Final-round model, no early stopping. Seeds 0–4.

## Pre-registered Milestone 3 criteria (written before any Milestone 3 run, 2026-12-09)

* Question: once trained with QAT and teacher KD, are binary low-rank factors a better use of bytes than ordinary INT4 rows for the PICO GRU?
* Arms (3 training seeds each, screening): Q1 = GRU-256 with bf32 factors for w_ih and w_hh, initialised from PICO-1 by Dual-SVID + joint ITQ (16,418 B); D1 = GRU-72 INT4 rows (16,596 B); Q2 = GRU-256 bf64 from PICO-1 (23,000 B); D2 = GRU-88 INT4 rows (22,204 B); Q3 = Q1 with random initialisation (control for the value of the teacher's weights).
* Training identical for all arms: BC + DAgger with MapperExpert labels plus KD from PICO-1 logits (w_kd 0.5, T 2), 4 rounds × 768 `train` episodes, 8 epochs/round, Adam 2e-3.
* Metric: success of the exported GMTR file reloaded by the NumPy runtime, on all 1,024 `validation` layouts.
* Verdict on Q1 − D1 (and Q2 − D2): "better" if seed mean ≥ +5 pp and seed t-CI95 > 0; "comparable" if the CI lies within ±5 pp; "worse" if the seed mean ≤ −5 pp and CI < 0; otherwise "inconclusive".
* Shadow FP32 training state is reported separately from deployed bytes.

## Pre-registered Milestone 4 criteria (written before any Milestone 4 run, 2026-12-10)

* Receivers (frozen): `m2gru` = Milestone 2 arm A seed 0 (GRU-32, trained only on expert labels, independent of PICO-1) and `core28` = ASCENT finalist (GRU-28, distilled from PICO-1, so not independent of it).
* Sources: `pico1` (GRU-256), `mapper` (the algorithmic MapperExpert's egocentric map, non-neural, 242-d), the other receiver, and `pico1+mapper` (multi-teacher concatenation).
* Paired data: 512 `train` layouts, receiver acting closed-loop. Evaluation: 512 `dev` layouts; the receiver's memory is replaced at step 20.
* Conditions: intact, wipe (zero state: receiver-only), ridge / procrustes / cca / mlp / binary (rank 8) adapters, and controls: mismatched source episode, random map, zero (mean) map, shuffled-pair fit.
* "Transfer demonstrated" for a (source, receiver) pair if the ridge graft beats BOTH wipe and mismatch by ≥ 5 pp with exact McNemar p < 0.01 on the same layouts. Single receiver checkpoint and one fitting seed: screening evidence.

## M5a (pre-registered 2026-12-10, before any full run): Grassmann inside the recurrence, temporal-order task

Task: `geometria/world_models/order_task.py` (two marked cues A≠B among unmarked distractors, ordered-pair
target, 12 classes, chance 8.3%). Arms at matched parameter count (target = GRU H=32, 5,004 params, ±2%):
`gru` (H32), `lstm` (H27), `grass_gru` (H29, antisymmetric wedge feature of input and previous state),
`sym_gru` (H29, identical but symmetric product — the ablation control). 5 seeds each.

Training: Adam 3e-3, batch 64, 2,000 steps, delay curriculum: delay ~ U[5, cap], cap rising linearly 10→60
over the first 1,500 steps. Evaluation: 2,048 fresh sequences per delay from a disjoint generator seed
(10^6 + seed), at delays 10, 30, 60 (in range) and 120, 240 (length extrapolation).

Primary metric: mean accuracy over delays {60, 120}. Verdict for `grass_gru`:
- **breakthrough** if it beats BOTH `gru` and `sym_gru` by ≥5 pp on the primary metric with the 5-seed paired
  95% t-CI excluding 0 for both differences;
- **positive-small** if both differences are >0 with CIs excluding 0 but <5 pp;
- **null** if either CI includes 0;
- **negative** if either difference is <0 with its CI excluding 0.
If `grass_gru` beats `gru` but not `sym_gru`, the gain is attributed to the extra multiplicative pathway, not to
antisymmetry, and reported as such. All arms and seeds are reported whatever the outcome.

## M5b (pre-registered 2026-12-10): GCRE-style residual next-observation prediction

Disclosure: an exploratory smoke run (150 train / 60 dev episodes, 10 epochs, one seed) was looked at before this
section was written; it showed direct ≈ 0.68 change-F1, residual ≈ 0.59, two-stage ≈ 0.57 after a fix to the count
head (its loss was swamping the shared body). The criteria below were written after that and are therefore not
blind to the direction; they are stated so that the full run can still fail them.

Data: transitions from MapperExpert with ε = 0.3 random actions; 600 `train` episodes for fitting, 256 `dev`
episodes for evaluation. Target: next 50 map bits + pickup bit. Arms: persistence, mean_shift, direct, residual,
gcre (ranked top-k), gcre_thr, and direct/residual/gcre with a 7×7 MapperExpert memory crop (`_mem`). MLP 2×128,
Adam 2e-3, 30 epochs, 3 seeds.

Primary metric: change-F1 (bits that differ from the current observation). Verdicts:
- "GCRE framing helps" if residual or gcre beats direct by ≥3 pp change-F1 with all 3 seeds positive;
- "GCRE framing hurts" if both are below direct in all 3 seeds;
- otherwise "inconclusive".
- "Memory helps" if any `_mem` arm beats its no-memory twin by ≥3 pp change-F1 in all 3 seeds.

## M5a-2 (pre-registered 2026-12-10, while the M5a full run was still in progress)

Motivation and disclosure: in the M5a full run (2,000 steps) all arms were approaching 100% at delays ≤ 120, so the
pre-registered primary metric is near ceiling. The one-seed M5a quick run (300 steps) had shown a large gap
(gru 56.8%, grass_gru 97.9%, sym_gru 98.8%). M5a-2 therefore tests *sample efficiency*: identical design to M5a
but 300 training steps (delay cap ramp over the first 225 steps), 5 seeds (seeds 0–4; the quick run's seed 0 is
re-run inside this design, eval_n 2,048).

Hypotheses and verdicts (primary metric as M5a, mean accuracy at delays 60 and 120):
- H1 "multiplicative state-input pathway helps sample efficiency": grass_gru − gru ≥ 5 pp with paired seed t-CI95 > 0.
- H2 "antisymmetry matters": grass_gru − sym_gru ≥ 5 pp with CI > 0. If H1 holds and H2 does not, the effect is
  attributed to the bilinear pathway, not to the exterior (antisymmetric) structure.
- LSTM is reported as a reference arm only.

## M4-C confirmatory run (pre-registered 2026-12-10, after the M4 dev screening)

The M4 screening on `dev` met the transfer criterion for 7 of 8 (source, receiver) pairs. It also showed that the
`zero` control (the adapter's mean receiver state) recovers part of the wipe loss by itself, so a stricter secondary
test is added. Confirmation runs on the 1,024 `validation` layouts (never used in M4), same receivers, adapters
fitted exactly as in M4 on the same 512 `train` layouts, graft at step 20.
Pairs: m2gru ← {mapper, pico1, pico1+mapper}; core28 ← {pico1, mapper}.
- Primary (unchanged): ridge graft beats wipe AND mismatched-episode graft by ≥5 pp, exact McNemar p < 0.01.
- Secondary "state-specific transfer": ridge graft beats the mean-state (`zero`) graft by ≥3 pp with McNemar p < 0.01.
