# Negative and null results

Every entry links to evidence. Nothing here is removed when later results look better.

## N1. Post-training binary factorisation destroys the PICO-1 policy (screening, 2026-12-09)

* Setup: PICO-1 teacher (GRU-256, INT4 QAT, 129,896 B). `w_ih` and `w_hh` replaced by binary factors (rank 16–128, with or without residual path, rotation none/random/joint-ITQ, optional scale refinement). Head INT8, biases FP16. No retraining. 512 `dev` layouts.
* Result: teacher 83.2%. Binary factor variants 0.0–4.7% at 0.25–0.87 bits/weight, 7.8% at 0.75 (two paths of rank 32) and 27.0% at 1.19 (two paths of rank 64). Row-wise binary 0.0%; INT2 2.9%; ternary 48.6%; INT3 44.3%; INT4 re-encode 83.4%.
* Distilled students on the same layouts: 2,480 B 65.0%, 4,572 B 56.1%, 4,888 B 73.0%, 9,774 B 77.9%.
* Interpretation: with no QAT or distillation recovery, sub-1-bit factorisation of this small recurrent network is far worse than training a small network directly. Reconstruction error is a poor predictor of task success here: ITQ lowered relative error at every rank without restoring success.
* Not yet tested: QAT of the factors, distillation recovery, mixed precision per gate. These are Milestone 3.
* Evidence: `reports/c01_pico1_ptq_sweep.{md,json}`, `evidence/runs/campaign-c.jsonl`.

## N2. Grassmann mixers are slower than fused attention at T = 256 on CPU (single micro-benchmark)

* Width 64, batch 8, 4 threads: full r=8 3.8 ms, full r=16 8.7 ms, factorised r=16/r=32 2.8–2.9 ms; PyTorch causal multi-head attention 1.9 ms.
* The linear-in-T advantage may appear at longer sequences; that has not been measured. Evidence: `reports/geometry_bench_seq256_d64.json`.

## N3. Causal Grassmann read-out does not improve a parameter-matched GRU policy (Milestone 2, 5 seeds, pre-registered)

* Setup: see docs/BENCHMARK_PROTOCOL.md. 5 arms × 5 training seeds, BC + DAgger with MapperExpert labels, evaluated on all 1,024 `validation` layouts.
* fp32 success, seed mean ± sd: GRU-32 70.1 ± 1.3; GRU-26 + factorised Grassmann read-out 69.2 ± 2.3; symmetric-feature control 68.5 ± 1.4; GRU-25 + full Plücker read-out 70.4 ± 5.4; byte-matched GRU-35 69.1 ± 1.7.
* Primary comparison B − A: −0.98 pp, seed t-CI95 [−3.85, +1.90]. **Pre-registered criterion (≥ +5 pp, CI > 0) not met.** At INT8 the pooled paired test leans slightly against the Grassmann arm (−1.56 pp, McNemar p = 0.03 pooled over seeds; the seed-level CI includes 0).
* Antisymmetry ablation B − C: +0.68 pp, CI [−3.59, +4.95]: no detectable effect of antisymmetry itself.
* The full-Plücker arm has the best median (73.5) but the highest variance (one seed at 62.7); mean +0.25 pp, CI [−7.0, +7.5]. Inconclusive, not evidence of benefit.
* Byte-matched B − A2 at INT8: +0.41 pp, CI [−4.12, +4.94]: null.
* Possible reasons, untested: the GRU state already carries the history the read-out sees; offsets 1–8 over a 60-step episode may be the wrong scale; the task's bottleneck is imitation quality (the expert scores 94%), not sequence mixing.
* Evidence: `reports/m2_grassmann_policy.{md,json}`, `evidence/runs/campaign-b.jsonl`, models in `artifacts/m2/`.

## N4. QAT binary factors vs INT4 rows at equal bytes: inconclusive (Milestone 3, 3 seeds, pre-registered)

* QAT + KD recovers binary factors from collapse: the same bf32 GRU-256 that scores 0.2–9% straight after Dual-SVID + ITQ initialisation reaches 71.8 ± 2.0% after training (16,458 B file); bf64 reaches 77.0 ± 2.3% (23,032 B). Teacher PICO-1: 83.2% on dev.
* Against plain INT4 GRUs of the same byte budget (70.0 ± 1.9% at 16,620 B; 71.5 ± 2.1% at 22,236 B) the differences are +1.8 pp (CI [−6.7, +10.3]) and +5.5 pp (CI [−4.9, +15.8]). **Both "inconclusive" under the pre-registered rule** (3 seeds are too few for the seed-level CI). The pooled paired test favours bf64 (McNemar p = 1.2e-9), which is suggestive only.
* Teacher initialisation matters: bf32 from PICO-1 beats bf32 from random init by +8.7 pp, CI [+2.0, +15.3] ("better").
* Training cost: binary-factor arms need an FP32 shadow state of 254–461 KB during training (reported separately; never deployed) and 2–3× the INT4 training time.
* Evidence: `reports/m3_qat_binary.{md,json}`, `evidence/runs/campaign-c.jsonl`, models in `artifacts/m3/`.

## N5. Antisymmetric wedge features inside a GRU recurrence: null at full budget (M5a, 5 seeds, pre-registered)

* Temporal-order task (12 ordered-pair classes, chance 8.3%), 4 arms matched at about 5,000 parameters, 2,000 training steps.
* All arms reach 98–100% at delays up to 120, so the pre-registered primary metric is at ceiling: grass_gru − gru +0.89 pp (CI [−0.36, +2.15]); grass_gru − sym_gru −0.13 pp (CI [−0.40, +0.14]). **Verdict: null.**
* Exploratory only (not pre-registered as primary): at delay 240 (4× the training range) grass_gru 95.6%, sym_gru 93.6%, lstm 94.5%, gru 87.5%.
* Evidence: `reports/m5a_order_recurrence.{md,json}`, `evidence/runs/campaign-e.jsonl`.

## N6. Low-budget follow-up: large mean gain, not significant; antisymmetry not the cause (M5a-2, 5 seeds, pre-registered)

* Same design at 300 training steps. Primary accuracy: gru 62.2%, lstm 19.2%, grass_gru 79.7%, sym_gru 82.3%.
* H1 grass_gru − gru: +17.5 pp, CI [−7.2, +42.2], positive in all 5 seeds but with a huge spread (0.5 to 40 pp). **Not supported** under the pre-registered rule.
* H2 grass_gru − sym_gru: −2.6 pp, CI [−21.0, +15.8]. **Not supported.** Whatever the bilinear input-state pathway does for early learning, the antisymmetric (exterior) structure is not what does it. This matches M2 (N3), where antisymmetry also had no detectable effect.
* Evidence: `reports/m5a_order_recurrence_steps300.{md,json}`.

## N7. Hidden-state grafting does not confirm on the held-out split; most of the dev "transfer" is a mean-state effect (M4 → M4-C)

* M4 screening (dev, 512 layouts): the ridge graft beat both wipe and mismatched-episode grafts by ≥5 pp (McNemar p < 0.01) for 7 of 8 (source, receiver) pairs, including from the non-neural MapperExpert map into a GRU.
* The same screening showed the `zero` control (the adapter's mean receiver state, no information about the episode) already recovering a large share of the wipe loss.
* M4-C confirmation (validation, 1,024 layouts, never used before): the wipe loss itself is small there (3.3 pp for m2gru, 3.8 pp for core28), so the primary criterion (≥5 pp over wipe) passes for **1 of 5** pairs (m2gru ← pico1+mapper, +5.3 pp). Ridge vs mean-state graft: m2gru ← mapper +0.8 pp, ← pico1 +0.5 pp, ← pico1+mapper +1.6 pp; core28 ← pico1 +2.8 pp, ← mapper +2.3 pp. **The pre-registered secondary "state-specific transfer" (≥3 pp over the mean state, p < 0.01) is met by none.**
* Reading: a learned map from another agent's state to the receiver's state beats a *wrong* episode's state (about +9 pp for the m2gru receiver, +1 to +3 pp for core28), so the mapped state does carry episode-specific information, but the receiver gains little from it beyond a typical state. The dev result should not be quoted as cross-architecture memory transfer.
* Evidence: `reports/m4_latent_transfer.{md,json}` (dev), `reports/m4_latent_transfer_confirm_validation.{md,json}` (validation), `evidence/runs/campaign-d.jsonl`. The first M4-C attempt crashed at the end (invalid evidence status) after printing its results; its log is kept as `reports/m4c_first_attempt_crashed.log`.

## N8. GCRE-style residual and two-stage decoding do not beat direct prediction; memory context does help (M5b, 3 seeds, pre-registered after a disclosed smoke run)

* Next-observation prediction on GridWorld (30,067 train / 12,785 dev transitions). Change-F1 on bits that differ from the current observation: direct 88.6; residual (current + mean shift + learned residual) 88.1; two-stage ranked top-k (GCRE-style) 84.0; two-stage thresholded 87.2. Persistence and mean-shift alone predict no changes (F1 0).
* residual − direct −0.44 pp and gcre − direct −4.61 pp, negative in all 3 seeds: **"GCRE framing hurts"** in this setting. Here the "intervention" (an action) has a deterministic, mostly-known effect, so a direct model loses nothing by not being told the prior.
* Positive: a 7×7 crop of the MapperExpert's allocentric memory raises change-F1 by +4.1 pp (direct) and +4.2 pp (residual), positive in all seeds, and exact-frame accuracy from 25% to 49%: **"memory helps"** (pre-registered). The unseen row that enters the view after a move is predictable only from memory.
* Evidence: `reports/m5b_gcre_world_model.{md,json}`, `evidence/runs/campaign-e.jsonl`.

## Correction (2026-12-09)

The first C01 evidence record (commit 094db76) stored a wrong McNemar value: counts were passed to a helper that expects paired arrays. Fixed in d6f6617 and C01 was re-run; the earlier record stays in `evidence/runs/campaign-c.jsonl` and should be ignored for p-values. Success rates and bytes were unaffected.

## Correction (2026-12-10)

The M5b script first printed the verdict "GCRE framing helps" because its rule counted `direct_mem − direct` as a GCRE comparison. The verdict was recomputed from the same saved numbers ("GCRE framing hurts"), the script was fixed, and the report carries a note. The evidence record in `evidence/runs/campaign-e.jsonl` keeps the wrong label (records are append-only) and should be read with this correction.
