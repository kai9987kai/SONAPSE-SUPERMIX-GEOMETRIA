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

## Correction (2026-12-09)

The first C01 evidence record (commit 094db76) stored a wrong McNemar value: counts were passed to a helper that expects paired arrays. Fixed in d6f6617 and C01 was re-run; the earlier record stays in `evidence/runs/campaign-c.jsonl` and should be ignored for p-values. Success rates and bytes were unaffected.
