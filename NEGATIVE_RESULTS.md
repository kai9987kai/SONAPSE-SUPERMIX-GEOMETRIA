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
