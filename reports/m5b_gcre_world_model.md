Transitions: 30,067 train / 12,785 dev.

| Arm | Change F1 (mean, per seed) | Precision | Recall | Bit acc | Exact frame |
|---|---|---:|---:|---:|---:|
| persistence | 0.0 [0.0] | 0.0 | 0.0 | 85.36 | 6.5 |
| mean_shift | 0.0 [0.0] | 0.0 | 0.0 | 85.36 | 6.5 |
| direct | 88.6 [88.3, 88.5, 88.9] | 91.9 | 85.5 | 96.77 | 25.0 |
| residual | 88.1 [87.8, 88.2, 88.5] | 91.9 | 84.7 | 96.67 | 22.8 |
| gcre | 84.0 [83.9, 84.1, 83.9] | 86.0 | 82.1 | 95.41 | 11.8 |
| gcre_thr | 87.2 [87.1, 87.3, 87.1] | 91.5 | 83.2 | 96.41 | 23.8 |
| direct_mem | 92.7 [92.8, 92.8, 92.5] | 93.7 | 91.7 | 97.88 | 48.7 |
| residual_mem | 92.3 [92.4, 92.2, 92.3] | 93.7 | 91.0 | 97.78 | 45.9 |
| gcre_mem | 84.8 [85.6, 84.7, 84.2] | 85.8 | 83.9 | 95.61 | 13.4 |

| Difference (change-F1 pp) | Mean | Per seed |
|---|---:|---|
| residual - direct | -0.44 | [-0.5, -0.37, -0.46] |
| gcre - direct | -4.61 | [-4.37, -4.4, -5.05] |
| direct_mem - direct | +4.10 | [4.53, 4.2, 3.57] |
| residual_mem - residual | +4.17 | [4.67, 3.99, 3.84] |
| gcre_mem - gcre | +0.85 | [1.73, 0.53, 0.31] |

Pre-registered verdicts: **GCRE framing hurts**; **memory helps**.

Correction: the first scoring printed "GCRE framing helps" because it counted `direct_mem - direct` as a GCRE comparison. Recomputed from the same numbers; the evidence record keeps the wrong label and is corrected here and in NEGATIVE_RESULTS.md.
