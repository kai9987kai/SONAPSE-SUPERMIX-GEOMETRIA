Transitions: 7,721 train / 3,156 dev.

| Arm | Change F1 (mean, per seed) | Precision | Recall | Bit acc | Exact frame |
|---|---|---:|---:|---:|---:|
| persistence | 0.0 [0.0] | 0.0 | 0.0 | 85.59 | 6.0 |
| mean_shift | 0.0 [0.0] | 0.0 | 0.0 | 85.59 | 6.0 |
| direct | 57.6 [57.6] | 76.2 | 46.4 | 90.18 | 0.8 |
| residual | 53.0 [53.0] | 65.2 | 44.7 | 88.59 | 0.5 |
| gcre | 44.1 [44.1] | 45.0 | 43.2 | 84.22 | 0.0 |
| gcre_thr | 6.9 [6.9] | 46.7 | 3.7 | 85.52 | 2.9 |
| direct_mem | 57.4 [57.4] | 76.5 | 45.9 | 90.17 | 0.8 |
| residual_mem | 54.8 [54.8] | 65.3 | 47.2 | 88.78 | 0.5 |
| gcre_mem | 46.2 [46.2] | 47.2 | 45.3 | 84.82 | 0.0 |

| Difference (change-F1 pp) | Mean | Per seed |
|---|---:|---|
| residual - direct | -4.59 | [-4.59] |
| gcre - direct | -13.56 | [-13.56] |
| direct_mem - direct | -0.27 | [-0.27] |
| residual_mem - residual | +1.72 | [1.72] |
| gcre_mem - gcre | +2.17 | [2.17] |

Pre-registered verdicts: **GCRE framing hurts**; **memory: no pre-registered effect**.
