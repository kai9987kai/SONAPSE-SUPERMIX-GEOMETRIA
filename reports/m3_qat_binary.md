| Arm | File bytes | FP32 training state (not deployed) | Validation success mean ± sd | Per seed | Before training |
|---|---:|---:|---|---|---|
| Q1_bf32_teacherinit | 16,458 | 254,316 | 71.8 ± 2.0 | [73.05, 69.53, 72.95] | [0.001953125, 0.0908203125, 0.021484375] |
| D1_int4_h72 | 16,620 | 112,624 | 70.0 ± 1.9 | [67.87, 71.19, 71.0] | [None, None, None] |
| Q2_bf64_teacherinit | 23,032 | 461,324 | 77.0 ± 2.3 | [79.3, 77.15, 74.61] | [0.0283203125, 0.029296875, 0.052734375] |
| D2_int4_h88 | 22,236 | 154,544 | 71.5 ± 2.1 | [69.14, 73.05, 72.46] | [None, None, None] |
| Q3_bf32_randominit | 16,458 | 254,316 | 63.2 ± 0.7 | [62.79, 63.96, 62.79] | [None, None, None] |

| Comparison | Mean Δ (pp) | Seed t-CI95 | Per seed | Pooled McNemar p | Pre-registered verdict |
|---|---:|---|---|---:|---|
| Q1_bf32_teacherinit - D1_int4_h72 | +1.82 | [-6.67, +10.32] | [5.18, -1.66, 1.95] | 0.048 | inconclusive |
| Q2_bf64_teacherinit - D2_int4_h88 | +5.47 | [-4.90, +15.84] | [10.16, 4.1, 2.15] | 1.19e-09 | inconclusive |
| Q1_bf32_teacherinit - Q3_bf32_randominit | +8.66 | [+2.00, +15.31] | [10.25, 5.57, 10.16] | 2.44e-19 | better |
