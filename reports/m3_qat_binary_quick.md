| Arm | File bytes | FP32 training state (not deployed) | Validation success mean ± sd | Per seed | Before training |
|---|---:|---:|---|---|---|
| Q1_bf32_teacherinit | 16,458 | 254,316 | 7.0 ± 8.8 | [0.78, 13.28] | [0.0, 0.0703125] |
| D1_int4_h72 | 16,620 | 112,624 | 0.0 ± 0.0 | [0.0, 0.0] | [None, None] |
| Q2_bf64_teacherinit | 23,032 | 461,324 | 6.2 ± 0.0 | [6.25, 6.25] | [0.015625, 0.0234375] |
| D2_int4_h88 | 22,236 | 154,544 | 0.0 ± 0.0 | [0.0, 0.0] | [None, None] |
| Q3_bf32_randominit | 16,458 | 254,316 | 0.0 ± 0.0 | [0.0, 0.0] | [None, None] |

| Comparison | Mean Δ (pp) | Seed t-CI95 | Per seed | Pooled McNemar p | Pre-registered verdict |
|---|---:|---|---|---:|---|
| Q1_bf32_teacherinit - D1_int4_h72 | +7.03 | [-72.38, +86.45] | [0.78, 13.28] | 7.63e-06 | inconclusive |
| Q2_bf64_teacherinit - D2_int4_h88 | +6.25 | [+6.25, +6.25] | [6.25, 6.25] | 3.05e-05 | better |
| Q1_bf32_teacherinit - Q3_bf32_randominit | +7.03 | [-72.38, +86.45] | [0.78, 13.28] | 7.63e-06 | inconclusive |
