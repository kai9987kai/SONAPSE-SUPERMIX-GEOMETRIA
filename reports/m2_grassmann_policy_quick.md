Primary criterion (B − A ≥ 5 pp with seed CI > 0): **not supported (null or negative)**

| Arm | H | Params | INT8 file bytes | fp32 success mean ± sd (median) | INT8 success mean | per-seed fp32 |
|---|---:|---:|---:|---|---:|---|
| A_gru | 32 | 8,676 | 10,120 | 0.0 ± 0.0 (0.0) | 0.0 | [0.0, 0.0] |
| A2_gru_bytes_matched | 35 | 9,804 | 11,312 | 0.0 ± 0.0 (0.0) | 0.0 | [0.0, 0.0] |
| B_grassmann_factorised | 26 | 8,538 | 11,198 | 0.0 ± 0.0 (0.0) | 0.0 | [0.0, 0.0] |
| C_symmetric_control | 26 | 8,538 | 11,198 | 0.0 ± 0.0 (0.0) | 0.0 | [0.0, 0.0] |
| D_grassmann_full | 25 | 8,462 | 10,772 | 0.0 ± 0.0 (0.0) | 0.0 | [0.0, 0.0] |

| Comparison | Metric | Mean Δ (pp) | Seed t-CI95 | Per seed | Pooled McNemar p |
|---|---|---:|---|---|---:|
| B_grassmann_factorised - A_gru | success_fp32 | +0.00 | [+0.00, +0.00] | [0.0, 0.0] | 1 |
| B_grassmann_factorised - A_gru | success_int8 | +0.00 | [+0.00, +0.00] | [0.0, 0.0] | 1 |
| C_symmetric_control - A_gru | success_fp32 | +0.00 | [+0.00, +0.00] | [0.0, 0.0] | 1 |
| C_symmetric_control - A_gru | success_int8 | +0.00 | [+0.00, +0.00] | [0.0, 0.0] | 1 |
| D_grassmann_full - A_gru | success_fp32 | +0.00 | [+0.00, +0.00] | [0.0, 0.0] | 1 |
| D_grassmann_full - A_gru | success_int8 | +0.00 | [+0.00, +0.00] | [0.0, 0.0] | 1 |
| B_grassmann_factorised - C_symmetric_control | success_fp32 | +0.00 | [+0.00, +0.00] | [0.0, 0.0] | 1 |
| B_grassmann_factorised - A2_gru_bytes_matched | success_int8 | +0.00 | [+0.00, +0.00] | [0.0, 0.0] | 1 |
