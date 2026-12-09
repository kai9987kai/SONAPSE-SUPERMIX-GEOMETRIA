Primary criterion (B − A ≥ 5 pp with seed CI > 0): **not supported (null or negative)**

| Arm | H | Params | INT8 file bytes | fp32 success mean ± sd (median) | INT8 success mean | per-seed fp32 |
|---|---:|---:|---:|---|---:|---|
| A_gru | 32 | 8,676 | 10,120 | 70.1 ± 1.3 (69.8) | 70.9 | [68.36, 71.09, 69.63, 71.78, 69.82] |
| A2_gru_bytes_matched | 35 | 9,804 | 11,312 | 69.1 ± 1.7 (68.6) | 68.9 | [67.58, 68.55, 69.43, 68.07, 71.78] |
| B_grassmann_factorised | 26 | 8,538 | 11,198 | 69.2 ± 2.3 (68.6) | 69.4 | [69.04, 73.05, 68.55, 68.46, 66.7] |
| C_symmetric_control | 26 | 8,538 | 11,198 | 68.5 ± 1.4 (68.8) | 68.2 | [68.85, 67.19, 69.24, 66.89, 70.21] |
| D_grassmann_full | 25 | 8,462 | 10,772 | 70.4 ± 5.4 (73.5) | 70.8 | [66.7, 73.54, 74.32, 62.7, 74.71] |

| Comparison | Metric | Mean Δ (pp) | Seed t-CI95 | Per seed | Pooled McNemar p |
|---|---|---:|---|---|---:|
| B_grassmann_factorised - A_gru | success_fp32 | -0.98 | [-3.85, +1.90] | [0.68, 1.95, -1.07, -3.32, -3.12] | 0.178 |
| B_grassmann_factorised - A_gru | success_int8 | -1.56 | [-4.65, +1.53] | [1.17, 0.68, -1.66, -3.61, -4.39] | 0.0318 |
| C_symmetric_control - A_gru | success_fp32 | -1.66 | [-4.82, +1.50] | [0.49, -3.91, -0.39, -4.88, 0.39] | 0.0223 |
| C_symmetric_control - A_gru | success_int8 | -2.68 | [-6.55, +1.19] | [-0.68, -5.47, -0.39, -6.64, -0.2] | 0.000232 |
| D_grassmann_full - A_gru | success_fp32 | +0.25 | [-7.00, +7.51] | [-1.66, 2.44, 4.69, -9.08, 4.88] | 0.747 |
| D_grassmann_full - A_gru | success_int8 | -0.14 | [-6.59, +6.31] | [0.39, 0.59, 3.52, -8.98, 3.81] | 0.87 |
| B_grassmann_factorised - C_symmetric_control | success_fp32 | +0.68 | [-3.59, +4.95] | [0.2, 5.86, -0.68, 1.56, -3.52] | 0.366 |
| B_grassmann_factorised - A2_gru_bytes_matched | success_int8 | +0.41 | [-4.12, +4.94] | [0.98, 5.18, -0.29, 1.17, -4.98] | 0.593 |
