---
license: mit
tags:
- gridworld
- binary-neural-networks
- quantization
- quantization-aware-training
- gru
- tiny-models
- reinforcement-learning
library_name: geometria
---

# SONAPSE-SUPERMIX-GEOMETRIA models (v0.3.0)

Tiny recurrent navigation policies for the PICO GridWorld, exported in the **GMTR v1** container (checksummed, every byte accounted for). Code, experiments and full reports: https://github.com/kai9987kai/SONAPSE-SUPERMIX-GEOMETRIA

These are research artifacts. Read the limitations and negative results below before quoting numbers.

## Models

| File | What it is | File bytes | Validation success (1,024 layouts) |
|---|---|---:|---:|
| `models/m3/Q2_bf64_teacherinit_s{0,1,2}.gmtr` | GRU-256, 1-bit binary low-rank factors (rank 64), QAT + distillation from PICO-1 | 23,032 | 79.3 / 77.2 / 74.6 % (mean 77.0) |
| `models/m3/Q1_bf32_teacherinit_s{0,1,2}.gmtr` | GRU-256, 1-bit factors (rank 32), same training | 16,458 | 73.1 / 69.5 / 73.0 % (mean 71.8) |
| `models/m3/Q3_bf32_randominit_s{0,1,2}.gmtr` | as Q1 but random initialisation (control) | 16,458 | mean 63.2 % |
| `models/m3/D2_int4_h88_s{0,1,2}.gmtr` | GRU-88, INT4 rows (byte-matched baseline for Q2) | 22,236 | mean 71.5 % |
| `models/m3/D1_int4_h72_s{0,1,2}.gmtr` | GRU-72, INT4 rows (byte-matched baseline for Q1) | 16,620 | mean 70.0 % |
| `models/m2/A_gru_s0.int8.gmtr` | GRU-32, INT8, imitation of the MapperExpert only (Milestone 2 arm A) | 10,120 | 68.4 % (INT8) |

Reference: the PICO-1 teacher (GRU-256, FP32, not included here) scores 83.2 % on the dev split. Success = all 5 resources collected within 60 steps on a 13×13 map, with a 5×5 egocentric view (55-float observation, 4 actions).

`SHA256SUMS` lists the hash of every file.

## Key findings (pre-registered; details in the GitHub repo)

* Post-training 1-bit factorisation of PICO-1 collapses (0–9 % success). Quantisation-aware training with distillation brings it back to 72–77 %.
* Against INT4 models with the same bytes, the 1-bit models are ahead by +1.8 pp (16 KB) and +5.5 pp (23 KB), but with 3 seeds the confidence intervals include zero: **inconclusive**.
* Teacher initialisation beats random initialisation by +8.7 pp (CI excludes zero).

## How to run

* Python: `pip install -e .` in the GitHub repo, then `geometria live models/m3/Q2_bf64_teacherinit_s0.gmtr` (terminal) or `geometria gui` (browser dashboard).
* Browser / Node: `runtime/gmtr.js` (no dependencies): `GMTR.load(bytes).step(obs) -> action`.
* C99: `runtime_c99/` in the GitHub repo.

The C99 and JavaScript runtimes chose the same action as the Python reference on all 43,792 closed-loop steps tested (max logit difference about 1e-5).

## Limitations

* One small synthetic task. These are not general-purpose models.
* 3 training seeds per arm. Model selection used the dev split; numbers above are on validation, which was also used for the M3 comparison.
* During training the 1-bit models need an FP32 shadow copy of 254–461 KB. Only the deployed bytes are counted above.
* The 4,572-byte PICO student and the PICO-1 teacher are not redistributed here.

## Licence

MIT. Environment and baseline code come from SONAPSE-PICO / SONAPSE-PICO-ASCENT (MIT). The binary-factor method is an independent implementation from the LittleBit papers' equations; no code from the CC BY-NC LittleBit repository is included.
