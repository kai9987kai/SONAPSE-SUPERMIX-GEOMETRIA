| Arm | H | Params | d=10 | d=30 | d=60 | d=120 | d=240 | Primary (60,120) | Per seed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| gru | 32 | 5,004 | 85.2 | 71.5 | 62.9 | 50.8 | 46.9 | 56.8 | [56.84] |
| lstm | 27 | 4,980 | 52.3 | 35.5 | 23.8 | 14.5 | 12.5 | 19.1 | [19.14] |
| grass_gru | 29 | 5,059 | 98.0 | 99.2 | 97.7 | 98.0 | 91.8 | 97.9 | [97.85] |
| sym_gru | 29 | 5,059 | 100.0 | 99.6 | 100.0 | 97.7 | 85.5 | 98.8 | [98.83] |

| Comparison | Mean Δ (pp) | Seed t-CI95 | Per seed |
|---|---:|---|---|
| grass_gru - gru | +41.02 | [+nan, +nan] | [41.02] |
| grass_gru - sym_gru | -0.98 | [+nan, +nan] | [-0.98] |
| grass_gru - lstm | +78.71 | [+nan, +nan] | [78.71] |

Pre-registered verdict for grass_gru: **null** (chance = 8.3%).
