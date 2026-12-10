### Receiver `m2gru` (validation n=1024): intact 68.4%, wipe at step 20 65.1%

| Source | ridge | procrustes | cca | mlp | binary | random | zero | shuffled | mismatch | ridge R² | binary bytes | Transfer demonstrated | ridge − zero (pp, p) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| mapper | 69.6 | 60.1 | 69.6 | 68.0 | 67.7 | 58.3 | 68.8 | 68.3 | 60.4 | 0.74 | 1,870 | no (recovery 1.39) | +0.8, 0.63 |
| pico1 | 69.3 | 67.3 | 69.4 | 70.0 | 69.3 | 63.3 | 68.8 | 67.7 | 60.4 | 0.82 | 1,968 | no (recovery 1.30) | +0.5, 0.79 |
| pico1+mapper | 70.4 | 66.6 | 70.4 | 68.3 | 68.8 | 61.1 | 68.8 | 67.8 | 60.8 | 0.85 | 3,662 | yes (recovery 1.64) | +1.6, 0.31 |

### Receiver `core28` (validation n=1024): intact 66.2%, wipe at step 20 62.4%

| Source | ridge | procrustes | cca | mlp | binary | random | zero | shuffled | mismatch | ridge R² | binary bytes | Transfer demonstrated | ridge − zero (pp, p) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| pico1 | 65.7 | 66.3 | 65.7 | 66.8 | 65.0 | 61.8 | 62.9 | 63.2 | 64.3 | 0.85 | 1,948 | no (recovery 0.87) | +2.8, 0.031 |
| mapper | 65.2 | 64.1 | 65.2 | 66.8 | 63.1 | 61.8 | 62.9 | 62.4 | 61.9 | 0.73 | 1,850 | no (recovery 0.74) | +2.3, 0.062 |
