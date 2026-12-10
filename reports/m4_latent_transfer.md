### Receiver `m2gru` (dev n=512): intact 74.6%, wipe at step 20 65.6%

| Source | ridge | procrustes | cca | mlp | binary | random | zero | shuffled | mismatch | ridge R² | binary bytes | Transfer demonstrated |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| pico1 | 74.4 | 75.2 | 74.6 | 75.4 | 71.9 | 67.2 | 70.1 | 71.3 | 65.8 | 0.82 | 1,968 | yes (recovery 0.98) |
| mapper | 73.4 | 65.0 | 73.4 | 74.2 | 74.2 | 63.5 | 70.1 | 71.9 | 64.1 | 0.74 | 1,870 | yes (recovery 0.87) |
| core28 | 75.6 | 73.8 | 75.6 | 73.4 | 72.7 | 66.4 | 70.1 | 71.3 | 62.9 | 0.68 | 372 | yes (recovery 1.11) |
| pico1+mapper | 76.4 | 73.0 | 76.4 | 76.0 | 72.3 | 65.0 | 70.1 | 71.9 | 67.0 | 0.85 | 3,662 | yes (recovery 1.20) |

### Receiver `core28` (dev n=512): intact 73.0%, wipe at step 20 62.9%

| Source | ridge | procrustes | cca | mlp | binary | random | zero | shuffled | mismatch | ridge R² | binary bytes | Transfer demonstrated |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| pico1 | 74.2 | 74.0 | 74.2 | 72.9 | 70.9 | 62.9 | 65.8 | 66.8 | 68.6 | 0.85 | 1,948 | yes (recovery 1.12) |
| mapper | 72.1 | 69.9 | 72.1 | 73.0 | 68.0 | 66.4 | 65.8 | 66.6 | 66.6 | 0.73 | 1,850 | yes (recovery 0.90) |
| m2gru | 72.5 | 70.1 | 72.5 | 73.4 | 70.7 | 68.8 | 65.8 | 65.4 | 68.6 | 0.73 | 380 | no (recovery 0.94) |
