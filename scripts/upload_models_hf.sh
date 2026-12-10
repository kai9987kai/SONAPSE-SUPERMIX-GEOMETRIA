#!/bin/sh
# Upload every released GMTR model to the Hugging Face model repo (needs `pip install huggingface_hub` and `huggingface-cli login`).
set -e
cd "$(dirname "$0")/.."
REPO=Kai9987kai/SONAPSE-SUPERMIX-GEOMETRIA
for f in artifacts/m3/*.gmtr; do huggingface-cli upload "$REPO" "$f" "models/m3/$(basename "$f")"; done
huggingface-cli upload "$REPO" artifacts/m2/A_gru_s0.int8.gmtr models/m2/A_gru_s0.int8.gmtr
huggingface-cli upload "$REPO" runtime_js/gmtr.js runtime/gmtr.js
