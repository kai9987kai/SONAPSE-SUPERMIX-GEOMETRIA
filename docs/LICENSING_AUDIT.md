# Licensing audit

| Source | Licence | How used in GEOMETRIA |
|---|---|---|
| SONAPSE-PICO-ASCENT `81e0e51` (`env`, `corruption`, `experts`, `policy`, `pico`, `stats`, `filters`) | MIT (Kai Piper and contributors; C runtime portions by Gemini 4 Neon, MIT) | Vendored byte-identical in `geometria/baselines/ascent_vendor/`, hashes checked by a test. Licence copied as `LICENSE.ascent`. |
| SONAPSE-PICO `fce93a2` `exports/pico-1/model.pico` | MIT | Vendored artifact (`artifacts/baselines/pico1_teacher.pico`). |
| ASCENT finalists (core28, micro14, plus52) | MIT | Vendored artifacts. |
| `model_sub5kb.pico` (Gemini 4 Argon, village-world `3630c6d`) | Declared CC0-1.0 OR MIT, but the declaration names a hash no published file has | **Not committed.** Downloaded by SHA-256 on first use, as ASCENT does. |
| Infatoshi/grassmann-flows `67efbc1` | MIT | Read for the leakage audit and layer order. No code copied. |
| SamsungLabs/LittleBit (LittleBit, LittleBit-2) | CC BY-NC 4.0 | **No code copied or read into this repository.** `binary_factor.py` was written from the equations in arXiv 2506.13771 and the abstract of 2603.00042. Methods are not copyrightable; the attribution is in the module docstring. |
| google/cellgemma-e4b | Apache 2.0 | Not used yet. |
| pioborgelt/thought-transfer | not yet checked | Not used. |
| Two-Soma-Neuron-Lab | GPL | Do not import code into this MIT repository. |
| SONAPSE-MORPHOGENESIS, SONAPSE-SUPERMIX-PROMETHEUS-PRIME | Apache 2.0 | Compatible with attribution; nothing imported yet. |
| SONAPSE-SUPERMIX-PROMETHEAN | no licence file found | Treat as all rights reserved until the owner adds one. |
