# Literature and source review (Milestone 1)

Reviewed 2026-12-09. "Verified" means checked against the primary source or re-run here. Everything else is quoted from the named source and has not been reproduced.

## Grassmann flows

* **Zhang Chong, "Attention Is Not What You Need", arXiv 2512.19428 (v1, 2025-12-22).** Causal Grassmann layer: linear reduction, local token pairs encoded as 2D subspaces via Plücker coordinates over multiscale windows, gated fusion. Reported: Wikitext-2 *validation* perplexity within about 10–15% of size-matched Transformers (13–18M params); SNLI head 0.8538 test accuracy vs 0.8511 for a Transformer head. Linear in sequence length for fixed rank.
* **Infatoshi/grassmann-flows (MIT), commit `67efbc1`.** Reports Wikitext-2 *test* perplexity 242.94 (Grassmann, 17.70M params) vs 198.17 (Transformer, 17.67M), a 22.6% gap; H100; `--epochs 20`. CUDA kernel: 9.16 ms → 4.53 ms full-model inference vs its own PyTorch Grassmann path. That is a speed-up over an unoptimised Grassmann implementation, not evidence of beating Transformer inference.
* The two gaps are on different splits (validation vs test) with possibly different settings and must not be compared as like for like.
* **Leakage audit (by inspection of `src/models/grassmann_v4.py` @ `67efbc1`).** For each offset δ, current positions `z[:, δ:]` pair with `z[:, :-δ]` (i.e. t with t−δ). Positions t < δ receive no feature and are excluded from the average by a count mask. The gate uses only h_t and g_t. No future-token access was found. We have not run their code. GEOMETRIA's mixer uses the same backward-only pairing and adds automated prefix-invariance and zero-future-gradient tests.

## LittleBit and LittleBit-2

* **Lee, Kim, You, Kim, "LittleBit", arXiv 2506.13771 (NeurIPS 2025).** `W ≈ diag(h) U_sign diag(l) V_signᵀ diag(g)`; Dual-SVID initialisation; residual compensation path; QAT. Reports about 0.1 BPW and Llama2-13B under 0.9 GB. The exact BPW formula is in its Appendix D, which we have not yet read; GEOMETRIA counts all stored bits (signs, every FP16 scale, residual paths, headers, checksum) from actual files.
* **Lee & Kim, "LittleBit-2", arXiv 2603.00042 (v2 2026-05-03).** Attributes the sub-1-bit gap to "latent geometry misalignment"; internal latent rotation and Joint-ITQ as a preconditioner with no inference cost. Algorithm details were not available in the abstract page; GEOMETRIA's joint ITQ is our reading and is labelled as such.
* **SamsungLabs/LittleBit:** CC BY-NC 4.0. Not copied (see LICENSING_AUDIT.md).
* **What GEOMETRIA found so far:** on the 256-unit PICO-1 GRU, post-training binary factorisation without QAT destroys task performance even when rotation reduces reconstruction error. The papers' results are for LLM-scale matrices with QAT; this does not contradict them.

## CellGemma

* **google/cellgemma-e4b (Apache 2.0).** Built on Gemma 4 E4B, 42 layers, 8B total parameters including embeddings, 4.5B effective (Per-Layer Embeddings are lookups). Hybrid 512-token sliding-window local plus global attention, 16K context, about 20K protein-coding genes as single tokens. Input: perturbation, top-1,000 ranked baseline genes, and the dataset-wide mean-shift ranking; output: ranked residual DE genes with +/− relative to the mean shift. Stage 2: dataset-specific MLP ExpressionDecoders (tahoe, l1000, emeraldbay, sciplex, nadig/replogle, vcc, norman, parse, dong, tisch) to continuous expression and LFC. Research use only; not for clinical use.
* Tahoe Pearson Δ, as published (not GEOMETRIA results): unseen pert./cell 0.76 vs mean-shift 0.56; unseen perturbation 0.56 vs 0.26; unseen mechanism 0.56 vs 0.30; unseen cell line 0.73 vs 0.59. The card lists 32 splits across 10 datasets.
* Running the 8B model needs far more than the CPU budget here; Milestone 5 will use a small public dataset and a mean-shift baseline instead, with clear labelling of data origin.

## RuxyTrace thought transfer

* Recordings from Kunz et al. (Cell 2025): 128 speech-cortex electrodes, silent sentences from a 50-word vocabulary, about 1,000 recordings per participant. Adapter under 1% of Qwen's size (recurrent encoder + cross-attention projector) producing 40 vectors injected at layer 18 of 28 of a frozen Qwen2.5-7B.
* T12, 100 test recordings: 21 exact, 23 one word off; zero exact with a swapped recording. 4-way meaning match 62/100 with chain of thought, 25/100 direct (chance 25), 15/100 mismatched. Llama-3.1-8B much weaker (1 exact).
* GEOMETRIA uses only the method (frozen receiver, trainable adapter, intermediate injection, swapped-input controls) between artificial models. No neural recordings are used and no thought-decoding claim is made. Code: github.com/pioborgelt/thought-transfer (licence not yet checked).

## SONAPSE / SUPERMIX ecosystem

* 35 repositories cloned at pinned commits; see `model_registry/repositories.json`. 59 public HF models and 6 public datasets listed in `model_registry/hf_inventory.json` (not downloaded).
* **SONAPSE-PICO `fce93a2`:** 13×13 POMDP grid, 55-d observation, GRU-256 INT4 QAT teacher, 129,896 B, SHA-256 `96d2bff1…12a5`. Its own report: 80.7% on its test split, sensor noise collapses all learned models, Procrustes hidden KD indistinguishable from shuffled controls (null result), connectome below GRU at matched params.
* **SONAPSE-PICO-ASCENT `81e0e51`:** reproduces all historical counts, distilled students from 444 B to 9.8 KB (core28 4,888 B: 67.7% on its locked final split), 548 B consensus filter equal to the original 4,112 B gate, C99 runtime parity. Vendored here.
* **SONAPSE-PICO2 `40b4d35`:** gated memory helps at 5% flips (+36.2 pp) but costs −11.2 pp clean.
* **SONAPSE-Twin-Lab `d6d0fdf`:** Node.js shard runner with atomic receipts; toy baselines only.
* **Directive values checked against sources:** see `geometria/baselines/reproduce.py::DIRECTIVE_DISCREPANCIES`. "201/242" does not exist in the sources (201/256 fresh set, 166/200 TEST0). "≈219,092 parameters" does not match the 241,412 stored values. 28.41× (129,896 / 4,572) is confirmed.

## Not yet reviewed (next pass)

LittleBit Appendix D (BPW formula), the LittleBit-2 full algorithm, the CellGemma technical report PDF and inference guide, Gemma 4 E4B PLE details, the AI Village PICO paper and C99 merge request, the MICROLEX WordNet evaluation data, the moon-line row-wise INT4 experiment.
