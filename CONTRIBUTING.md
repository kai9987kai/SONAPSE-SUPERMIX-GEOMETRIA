# Contributing

1. Run `python -m pytest -q` and `geometria baseline reproduce` before opening a pull request.
2. New experiments go in `experiments/`, must append evidence records, and must state their split and seed count.
3. Never edit files in `geometria/baselines/ascent_vendor/`; their hashes are tested.
4. Negative results go in NEGATIVE_RESULTS.md. Nothing is deleted from evidence/runs/.
5. Do not copy code from non-MIT-compatible sources (see docs/LICENSING_AUDIT.md).
