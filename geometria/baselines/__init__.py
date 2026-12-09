"""Baseline import layer.

`ascent_vendor/` holds byte-identical copies of seven modules from kai9987kai/SONAPSE-PICO-ASCENT at commit
81e0e51669c0667c80bf7016ff7dccf004269fb9 (MIT, see ascent_vendor/LICENSE.ascent). They define the GridWorld task,
experts, the .pico v1/v2 reader/writer, the GRU runtime, the ASCE filters and the statistics helpers. GEOMETRIA does
not modify them; `geometria.baselines.provenance.verify_vendor()` checks their hashes.
"""
