# Benchmark protocol

## PICO GridWorld splits (layout seeds)

| Split | Seeds | Use |
|---|---|---|
| train | 10,000 – 899,999 | training data, DAgger |
| dev | 1,000,000 – 1,000,511 | screening and selection |
| validation | 1,500,000 – 1,501,023 | selection |
| hist_* | 2,000,000+, 2,100,000+, 2,473,000+ | reproduction of earlier reports only; publicly examined |
| **geometria_locked** | **7,300,000 – 7,304,095** | held out. Opened only for frozen finalists whose SHA-256 is written down beforehand. Not used by SONAPSE-PICO, PICO2 or ASCENT (grep of their sources at the pinned commits). |

`geometria.compression.pico_sweep` refuses non-selection splits. A test asserts the locked range is disjoint from every other range.

Note: ASCENT's `dev`/`validation` sets were used to select the ASCENT finalists, so their dev-split scores here are optimistic for those models.

## Rules

1. Acceptance criteria are written before an evaluation is run.
2. Screening may use 1–3 seeds and must say so. Final comparisons use at least 5 training seeds.
3. Binary success: Wilson 95% intervals; paired comparisons on the same layouts with exact McNemar tests.
4. Compression results report actual file bytes. Effective bits per weight is computed from exported payload bytes.
5. Every run appends an evidence record; failed runs are recorded, not dropped.
6. No hyperparameter is chosen on `geometria_locked`.

## Pre-registered Milestone 2 criteria (written before any Milestone 2 run)

* Comparison: GRU-H policy vs GRU-H' + Grassmann mixer over the last k hidden states, with H' chosen so parameter counts match within 5%, and a second comparison matched on exported bytes.
* Training: same data, same DAgger rounds, same optimiser budget; 5 seeds each.
* Primary metric: closed-loop success on `validation` (1,024 layouts), paired by layout.
* "Grassmann helps" requires a seed-mean improvement of at least 5 percentage points with a paired 95% CI excluding 0. Otherwise the result is reported as null or negative.
