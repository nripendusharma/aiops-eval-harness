# scorecards/

One markdown file per eval run. Dated so you can see how v2 improved (or regressed) versus v1 over time.

## Naming convention

`<agent>_<YYYY-MM-DD>.md` — e.g. `v1_2026-08-09.md`, `v2_2026-08-16.md`.

## What each scorecard contains

- Run metadata (date, model, dataset size, seed)
- Overall metrics (precision, recall, F1)
- Per-class breakdown (severity levels, root-cause buckets)
- Failure-mode counts (starting Weekend 2)
- Sample failures (5-10 concrete miss cases with agent output vs ground truth)

## Current status

Empty. Populated automatically by `python evals/run.py`.
