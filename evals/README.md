# evals/

The scoring engine. Reads the golden dataset, runs an agent against it, and writes a scorecard.

## Contents (when complete)

- `run.py` — CLI entry point. `python evals/run.py --agent v1` runs the full flow end-to-end.
- `metrics.py` — precision, recall, F1 math per class (severity levels, root-cause buckets, escalate y/n).
- `failure_modes.py` — the failure-mode taxonomy scorer (Weekend 2). Counts hallucinated root causes, missed correlations, over-escalations, wrong severities, confident-wrongs.

## Current status

Empty. `metrics.py` + `run.py` land in **Learning Guide 04** alongside agent v1. `failure_modes.py` lands in **Learning Guide 06** alongside the taxonomy.
