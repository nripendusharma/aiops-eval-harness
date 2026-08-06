# agents/

Home of the two agent implementations that this harness evaluates.

## Contents (when complete)

- `baseline_v1.py` — single-prompt classifier. One call to Claude Sonnet, JSON output. Deliberately the simplest possible baseline.
- `baseline_v2.py` — multi-step agent with a human-in-the-loop (HITL) gate. Enriches context, checks for cross-alert correlation, decides whether to escalate or route to a human queue.

## Current status

Empty. `baseline_v1.py` lands in **Learning Guide 04**, `baseline_v2.py` in **Learning Guide 05**.

## Design rule

Every agent implementation is a self-contained file. No shared abstractions until they earn their keep. The point of this project is legibility — a reader should be able to open one agent file and understand it top to bottom.
