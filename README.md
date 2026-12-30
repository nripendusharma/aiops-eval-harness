# aiops-eval-harness

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![LLM: Claude Sonnet](https://img.shields.io/badge/LLM-Claude%20Sonnet-8A2BE2)](https://www.anthropic.com/)
[![Methodology on Substack](https://img.shields.io/badge/Methodology-Substack-orange)](https://nripendusharma.substack.com)

> Evals-first AIOps. What actually breaks when you point an LLM agent at IT alerts.

## Headline results — v2 vs v1

| Metric | v1 (single-prompt) | v2 (3-step + HITL gate) | Δ |
|---|---|---|---|
| Overall (3-field exact match) | 20.0% | **55.6%** (auto-only) | +35.6 pts |
| Escalate F1 | 58.8% | **87.5%** (auto-only) | +28.7 pts |
| Escalate precision (false-positive rate) | 71.4% | **100%** (zero FPs) | +28.6 pts |
| Severity macro-F1 | 62.4% | **70.7%** | +8.3 pts |
| Auth-class F1 | 0.0% | **100%** | +100 pts |
| Root-cause macro-F1 | 64.5% | 64.4% | flat |
| Gate rate (queued for human) | n/a | 10% (2/20) | — |

v2 architecture: three steps, **Extract, Classify (with confidence), then Route by seven ordered escalation policies**, plus a confidence gate that sends unsure alerts to a person. Checked alert by alert, the steps and the policies did the work: v2 fixed 6 of v1's 7 wrong escalation decisions on its own, and the two alerts it sent to a person were ones v1 already had right. It also introduced the worst miss: a checkout outage (`alert-0004`) that v1 had caught was suppressed by the same cascade policy that removed both false alarms. Full scorecards in [`/scorecards`](./scorecards); methodology write-up on [Substack](https://nripendusharma.substack.com).

**Status:** v0.2 shipped 2026-08-07. v0.3 in planning — expanding the golden dataset from 20 → 60 alerts and adding a formal failure-mode taxonomy.

## What is this

An open-source evaluation harness for AIOps agents — the AI systems that observability platforms like [LogicMonitor Edwin AI](https://www.logicmonitor.com/edwin-ai), Datadog Bits AI, PagerDuty AIOps, Moogsoft, and BigPanda use to reduce alert noise, correlate signals, and suggest root causes on IT infrastructure incidents.

## Why it exists

The whole AIOps market is racing to bolt LLM agents onto monitoring data. But nobody publishes eval methodology or failure modes.

Most AI product claims fail the same way in production: teams demo happy-path prompts, then fold when real-world data hits. Evals catch this before customers do. This project shows how to build one from scratch for an AIOps use case, in Python, in a weekend.

## What's inside

| Path | What it is |
|---|---|
| `data/golden.jsonl` | 20 hand-labeled synthetic IT alerts (severity 0-3, 8 root-cause buckets, escalate y/n) |
| `agents/baseline_v1.py` | Single-prompt classifier (Claude Sonnet) |
| `agents/baseline_v2.py` | Multi-step agent with a human-in-the-loop gate |
| `evals/` | Scoring loop, precision/recall/F1 math, failure-mode taxonomy |
| `scorecards/` | Dated results, one file per run |

## How to run

```bash
git clone https://github.com/nripendusharma/aiops-eval-harness.git
cd aiops-eval-harness
python -m venv .venv
source .venv/bin/activate         # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env              # then edit .env with your ANTHROPIC_API_KEY
python evals/run.py --agent v1
```

Cost per full run: under $0.50 in Anthropic API charges at current Sonnet pricing.

## Design choices

- **No framework.** No LangChain, no DSPy, no braintrust. Raw `anthropic.Anthropic()`, plain Python, JSONL. The whole point is readable, from-scratch eval methodology.
- **Synthetic data.** Real IT alerts contain PII and vendor-specific formatting. Synthetic gives us fair, shareable ground truth.
- **Two agent versions.** v1 (dumb single-prompt baseline) exists specifically so v2 (multi-step + HITL) has something concrete to beat.

## Companion writeups

- Substack post 1: *"I pointed an LLM agent at 20 IT alerts and built the scorecard. Here's what actually breaks."* — publishing shortly on [Substack](https://nripendusharma.substack.com)
- Substack post 2: *"v2 vs v1: what a three-step agent + HITL confidence gate actually changes."* — draft in progress

## License

MIT — see [`LICENSE`](./LICENSE).

## Author

**Nripendu Sharma** — Product Manager (AI Platform, Agentic AI, Responsible AI). [LinkedIn](https://linkedin.com/in/nripendusharma) · [Portfolio](https://nripendusharma.github.io/Nripendu-portfolio/) · [Substack](https://nripendusharma.substack.com)
