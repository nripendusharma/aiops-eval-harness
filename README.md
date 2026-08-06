# aiops-eval-harness

> Evals-first AIOps. What actually breaks when you point an LLM agent at IT alerts.

**Status:** Work-in-progress. Actively shipping across two weekends in August 2026. Follow along on [Substack](https://nripendusharma.substack.com).

## What is this

An open-source evaluation harness for AIOps agents — the AI systems that observability platforms like [LogicMonitor Edwin AI](https://www.logicmonitor.com/edwin-ai), Datadog Bits AI, PagerDuty AIOps, Moogsoft, and BigPanda use to reduce alert noise, correlate signals, and suggest root causes on IT infrastructure incidents.

## Why it exists

The whole AIOps market is racing to bolt LLM agents onto monitoring data. But nobody publishes eval methodology or failure modes.

Most AI product claims fail the same way in production: teams demo happy-path prompts, then fold when real-world data hits. Evals catch this before customers do. This project shows how to build one from scratch for an AIOps use case, in Python, in a weekend.

## What's inside

| Path | What it is |
|---|---|
| `data/golden.jsonl` | 100 hand-labeled synthetic IT alerts (severity, root cause, escalate y/n) |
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

- Substack post 1: *"I pointed an LLM agent at 100 IT alerts and built the scorecard. Here's what actually breaks."* — link coming after v1 lands
- Substack post 2: *"v2 vs v1: what a multi-step agent + HITL gate actually changes."* — link coming after v2 lands

## License

MIT — see [`LICENSE`](./LICENSE).

## Author

**Nripendu Sharma** — Product Manager (AI Platform, Agentic AI, Responsible AI). [LinkedIn](https://linkedin.com/in/nripendusharma) · [Portfolio](https://nripendusharma.github.io/Nripendu-portfolio/) · [Substack](https://nripendusharma.substack.com)

Built while interviewing for AI PM roles at LogicMonitor, Datadog, PagerDuty, and other AIOps vendors. If you're a hiring manager at one of those and want to compare notes on evals, please reach out.
