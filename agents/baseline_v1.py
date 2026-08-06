"""
baseline_v1.py

Single-prompt classifier for AIOps alerts. The v1 baseline: one system prompt
with the schema encoded as rules, one user prompt containing the alert data,
one Claude call, one JSON parse. Nothing fancy.

Exists to establish a floor. If v1 already scores well, v2's added complexity
has to earn its keep against that number.

Usage:
    from agents.baseline_v1 import classify_alert
    result = classify_alert(alert_dict)
    # result: {"severity": 2, "root_cause_bucket": "capacity",
    #          "should_escalate": True, "reasoning": "..."}
    # or {"parse_error": True, "raw_response": "...", "error": "..."} on failure
"""

import json
import os
from typing import Any

from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()

MODEL = "claude-sonnet-4-5"  # Sonnet: workhorse for classification. See Guide 04 for why not Opus.
MAX_TOKENS = 400              # Enough for JSON output with a reasoning sentence.
TEMPERATURE = 0               # Deterministic output for reproducible evals.

VALID_SEVERITIES = {0, 1, 2, 3}
VALID_ROOT_CAUSES = {
    "capacity", "service_down", "network", "auth",
    "database", "cascade", "data_quality", "unknown",
}

SYSTEM_PROMPT = """You are an AIOps classification agent. Your job is to classify IT alerts into structured labels that drive downstream product actions:
  - severity determines alert channel routing
  - should_escalate determines whether a human is paged now
  - root_cause_bucket determines which runbook fires

For each alert, output a single JSON object with exactly these keys:
  severity: integer 0-3
    0 = info (tracking only, no action)
    1 = warn (heads-up, fix during work hours)
    2 = high (needs attention within a few hours)
    3 = critical (page immediately, customer-visible outage or imminent)

  root_cause_bucket: string, one of:
    capacity, service_down, network, auth, database,
    cascade, data_quality, unknown

  should_escalate: boolean
    Decoupled from severity. Ask: does a human need to be interrupted RIGHT NOW?
    During a scheduled maintenance window, even a sev 3 may not escalate.

  reasoning: string (one sentence)
    Your justification. What signal drove the classification.

Critical rules:
  1. If context is insufficient to determine root cause, use "unknown".
     Never guess. Calibrated uncertainty is more valuable than confident wrong.
  2. Severity is state; escalate is action. They can vary independently.
  3. Return ONLY the JSON object. No prose, no code blocks, no explanation."""


def format_alert_prompt(alert: dict[str, Any]) -> str:
    """Build the per-alert user prompt from raw_text + context."""
    ctx = alert.get("context", {})
    ctx_lines = "\n".join(f"  {k}: {v}" for k, v in ctx.items())
    return (
        f"Alert:\n"
        f"raw_text: {alert['raw_text']!r}\n"
        f"context:\n{ctx_lines}\n\n"
        f"Classify."
    )


def _parse_response(raw: str) -> dict[str, Any]:
    """Parse the model's response into a validated result dict.

    Handles code-fence wrapping (```json ... ```) if the model adds it despite
    instructions. Validates enum values and boolean type. Returns a parse_error
    dict with diagnostic info on any failure.
    """
    text = raw.strip()
    # Strip common code-fence wrappers if the model added them
    if text.startswith("```"):
        lines = text.split("\n")
        # Remove first line (```json or similar) and last line if it's ```
        end = -1 if lines[-1].strip().startswith("```") else len(lines)
        text = "\n".join(lines[1:end])

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as e:
        return {"parse_error": True, "raw_response": raw, "error": f"JSON decode: {e}"}

    required = {"severity", "root_cause_bucket", "should_escalate", "reasoning"}
    missing = required - set(parsed.keys())
    if missing:
        return {"parse_error": True, "raw_response": raw,
                "error": f"Missing keys: {sorted(missing)}"}

    if parsed["severity"] not in VALID_SEVERITIES:
        return {"parse_error": True, "raw_response": raw,
                "error": f"Invalid severity: {parsed['severity']}"}

    if parsed["root_cause_bucket"] not in VALID_ROOT_CAUSES:
        return {"parse_error": True, "raw_response": raw,
                "error": f"Invalid root_cause_bucket: {parsed['root_cause_bucket']}"}

    if not isinstance(parsed["should_escalate"], bool):
        return {"parse_error": True, "raw_response": raw,
                "error": f"should_escalate not boolean: {parsed['should_escalate']!r}"}

    return parsed


def classify_alert(alert: dict[str, Any], client: Anthropic | None = None) -> dict[str, Any]:
    """Classify a single alert using the v1 single-prompt baseline.

    Args:
        alert: Alert dict with raw_text + context (labels/metadata ignored here).
        client: Optional pre-initialized Anthropic client to reuse across calls.

    Returns:
        Classification dict with severity, root_cause_bucket, should_escalate,
        reasoning. On parse failure: dict with parse_error=True + raw_response
        + error message for post-mortem.
    """
    if client is None:
        client = Anthropic()

    user_prompt = format_alert_prompt(alert)

    response = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        temperature=TEMPERATURE,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_prompt}],
    )

    return _parse_response(response.content[0].text)


if __name__ == "__main__":
    # Smoke test: run one alert directly to verify the pipeline works.
    sample_alert = {
        "raw_text": "Host db-primary memory usage 91% for 12 min",
        "context": {
            "host": "db-primary",
            "environment": "production",
            "service": "users-db",
            "metric": "memory.used_percent",
            "value": 91,
            "window_min": 12,
            "history_24h": "avg 62%, peak 78%",
            "recent_deploys": "none in last 6h",
        },
    }
    result = classify_alert(sample_alert)
    print(json.dumps(result, indent=2))
