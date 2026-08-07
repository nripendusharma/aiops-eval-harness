"""
baseline_v2.py

Three-step agent pipeline for AIOps alert triage. Improvement over v1 comes
from architecture, not model choice -- same claude-sonnet-4-5, same alerts,
same taxonomy. What changed:

    alert
      |
      v
    [Step A: EXTRACT]   -> feature dict (booleans + enums)
      |
      v
    [Step B: CLASSIFY]  -> severity + root_cause + confidence + disconfirming
      |
      v
    [Gate: deterministic] min(confidence) < threshold?
      |               |
      | pass          | fail
      v               v
    [Step C: ROUTE] [Queue for human]
     should_escalate  escalate = None
      |               |
      +-------+-------+
              v
        final result

Design rules encoded here (see learning-guides/05-agent-v2.pdf):
  - Same MODEL + TEMPERATURE as v1 (honest comparison)
  - Prompts live in v2_prompts.py (separated so they can be reviewed alone)
  - Gate threshold configurable, default 0.65
  - Every intermediate output is preserved in the return dict for post-mortem
  - Parse errors at any step surface with failed_step to localize the bug

Usage:
    from agents.baseline_v2 import classify_alert
    result = classify_alert(alert_dict)
    if result.get("gate_status") == "queued":
        # human reviews; escalate deliberately None
        ...
    else:
        # auto-decided; result["should_escalate"] is True or False
        ...
"""

import json
import os
from typing import Any

from anthropic import Anthropic
from dotenv import load_dotenv

from agents.v2_prompts import (
    EXTRACT_SYSTEM_PROMPT,
    CLASSIFY_SYSTEM_PROMPT,
    ROUTE_SYSTEM_PROMPT,
    format_extract_user_prompt,
    format_classify_user_prompt,
    format_route_user_prompt,
    VALID_SEVERITIES,
    VALID_ROOT_CAUSES,
    VALID_RESOURCE_TYPES,
    VALID_MATCHED_POLICIES,
)

load_dotenv()

MODEL = "claude-sonnet-4-5"       # Same as v1 -- architecture is the variable, not the model.
MAX_TOKENS_EXTRACT = 300           # Small structured feature dict.
MAX_TOKENS_CLASSIFY = 500          # Includes disconfirming_evidence array + reasoning.
MAX_TOKENS_ROUTE = 200             # Tiny: bool + int + one sentence.
TEMPERATURE = 0                    # Deterministic for reproducible evals.

DEFAULT_GATE_THRESHOLD = 0.65      # Guide 05 starting value; tune from calibration plot post-run.


# --------------------------------------------------------------------------
# Response parsing helpers
# --------------------------------------------------------------------------

def _strip_code_fences(raw: str) -> str:
    """Strip ```json ... ``` wrappers if the model added them despite instructions."""
    text = raw.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        end = -1 if lines[-1].strip().startswith("```") else len(lines)
        text = "\n".join(lines[1:end])
    return text


def _parse_error(step: str, raw: str, msg: str) -> dict[str, Any]:
    """Uniform parse-error return shape across all three steps."""
    return {
        "parse_error": True,
        "failed_step": step,
        "raw_response": raw,
        "error": msg,
    }


def _parse_extract_response(raw: str) -> dict[str, Any]:
    """Validate features dict from Step A."""
    text = _strip_code_fences(raw)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as e:
        return _parse_error("extract", raw, f"JSON decode: {e}")

    required_bools = {
        "is_customer_facing", "is_cascade_symptom", "is_maintenance_window",
        "is_auth_related", "is_transient",
    }
    missing = required_bools - set(parsed.keys())
    if missing:
        return _parse_error("extract", raw, f"Missing keys: {sorted(missing)}")

    for key in required_bools:
        if not isinstance(parsed[key], bool):
            return _parse_error("extract", raw, f"{key} not boolean: {parsed[key]!r}")

    if "resource_type" not in parsed:
        return _parse_error("extract", raw, "Missing key: resource_type")
    if parsed["resource_type"] not in VALID_RESOURCE_TYPES:
        return _parse_error("extract", raw,
                            f"Invalid resource_type: {parsed['resource_type']!r}")

    # imminence_hours: number or null
    if "imminence_hours" not in parsed:
        return _parse_error("extract", raw, "Missing key: imminence_hours")
    imm = parsed["imminence_hours"]
    if imm is not None and not isinstance(imm, (int, float)):
        return _parse_error("extract", raw,
                            f"imminence_hours not number or null: {imm!r}")

    return parsed


def _parse_classify_response(raw: str) -> dict[str, Any]:
    """Validate classification dict from Step B."""
    text = _strip_code_fences(raw)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as e:
        return _parse_error("classify", raw, f"JSON decode: {e}")

    required = {
        "severity", "root_cause_bucket",
        "confidence_severity", "confidence_root_cause",
        "disconfirming_evidence", "reasoning",
    }
    missing = required - set(parsed.keys())
    if missing:
        return _parse_error("classify", raw, f"Missing keys: {sorted(missing)}")

    if parsed["severity"] not in VALID_SEVERITIES:
        return _parse_error("classify", raw, f"Invalid severity: {parsed['severity']!r}")

    if parsed["root_cause_bucket"] not in VALID_ROOT_CAUSES:
        return _parse_error("classify", raw,
                            f"Invalid root_cause_bucket: {parsed['root_cause_bucket']!r}")

    for k in ("confidence_severity", "confidence_root_cause"):
        v = parsed[k]
        if not isinstance(v, (int, float)) or not 0.0 <= v <= 1.0:
            return _parse_error("classify", raw, f"{k} not in [0,1]: {v!r}")

    de = parsed["disconfirming_evidence"]
    if not isinstance(de, list) or len(de) > 3:
        return _parse_error("classify", raw,
                            f"disconfirming_evidence must be list of <=3 items: {de!r}")
    if not all(isinstance(s, str) for s in de):
        return _parse_error("classify", raw, "disconfirming_evidence items must be strings")

    return parsed


def _parse_route_response(raw: str) -> dict[str, Any]:
    """Validate routing dict from Step C."""
    text = _strip_code_fences(raw)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as e:
        return _parse_error("route", raw, f"JSON decode: {e}")

    required = {"should_escalate", "matched_policy", "rationale"}
    missing = required - set(parsed.keys())
    if missing:
        return _parse_error("route", raw, f"Missing keys: {sorted(missing)}")

    if not isinstance(parsed["should_escalate"], bool):
        return _parse_error("route", raw,
                            f"should_escalate not boolean: {parsed['should_escalate']!r}")

    if parsed["matched_policy"] not in VALID_MATCHED_POLICIES:
        return _parse_error("route", raw,
                            f"Invalid matched_policy: {parsed['matched_policy']!r}")

    if not isinstance(parsed["rationale"], str):
        return _parse_error("route", raw,
                            f"rationale not string: {parsed['rationale']!r}")

    return parsed


# --------------------------------------------------------------------------
# LLM step callers
# --------------------------------------------------------------------------

def _call_extract(alert: dict[str, Any], client: Anthropic) -> dict[str, Any]:
    response = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS_EXTRACT,
        temperature=TEMPERATURE,
        system=EXTRACT_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": format_extract_user_prompt(alert)}],
    )
    return _parse_extract_response(response.content[0].text)


def _call_classify(alert: dict[str, Any], features: dict[str, Any],
                   client: Anthropic) -> dict[str, Any]:
    response = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS_CLASSIFY,
        temperature=TEMPERATURE,
        system=CLASSIFY_SYSTEM_PROMPT,
        messages=[{"role": "user",
                   "content": format_classify_user_prompt(alert, features)}],
    )
    return _parse_classify_response(response.content[0].text)


def _call_route(alert: dict[str, Any], features: dict[str, Any],
                classification: dict[str, Any], client: Anthropic) -> dict[str, Any]:
    response = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS_ROUTE,
        temperature=TEMPERATURE,
        system=ROUTE_SYSTEM_PROMPT,
        messages=[{"role": "user",
                   "content": format_route_user_prompt(alert, features, classification)}],
    )
    return _parse_route_response(response.content[0].text)


# --------------------------------------------------------------------------
# Gate (deterministic, no LLM)
# --------------------------------------------------------------------------

def _apply_gate(classification: dict[str, Any],
                threshold: float) -> tuple[bool, float, str]:
    """Return (passed, min_confidence, gate_reason).

    passed=True means proceed to Step C.
    passed=False means queue for human review; escalate stays None.

    Deterministic on purpose. See Guide 05 s.5: the model self-reports badly
    on escalate; asking it to self-report on "should I ask a human" would
    replicate the failure. Deterministic gate is inspectable and auditable.
    """
    c_sev = classification["confidence_severity"]
    c_rc = classification["confidence_root_cause"]
    min_c = min(c_sev, c_rc)

    if min_c >= threshold:
        return True, min_c, f"Passed gate (min confidence {min_c:.2f} >= {threshold})"

    which = "severity" if c_sev < c_rc else "root_cause"
    reason = (f"Queued: confidence_{which}={min_c:.2f} < threshold {threshold}. "
              f"Human review required.")
    return False, min_c, reason


# --------------------------------------------------------------------------
# Main entry point
# --------------------------------------------------------------------------

def classify_alert(alert: dict[str, Any],
                   client: Anthropic | None = None,
                   gate_threshold: float = DEFAULT_GATE_THRESHOLD) -> dict[str, Any]:
    """Run the full v2 pipeline on one alert.

    Args:
        alert: Alert dict with raw_text + context. Labels/metadata ignored here.
        client: Optional pre-initialized Anthropic client for reuse (prompt caching).
        gate_threshold: Minimum confidence for auto-decide. Below this, alert queues.

    Returns:
        Success dict with top-level v1-compatible fields (severity, root_cause_bucket,
        should_escalate, reasoning) PLUS v2-specific fields (gate_status, gate_reason,
        matched_policy, rationale, confidence_severity, confidence_root_cause,
        min_confidence) PLUS full intermediate outputs (features, classification_raw,
        routing_raw) for post-mortem.

        should_escalate is None when gate_status == "queued".

        On parse failure at any step: dict with parse_error=True, failed_step,
        raw_response, error.
    """
    if client is None:
        client = Anthropic()

    # Step A: Extract features
    features = _call_extract(alert, client)
    if features.get("parse_error"):
        return features

    # Step B: Classify (severity + root_cause + confidence)
    classification = _call_classify(alert, features, client)
    if classification.get("parse_error"):
        return classification

    # Gate: deterministic confidence check
    passed, min_conf, gate_reason = _apply_gate(classification, gate_threshold)

    # Common fields present regardless of gate outcome
    result: dict[str, Any] = {
        "severity": classification["severity"],
        "root_cause_bucket": classification["root_cause_bucket"],
        "reasoning": classification["reasoning"],
        "confidence_severity": classification["confidence_severity"],
        "confidence_root_cause": classification["confidence_root_cause"],
        "min_confidence": min_conf,
        "gate_reason": gate_reason,
        "features": features,
        "classification_raw": classification,
    }

    if not passed:
        # Queued: no route call, escalate deliberately None
        result["should_escalate"] = None
        result["gate_status"] = "queued"
        result["matched_policy"] = None
        result["rationale"] = gate_reason
        result["routing_raw"] = None
        return result

    # Step C: Route (only runs on gate pass)
    routing = _call_route(alert, features, classification, client)
    if routing.get("parse_error"):
        return routing

    result["should_escalate"] = routing["should_escalate"]
    result["gate_status"] = "auto_decided"
    result["matched_policy"] = routing["matched_policy"]
    result["rationale"] = routing["rationale"]
    result["routing_raw"] = routing
    return result


if __name__ == "__main__":
    # Smoke test: run one alert end-to-end and print the full result dict.
    # Uses alert-0012 shape (cert expiry, customer-facing, 4h imminence) -- the
    # exact case v1 mislabeled root_cause=network. v2 should hit auth via the
    # extract keyword rule + classify hard override, then Route Policy 5
    # (imminence < 8h) should escalate=true.
    sample_alert = {
        "raw_text": "TLS cert expires in 4 hours on api-public.foo.com",
        "context": {
            "host": "api-public.foo.com",
            "environment": "production",
            "service": "public-api",
            "cert_expiry_hours": 4,
            "auto_renew": "enabled",
            "last_renewal_attempt": "failed 2h ago (DNS)",
        },
    }
    result = classify_alert(sample_alert)
    print(json.dumps(result, indent=2))
