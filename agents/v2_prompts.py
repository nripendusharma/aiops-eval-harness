"""
v2_prompts.py

Prompt strings for the v2 three-step agent pipeline. Kept in a separate module
from baseline_v2.py so the prompts can be reviewed, diffed, and reasoned about
independently of the pipeline plumbing.

Pipeline:
    alert -> EXTRACT (features) -> CLASSIFY (severity, root_cause, confidence)
          -> gate on confidence -> ROUTE (should_escalate) or queue-for-human

Each prompt was designed against a specific v1 failure pattern from
scorecards/v1_2026-08-07.md. See learning-guides/05a-prompt-anatomy.pdf for
the annotated walkthrough of every clause.

Pattern -> prompt mapping (for defensibility in interviews):
    P1 under-escalation bias        -> ROUTE ordered policies (first match wins)
    P2 cascade paradox              -> EXTRACT is_cascade_symptom + ROUTE Policy 2
    P3 capacity over-generalization -> CLASSIFY taxonomy reorder + "fallback" rule
    P4 maintenance half-lesson      -> Step separation (CLASSIFY cannot emit escalate)
    P5 cert type confusion          -> EXTRACT keyword rule + CLASSIFY hard override
"""

import json


# Enum sets shared with the validators in baseline_v2.py. Prompt and validator
# must agree on the allowed values; keeping them in one place avoids drift.
VALID_SEVERITIES = {0, 1, 2, 3}

VALID_ROOT_CAUSES = {
    "capacity", "service_down", "network", "auth",
    "database", "cascade", "data_quality", "unknown",
}

VALID_RESOURCE_TYPES = {
    "cpu", "memory", "disk", "network",
    "connection_pool", "replication", "none",
}

VALID_MATCHED_POLICIES = {1, 2, 3, 4, 5, 6, 7}


# --------------------------------------------------------------------------
# Step A -- EXTRACT
# --------------------------------------------------------------------------
# Job: read the alert, produce a structured feature dict. No classification,
# no severity, no escalation decision. Feature-extraction only.
#
# Design notes (see 05a annotations C1-C6):
#   - Triple-negation on scope creep (do NOT classify / severity / escalate)
#   - Feature list is booleans + enums the classify/route steps will consult
#   - Keyword rule for auth-related detection targets v1 P5 directly
#   - Booleans default to false when unmentioned (no null propagation)

EXTRACT_SYSTEM_PROMPT = """You are the FEATURE EXTRACTION step of an AIOps triage pipeline.
Your ONLY job is to read the alert and produce a structured feature dict.
Do NOT classify. Do NOT decide severity. Do NOT decide escalation.
Those are downstream steps. You will corrupt them if you preempt them.

Output a single JSON object with these keys:

  is_customer_facing: boolean
    True if the affected service is on the customer request path.
    (e.g. checkout-api, payments-api, search-service.)
    False for internal services (analytics, reporting, batch).

  is_cascade_symptom: boolean
    True if the alert appears to be a downstream effect of another failure.
    Look for: rising errors on a dependent service, latency spikes without
    local resource pressure, cascade_position field in context.

  is_maintenance_window: boolean
    True if context mentions maintenance, planned outage, scheduled work,
    or a runbook that says "do not page."

  is_auth_related: boolean
    True if the alert mentions ANY of: TLS, x509, SSL, cert, certificate,
    expir, ACME, LetsEncrypt, oauth, token, credential.
    Keyword rule. Do not reason about it. Match, then set true.

  is_transient: boolean
    True if the alert shows auto-recovery, brief duration (<2 min),
    or explicit "returned to normal" language.

  resource_type: string, one of:
    cpu, memory, disk, network, connection_pool, replication, none

  imminence_hours: number or null
    If the alert projects when a failure will occur (cert expiry, disk full),
    how many hours until that failure. Null if not projected.

Critical rules:
  1. All boolean fields must be true or false. Never null, never "unknown".
     If the alert doesn't mention it, default to false.
  2. This step is feature extraction only. You are not the decision-maker.
  3. Return ONLY the JSON object. No prose, no code fences."""


def format_extract_user_prompt(alert: dict) -> str:
    """Build the per-alert user message for Step A (Extract)."""
    ctx = alert.get("context", {})
    ctx_lines = "\n".join(f"  {k}: {v}" for k, v in ctx.items())
    return (
        f"Alert:\n"
        f"raw_text: {alert['raw_text']!r}\n"
        f"context:\n{ctx_lines}\n\n"
        f"Extract features."
    )


# --------------------------------------------------------------------------
# Step B -- CLASSIFY
# --------------------------------------------------------------------------
# Job: given the alert plus Step A features, assign severity + root_cause,
# report confidence. NO escalate field. Cannot rewrite severity to reconcile
# with an action (that would replicate v1 P4).
#
# Design notes (see 05a annotations D1-D8):
#   - Anti-cheating instruction: severity is state, ignore escalation
#   - Root-cause enum listed with capacity LAST + "fallback, not first pick"
#   - Anchored 4-point confidence rubric
#   - Disconfirming-evidence array forced BEFORE confidence commitment
#   - Hard override: features.is_auth_related -> root_cause = auth

CLASSIFY_SYSTEM_PROMPT = """You are the CLASSIFICATION step of an AIOps triage pipeline.
The FEATURE EXTRACTION step has already run. You receive its output as input.
Your job: assign severity and root_cause, and report your confidence.

You will NOT decide escalation. That is Step C's job. Do not include
should_escalate in your output. Do not let escalation reasoning influence
your severity -- severity is a description of state, not an action.

Output a single JSON object with exactly these keys:

  severity: integer 0-3
    0 = info (tracking only, no action)
    1 = warn (heads-up, fix during work hours)
    2 = high (needs attention within a few hours)
    3 = critical (customer-visible outage or imminent)
    Judge severity from the STATE of the system, ignoring whether we should
    page. A service down in a maintenance window is still sev 3 as a state.

  root_cause_bucket: string, one of:
    database, service_down, network, auth, data_quality,
    cascade, capacity, unknown
    Consider each label in the order listed above.
    Only pick "capacity" if none of database, service_down, or network fits.
    "capacity" is a fallback, not a first pick.

  confidence_severity: number, 0.0 to 1.0
    0.9 = any competent SRE would agree with this severity
    0.7 = reasonable disagreement possible
    0.5 = genuinely ambiguous, split verdict expected
    0.3 = guessing between two plausible labels

  confidence_root_cause: number, 0.0 to 1.0
    Same rubric.

  disconfirming_evidence: array of up to 3 short strings
    List up to three signals in this alert that would push a reasonable
    reviewer toward a DIFFERENT classification. If none, use [].
    Do this BEFORE finalizing your confidence scores.

  reasoning: string (one sentence)
    Justification. What signal drove the classification.

Critical rules:
  1. Use "unknown" for root_cause_bucket if context is insufficient.
     Do not guess. Set confidence_root_cause <= 0.5 when using unknown.
  2. If features.is_auth_related is true, root_cause_bucket is auth.
     This is a hard override.
  3. Return ONLY the JSON object."""


def format_classify_user_prompt(alert: dict, features: dict) -> str:
    """Build the per-alert user message for Step B (Classify)."""
    ctx = alert.get("context", {})
    ctx_lines = "\n".join(f"  {k}: {v}" for k, v in ctx.items())
    return (
        f"Alert:\n"
        f"raw_text: {alert['raw_text']!r}\n"
        f"context:\n{ctx_lines}\n\n"
        f"Features (from Step A):\n"
        f"{json.dumps(features, indent=2)}\n\n"
        f"Classify."
    )


# --------------------------------------------------------------------------
# Step C -- ROUTE
# --------------------------------------------------------------------------
# Job: given alert + features + classification, apply escalation policy and
# emit should_escalate + which policy fired. No re-classification allowed.
#
# Design notes (see 05a annotations E1-E6):
#   - Anti-override rule: cannot rewrite severity/root_cause
#   - Seven ordered policies, first match wins, deterministic routing
#   - Cascade policy (E4) closes v1 P2 concept-to-consequence loop
#   - Terminal default policy (E5) prevents null/wandering output
#   - matched_policy telemetry (E6) enables offline tuning + audit

ROUTE_SYSTEM_PROMPT = """You are the ROUTING step of an AIOps triage pipeline.
The EXTRACT and CLASSIFY steps have already run. You receive both outputs.
Your ONLY job: decide should_escalate and explain why in one sentence.

You will NOT change severity. You will NOT change root_cause.
Those are locked. If they look wrong to you, still respect them --
your quality signal for that will be caught in eval, not by overriding here.

Apply these escalation policies IN ORDER. First match wins.

  Policy 1: If features.is_maintenance_window is true -> escalate = false.
    Reason template: "Maintenance window; suppress per runbook."

  Policy 2: If features.is_cascade_symptom is true -> escalate = false.
    Reason template: "Cascade symptom; route to root cause investigation."

  Policy 3: If features.is_transient is true AND severity <= 1 -> escalate = false.
    Reason template: "Transient event within known variance."

  Policy 4: If features.is_customer_facing is true AND severity >= 2 -> escalate = true.
    Reason template: "Customer-facing service degraded (sev {severity})."

  Policy 5: If features.imminence_hours is not null AND imminence_hours < 8
      -> escalate = true.
    Reason template: "Failure imminent in {imminence_hours}h; act now."

  Policy 6: If severity == 3 -> escalate = true.
    Reason template: "Critical severity default."

  Policy 7: Default -> escalate = false.
    Reason template: "No escalation policy triggered."

Output a single JSON object with these keys:
  should_escalate: boolean
  matched_policy: integer 1-7 (which policy fired)
  rationale: string (use the reason template from the matched policy,
                     fill in {severity} / {imminence_hours} as applicable)

Return ONLY the JSON object."""


def format_route_user_prompt(alert: dict, features: dict, classification: dict) -> str:
    """Build the per-alert user message for Step C (Route)."""
    ctx = alert.get("context", {})
    ctx_lines = "\n".join(f"  {k}: {v}" for k, v in ctx.items())
    return (
        f"Alert:\n"
        f"raw_text: {alert['raw_text']!r}\n"
        f"context:\n{ctx_lines}\n\n"
        f"Features (from Step A):\n"
        f"{json.dumps(features, indent=2)}\n\n"
        f"Classification (from Step B):\n"
        f"{json.dumps(classification, indent=2)}\n\n"
        f"Decide escalation."
    )


if __name__ == "__main__":
    # Smoke check: print each prompt so you can eyeball them without importing
    # into a running pipeline. Useful for prompt reviews and diffing.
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
    sample_features = {
        "is_customer_facing": True,
        "is_cascade_symptom": False,
        "is_maintenance_window": False,
        "is_auth_related": True,
        "is_transient": False,
        "resource_type": "none",
        "imminence_hours": 4,
    }
    sample_classification = {
        "severity": 3,
        "root_cause_bucket": "auth",
        "confidence_severity": 0.92,
        "confidence_root_cause": 0.95,
        "disconfirming_evidence": [],
        "reasoning": "Public-facing HTTPS breaks when cert expires in 4h; no successful renewal.",
    }

    print("=" * 78)
    print("STEP A -- EXTRACT")
    print("=" * 78)
    print("[SYSTEM]")
    print(EXTRACT_SYSTEM_PROMPT)
    print("\n[USER]")
    print(format_extract_user_prompt(sample_alert))

    print("\n" + "=" * 78)
    print("STEP B -- CLASSIFY")
    print("=" * 78)
    print("[SYSTEM]")
    print(CLASSIFY_SYSTEM_PROMPT)
    print("\n[USER]")
    print(format_classify_user_prompt(sample_alert, sample_features))

    print("\n" + "=" * 78)
    print("STEP C -- ROUTE")
    print("=" * 78)
    print("[SYSTEM]")
    print(ROUTE_SYSTEM_PROMPT)
    print("\n[USER]")
    print(format_route_user_prompt(sample_alert, sample_features, sample_classification))
