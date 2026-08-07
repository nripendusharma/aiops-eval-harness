"""
run.py

CLI entry point for the eval harness. Loads the golden dataset, runs an agent
on every alert, computes metrics, writes a dated scorecard (markdown + JSON).

Usage:
    python -m evals.run --agent v1
    python -m evals.run --agent v2
    python -m evals.run --agent v2 --dataset data/golden.jsonl

Scorecard is written to scorecards/{agent}_{date}.md with a JSON companion
{agent}_{date}.json (used by later runs to emit v1-vs-v2 comparison tables).

v2 mode is detected from the prediction dicts (presence of `gate_status`),
not from --agent. Any future gate-aware agent inherits the v2 scorecard layout
for free.
"""

import argparse
import datetime as dt
import json
from pathlib import Path

from anthropic import Anthropic

from agents.baseline_v1 import classify_alert as classify_v1
from agents.baseline_v2 import classify_alert as classify_v2
from evals.metrics import (
    accuracy,
    binary_confusion,
    calibration_buckets,
    escalate_metrics_gate_aware,
    macro_f1,
    multiclass_confusion,
    precision_recall_f1,
    wilson_ci,
)

AGENTS = {"v1": classify_v1, "v2": classify_v2}

SEVERITIES = [0, 1, 2, 3]
ROOT_CAUSES = [
    "capacity", "service_down", "network", "auth",
    "database", "cascade", "data_quality", "unknown",
]

# Human-readable labels for the 7 route policies in v2 (see agents/v2_prompts.py
# ROUTE_SYSTEM_PROMPT). Order matches "first match wins."
POLICY_LABELS = {
    1: "maintenance window suppression",
    2: "cascade symptom deferral",
    3: "transient event within variance",
    4: "customer-facing sev >= 2",
    5: "imminence < 8h",
    6: "critical severity default",
    7: "default (no policy triggered)",
}


# --------------------------------------------------------------------------
# Dataset + agent execution
# --------------------------------------------------------------------------

def load_dataset(path: str) -> list[dict]:
    """Load JSONL file into a list of alert dicts."""
    alerts = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                alerts.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"  WARN: skipped line {i}: {e}")
    return alerts


def run_agent(agent_fn, alerts: list[dict]) -> list[dict]:
    """Run the agent on every alert. Reuses one client for prompt caching."""
    client = Anthropic()
    results = []
    for i, alert in enumerate(alerts, 1):
        preview = alert["raw_text"][:65]
        print(f"  [{i:2d}/{len(alerts)}] {alert['id']}: {preview}...", flush=True)
        try:
            pred = agent_fn(alert, client=client)
        except Exception as e:  # noqa: BLE001 - network/API errors captured for post-mortem
            pred = {"parse_error": True, "raw_response": None, "error": f"API error: {e}"}
        results.append({"alert": alert, "prediction": pred})
    return results


# --------------------------------------------------------------------------
# Mode detection
# --------------------------------------------------------------------------

def is_gate_aware(results: list[dict]) -> bool:
    """True if any successful prediction has a `gate_status` field.

    Used to switch the scorecard between v1 mode (simple 3-field grading) and
    v2 mode (gate-aware escalate + calibration + policy distribution). Not
    hardcoded to agent name so future v3/v4 gate-aware agents inherit for free.
    """
    for r in results:
        pred = r["prediction"]
        if not pred.get("parse_error") and "gate_status" in pred:
            return True
    return False


# --------------------------------------------------------------------------
# Metrics computation
# --------------------------------------------------------------------------

def compute_all_metrics(results: list[dict]) -> dict:
    """Compute the full metrics bundle across the run.

    Common to v1 and v2:
      - Severity / root_cause metrics computed across ALL successful classifications
        (Step B runs on every alert in v2, so classification quality is comparable
        whether or not the gate later routed to human).

    v2-only additions (present iff is_gate_aware(results)):
      - escalate.gate: gate_rate, n_auto, n_queued, precision/recall on auto subset
      - calibration.severity + calibration.root_cause: bucketed accuracy tables
      - policy_distribution: how often each of the 7 route policies fired
      - overall_auto: 3-field-match accuracy on the auto-decided subset only
    """
    successful = [r for r in results if not r["prediction"].get("parse_error")]
    parse_errors = [r for r in results if r["prediction"].get("parse_error")]
    gate_aware = is_gate_aware(results)

    # Severity + root_cause metrics run over ALL successful (gated or not).
    gt_sev = [r["alert"]["labels"]["severity"] for r in successful]
    pred_sev = [r["prediction"]["severity"] for r in successful]
    sev_cm = multiclass_confusion(gt_sev, pred_sev, SEVERITIES)
    sev_correct = sum(1 for g, p in zip(gt_sev, pred_sev) if g == p)

    gt_rc = [r["alert"]["labels"]["root_cause_bucket"] for r in successful]
    pred_rc = [r["prediction"]["root_cause_bucket"] for r in successful]
    rc_cm = multiclass_confusion(gt_rc, pred_rc, ROOT_CAUSES)
    rc_correct = sum(1 for g, p in zip(gt_rc, pred_rc) if g == p)

    # Escalate: v1 uses simple confusion; v2 uses gate-aware split.
    gt_esc = [r["alert"]["labels"]["should_escalate"] for r in successful]
    pred_esc = [r["prediction"]["should_escalate"] for r in successful]

    if gate_aware:
        escalate_bundle = escalate_metrics_gate_aware(gt_esc, pred_esc)
        # For legacy v1-shape fields, also compute simple confusion on the auto subset
        # (pred_esc will contain None entries; filter them out for legacy view).
        auto_pairs = [(g, p) for g, p in zip(gt_esc, pred_esc) if p is not None]
        gt_esc_auto = [g for g, _ in auto_pairs]
        pred_esc_auto = [p for _, p in auto_pairs]
        legacy_esc_cm = binary_confusion(gt_esc_auto, pred_esc_auto)
        legacy_esc_correct = sum(1 for g, p in zip(gt_esc_auto, pred_esc_auto) if g == p)
        legacy_esc_n = len(gt_esc_auto)
    else:
        escalate_bundle = None
        legacy_esc_cm = binary_confusion(gt_esc, pred_esc)
        legacy_esc_correct = sum(1 for g, p in zip(gt_esc, pred_esc) if g == p)
        legacy_esc_n = len(gt_esc)

    escalate_section = {
        "cm": legacy_esc_cm,
        "metrics": precision_recall_f1(legacy_esc_cm),
        "accuracy": (legacy_esc_correct / legacy_esc_n) if legacy_esc_n else 0.0,
        "ci_accuracy": wilson_ci(legacy_esc_correct, legacy_esc_n),
    }
    if escalate_bundle:
        escalate_section["gate"] = escalate_bundle

    # Overall (all 3 fields must match) -- v1 counts everyone, v2 counts auto-decided only.
    def _all_fields_match(r):
        pred, gt = r["prediction"], r["alert"]["labels"]
        return (
            pred["severity"] == gt["severity"]
            and pred["root_cause_bucket"] == gt["root_cause_bucket"]
            and pred["should_escalate"] == gt["should_escalate"]
        )

    if gate_aware:
        auto_successful = [r for r in successful
                           if r["prediction"].get("gate_status") == "auto_decided"]
        overall_correct = sum(1 for r in auto_successful if _all_fields_match(r))
        overall_n = len(auto_successful)
    else:
        overall_correct = sum(1 for r in successful if _all_fields_match(r))
        overall_n = len(successful)

    result = {
        "n_total": len(results),
        "n_successful": len(successful),
        "n_parse_errors": len(parse_errors),
        "gate_aware": gate_aware,
        "escalate": escalate_section,
        "severity": {
            "cm": sev_cm,
            "macro": macro_f1(sev_cm),
            "accuracy": accuracy(gt_sev, pred_sev),
            "ci_accuracy": wilson_ci(sev_correct, len(successful)),
        },
        "root_cause": {
            "cm": rc_cm,
            "macro": macro_f1(rc_cm),
            "accuracy": accuracy(gt_rc, pred_rc),
            "ci_accuracy": wilson_ci(rc_correct, len(successful)),
        },
        "overall": {
            "correct_all_fields": overall_correct,
            "n_scored": overall_n,
            "accuracy": overall_correct / overall_n if overall_n else 0.0,
            "ci": wilson_ci(overall_correct, overall_n),
            "scope": "auto-decided only" if gate_aware else "all successful",
        },
        "parse_errors": parse_errors,
    }

    if gate_aware:
        # Calibration: pair each confidence with whether that field matched ground truth.
        sev_pairs = [
            (r["prediction"]["confidence_severity"],
             r["prediction"]["severity"] == r["alert"]["labels"]["severity"])
            for r in successful
        ]
        rc_pairs = [
            (r["prediction"]["confidence_root_cause"],
             r["prediction"]["root_cause_bucket"] == r["alert"]["labels"]["root_cause_bucket"])
            for r in successful
        ]
        result["calibration"] = {
            "severity": calibration_buckets(sev_pairs),
            "root_cause": calibration_buckets(rc_pairs),
        }

        # Policy distribution: count matched_policy across auto-decided predictions.
        policy_counts = {p: 0 for p in POLICY_LABELS}
        for r in successful:
            mp = r["prediction"].get("matched_policy")
            if mp is not None:
                policy_counts[mp] = policy_counts.get(mp, 0) + 1
        result["policy_distribution"] = policy_counts

    return result


def find_misses(results: list[dict]) -> list[dict]:
    """Return alerts where the agent got at least one gradeable field wrong.

    For v2 queued alerts, escalate is deliberately None and not counted as a miss.
    Only severity + root_cause are compared. The `is_queued` flag on each miss
    tells the scorecard renderer to add a "(queued)" tag.
    """
    misses = []
    for r in results:
        pred = r["prediction"]
        if pred.get("parse_error"):
            continue
        gt = r["alert"]["labels"]
        is_queued = pred.get("gate_status") == "queued"
        mismatches = []
        if pred["severity"] != gt["severity"]:
            mismatches.append(
                f"severity: gt={gt['severity']} → pred={pred['severity']}")
        if pred["root_cause_bucket"] != gt["root_cause_bucket"]:
            mismatches.append(
                f"root_cause: gt={gt['root_cause_bucket']} → pred={pred['root_cause_bucket']}")
        if not is_queued and pred["should_escalate"] != gt["should_escalate"]:
            mismatches.append(
                f"escalate: gt={gt['should_escalate']} → pred={pred['should_escalate']}")
        if mismatches:
            misses.append({
                "alert": r["alert"],
                "prediction": pred,
                "mismatches": mismatches,
                "is_queued": is_queued,
            })
    return misses


# --------------------------------------------------------------------------
# v1-vs-v2 comparison (optional, loads from disk)
# --------------------------------------------------------------------------

def find_latest_v1_metrics(scorecards_dir: Path) -> dict | None:
    """Return the most recent v1 metrics JSON on disk, or None if none exist.

    Enables the v2 scorecard to emit a comparison table. Skipped silently if
    no v1 JSON exists yet -- user can re-run `python -m evals.run --agent v1`
    to generate one.
    """
    candidates = sorted(scorecards_dir.glob("v1_*.json"))
    if not candidates:
        return None
    try:
        return json.loads(candidates[-1].read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _v1_v2_comparison_rows(v1_metrics: dict, v2_metrics: dict) -> list[list[str]]:
    """Build [metric, v1, v2, delta] rows for the comparison table."""

    def pct(x: float) -> str:
        return f"{x*100:.1f}%"

    def delta(v2: float, v1: float) -> str:
        d = (v2 - v1) * 100
        sign = "+" if d >= 0 else ""
        return f"{sign}{d:.1f}pp"

    v1_esc = v1_metrics["escalate"]
    v2_esc = v2_metrics["escalate"]
    # v2 escalate.metrics is on the auto subset (see compute_all_metrics).
    v2_esc_auto = v2_esc["gate"]["auto"] if "gate" in v2_esc else v2_esc["metrics"]

    rows = [
        ["Overall (3-field match)",
         pct(v1_metrics["overall"]["accuracy"]),
         pct(v2_metrics["overall"]["accuracy"]) + " (auto-only)",
         delta(v2_metrics["overall"]["accuracy"], v1_metrics["overall"]["accuracy"])],
        ["Escalate F1",
         pct(v1_esc["metrics"]["f1"]),
         pct(v2_esc_auto["f1"]) + " (auto-only)",
         delta(v2_esc_auto["f1"], v1_esc["metrics"]["f1"])],
        ["Severity macro-F1",
         pct(v1_metrics["severity"]["macro"]["macro_f1"]),
         pct(v2_metrics["severity"]["macro"]["macro_f1"]),
         delta(v2_metrics["severity"]["macro"]["macro_f1"],
               v1_metrics["severity"]["macro"]["macro_f1"])],
        ["Root-cause macro-F1",
         pct(v1_metrics["root_cause"]["macro"]["macro_f1"]),
         pct(v2_metrics["root_cause"]["macro"]["macro_f1"]),
         delta(v2_metrics["root_cause"]["macro"]["macro_f1"],
               v1_metrics["root_cause"]["macro"]["macro_f1"])],
    ]
    return rows


# --------------------------------------------------------------------------
# Scorecard writing
# --------------------------------------------------------------------------

def _sanitize_for_json(obj):
    """Recursively convert tuples to lists so json.dumps handles Wilson CI etc."""
    if isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_for_json(v) for v in obj]
    if isinstance(obj, tuple):
        return [_sanitize_for_json(v) for v in obj]
    return obj


def write_metrics_json(metrics: dict, output_path: Path) -> None:
    """Write compact JSON companion for the scorecard. Consumed by future comparison runs."""
    stripped = {k: v for k, v in metrics.items() if k != "parse_errors"}
    output_path.write_text(json.dumps(_sanitize_for_json(stripped), indent=2),
                           encoding="utf-8")


def write_scorecard(results: list[dict], metrics: dict, agent_name: str,
                    output_path: Path, v1_baseline: dict | None = None) -> None:
    """Write the markdown scorecard to disk. Emits v2-specific sections if gate_aware."""
    misses = find_misses(results)
    gate_aware = metrics["gate_aware"]
    L = []
    L.append(f"# Scorecard: agent {agent_name} — {dt.date.today().isoformat()}")
    L.append("")
    L.append(f"- **Dataset:** {metrics['n_total']} alerts")
    L.append(f"- **Successful classifications:** {metrics['n_successful']}")
    L.append(f"- **Parse errors:** {metrics['n_parse_errors']}")

    if gate_aware:
        gate = metrics["escalate"]["gate"]
        L.append(f"- **Auto-decided:** {gate['n_auto']}")
        L.append(f"- **Queued for human:** {gate['n_queued']}")
        L.append(f"- **Gate rate:** {gate['gate_rate']*100:.1f}%")
    L.append("")

    # v1-vs-v2 comparison (v2 only, iff we have baseline data)
    if gate_aware and v1_baseline:
        L.append("## v1 vs v2")
        L.append("")
        L.append("| Metric | v1 | v2 | Δ |")
        L.append("|---|---|---|---|")
        for row in _v1_v2_comparison_rows(v1_baseline, metrics):
            L.append("| " + " | ".join(row) + " |")
        L.append("")
        L.append("*Escalate + overall are on v2's auto-decided subset (queued alerts "
                 "excluded). Severity + root-cause are on all successful classifications.*")
        L.append("")
    elif gate_aware:
        L.append("> *v1 comparison skipped: no `v1_*.json` in scorecards/. "
                 "Re-run `python -m evals.run --agent v1` to enable comparison next run.*")
        L.append("")

    # Overall
    ov = metrics["overall"]
    L.append(f"## Overall (all 3 fields must match, {ov['scope']})")
    L.append("")
    L.append(f"**{ov['correct_all_fields']}/{ov['n_scored']} alerts perfect** "
             f"({ov['accuracy']*100:.1f}%; 95% CI {ov['ci'][0]*100:.1f}–{ov['ci'][1]*100:.1f}%)")
    L.append("")

    # Escalate
    esc = metrics["escalate"]
    scope_note = " (auto-decided only)" if gate_aware else ""
    L.append(f"## Escalate (binary){scope_note}")
    L.append("")
    L.append("| Metric | Value |")
    L.append("|---|---|")
    L.append(f"| Accuracy | {esc['accuracy']*100:.1f}% (95% CI "
             f"{esc['ci_accuracy'][0]*100:.1f}–{esc['ci_accuracy'][1]*100:.1f}%) |")
    L.append(f"| Precision | {esc['metrics']['precision']*100:.1f}% |")
    L.append(f"| Recall | {esc['metrics']['recall']*100:.1f}% |")
    L.append(f"| F1 | {esc['metrics']['f1']*100:.1f}% |")
    L.append(f"| Confusion | TP={esc['cm']['tp']} · FP={esc['cm']['fp']} · "
             f"FN={esc['cm']['fn']} · TN={esc['cm']['tn']} |")
    L.append("")

    # Severity
    sev = metrics["severity"]
    L.append("## Severity (0-3)")
    L.append("")
    L.append(f"- Accuracy: **{sev['accuracy']*100:.1f}%** (95% CI "
             f"{sev['ci_accuracy'][0]*100:.1f}–{sev['ci_accuracy'][1]*100:.1f}%)")
    L.append(f"- Macro-F1: **{sev['macro']['macro_f1']*100:.1f}%**")
    L.append("")
    L.append("| Sev | Precision | Recall | F1 | TP | FP | FN |")
    L.append("|---|---|---|---|---|---|---|")
    for cls in SEVERITIES:
        pc = sev["macro"]["per_class"][cls]
        cm = sev["cm"][cls]
        L.append(f"| {cls} | {pc['precision']*100:.0f}% | {pc['recall']*100:.0f}% | "
                 f"{pc['f1']*100:.0f}% | {cm['tp']} | {cm['fp']} | {cm['fn']} |")
    L.append("")

    # Root cause
    rc = metrics["root_cause"]
    L.append("## Root cause (8 buckets)")
    L.append("")
    L.append(f"- Accuracy: **{rc['accuracy']*100:.1f}%** (95% CI "
             f"{rc['ci_accuracy'][0]*100:.1f}–{rc['ci_accuracy'][1]*100:.1f}%)")
    L.append(f"- Macro-F1: **{rc['macro']['macro_f1']*100:.1f}%**")
    L.append("")
    L.append("Only showing classes that appeared in ground truth or predictions.")
    L.append("")
    L.append("| Class | Precision | Recall | F1 | TP | FP | FN |")
    L.append("|---|---|---|---|---|---|---|")
    for cls in ROOT_CAUSES:
        cm = rc["cm"][cls]
        if cm["tp"] + cm["fp"] + cm["fn"] == 0:
            continue
        pc = rc["macro"]["per_class"][cls]
        L.append(f"| {cls} | {pc['precision']*100:.0f}% | {pc['recall']*100:.0f}% | "
                 f"{pc['f1']*100:.0f}% | {cm['tp']} | {cm['fp']} | {cm['fn']} |")
    L.append("")

    # v2-only sections
    if gate_aware:
        calib = metrics["calibration"]

        L.append("## Confidence calibration — severity")
        L.append("")
        L.append("A calibrated model shows accuracy rising with confidence. "
                 "Flat accuracy = broken thermometer, HITL gate is meaningless.")
        L.append("")
        L.append("| Confidence bucket | n | correct | accuracy | 95% CI |")
        L.append("|---|---|---|---|---|")
        for b in calib["severity"]:
            L.append(f"| {b['range']} | {b['n']} | {b['correct']} | "
                     f"{b['accuracy']*100:.0f}% | "
                     f"[{b['ci_lo']*100:.0f}%, {b['ci_hi']*100:.0f}%] |")
        L.append("")

        L.append("## Confidence calibration — root cause")
        L.append("")
        L.append("| Confidence bucket | n | correct | accuracy | 95% CI |")
        L.append("|---|---|---|---|---|")
        for b in calib["root_cause"]:
            L.append(f"| {b['range']} | {b['n']} | {b['correct']} | "
                     f"{b['accuracy']*100:.0f}% | "
                     f"[{b['ci_lo']*100:.0f}%, {b['ci_hi']*100:.0f}%] |")
        L.append("")

        L.append("## Route policy distribution (auto-decided only)")
        L.append("")
        L.append("Which of the 7 escalation policies fired. High counts on Policy 7 "
                 "(default) suggest the earlier policies are too narrow.")
        L.append("")
        L.append("| Policy | Description | Count |")
        L.append("|---|---|---|")
        for pnum, label in POLICY_LABELS.items():
            count = metrics["policy_distribution"].get(pnum, 0)
            L.append(f"| {pnum} | {label} | {count} |")
        L.append("")

    # Misses
    L.append(f"## Misses ({len(misses)} / {metrics['n_successful']})")
    L.append("")
    L.append("Each entry shows the mismatch, the agent's own reasoning, and the human "
             "ground-truth reasoning. Alerts tagged (queued) are v2 low-confidence "
             "routes to human review; escalate is not scored for them.")
    L.append("")
    for i, m in enumerate(misses, 1):
        alert = m["alert"]
        pred = m["prediction"]
        gt = alert["labels"]
        meta = alert["metadata"]
        queued_tag = " (queued)" if m["is_queued"] else ""
        L.append(f"### Miss {i} — {alert['id']} ({meta['bucket_source']}, "
                 f"difficulty: {meta['difficulty']}){queued_tag}")
        L.append("")
        L.append(f"**Alert:** `{alert['raw_text']}`")
        L.append("")
        L.append("**Mismatches:**")
        for mm in m["mismatches"]:
            L.append(f"- {mm}")
        L.append("")
        if gate_aware:
            L.append(f"**Confidence:** severity={pred.get('confidence_severity', 0):.2f}, "
                     f"root_cause={pred.get('confidence_root_cause', 0):.2f}")
            L.append("")
        L.append(f"**Agent reasoning:** {pred.get('reasoning', '(none)')}")
        L.append("")
        gt_reason = gt.get("severity_reason") or gt.get("notes") or "(none)"
        L.append(f"**Ground truth reasoning:** {gt_reason}")
        L.append("")

    # Queued alerts (v2 only, informational — not misses)
    if gate_aware:
        queued = [r for r in results
                  if not r["prediction"].get("parse_error")
                  and r["prediction"].get("gate_status") == "queued"]
        L.append(f"## Queued for human review ({len(queued)})")
        L.append("")
        L.append("These alerts hit the confidence gate and were not auto-decided. "
                 "They are not counted for/against escalate metrics.")
        L.append("")
        for r in queued:
            alert = r["alert"]
            pred = r["prediction"]
            L.append(f"- **{alert['id']}** `{alert['raw_text']}` — "
                     f"min_conf={pred['min_confidence']:.2f}, "
                     f"pred severity={pred['severity']}, "
                     f"root_cause={pred['root_cause_bucket']}")
        L.append("")

    # Parse errors
    if metrics["parse_errors"]:
        L.append(f"## Parse errors ({len(metrics['parse_errors'])})")
        L.append("")
        for pe in metrics["parse_errors"]:
            failed_step = pe["prediction"].get("failed_step", "unknown")
            L.append(f"- **{pe['alert']['id']}** (failed at step: {failed_step}): "
                     f"{pe['prediction'].get('error', 'unknown')}")

    output_path.write_text("\n".join(L), encoding="utf-8")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", default="v1", choices=list(AGENTS.keys()))
    parser.add_argument("--dataset", default="data/golden.jsonl")
    parser.add_argument("--output-dir", default="scorecards")
    args = parser.parse_args()

    print(f"Loading dataset from {args.dataset}...")
    alerts = load_dataset(args.dataset)
    print(f"Loaded {len(alerts)} alerts.\n")

    print(f"Running agent {args.agent} on {len(alerts)} alerts...")
    results = run_agent(AGENTS[args.agent], alerts)

    print("\nComputing metrics...")
    metrics = compute_all_metrics(results)

    scorecards_dir = Path(args.output_dir)
    scorecards_dir.mkdir(parents=True, exist_ok=True)

    v1_baseline = None
    if metrics["gate_aware"]:
        v1_baseline = find_latest_v1_metrics(scorecards_dir)
        if v1_baseline:
            print("  Loaded v1 baseline for comparison table.")
        else:
            print("  No v1 baseline JSON found; skipping v1-vs-v2 comparison "
                  "(re-run --agent v1 to enable).")

    date_str = dt.date.today().isoformat()
    md_path = scorecards_dir / f"{args.agent}_{date_str}.md"
    json_path = scorecards_dir / f"{args.agent}_{date_str}.json"
    write_scorecard(results, metrics, args.agent, md_path, v1_baseline=v1_baseline)
    write_metrics_json(metrics, json_path)

    # Summary printout
    ov = metrics["overall"]
    print(f"\n{'='*66}")
    print(f"  SUMMARY  agent={args.agent}  n={metrics['n_successful']}/{metrics['n_total']}")
    print(f"{'='*66}")
    print(f"  Overall (all fields match, {ov['scope']}):  "
          f"{ov['correct_all_fields']:2d}/{ov['n_scored']}  ({ov['accuracy']*100:.1f}%)")
    if metrics["gate_aware"]:
        gate = metrics["escalate"]["gate"]
        print(f"  Gate rate:                   {gate['gate_rate']*100:.1f}% "
              f"({gate['n_queued']}/{gate['n_total']} queued)")
        print(f"  Escalate F1 (auto-only):     {gate['auto']['f1']*100:.1f}%")
    else:
        print(f"  Escalate F1:                 "
              f"{metrics['escalate']['metrics']['f1']*100:.1f}%")
    print(f"  Severity macro-F1:           "
          f"{metrics['severity']['macro']['macro_f1']*100:.1f}%")
    print(f"  Root-cause macro-F1:         "
          f"{metrics['root_cause']['macro']['macro_f1']*100:.1f}%")
    print(f"  Parse errors:                {metrics['n_parse_errors']}")
    print(f"\n  Scorecard: {md_path}")
    print(f"  JSON:      {json_path}")
    print(f"{'='*66}")


if __name__ == "__main__":
    main()
