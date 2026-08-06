"""
run.py

CLI entry point for the eval harness. Loads the golden dataset, runs an agent
on every alert, computes metrics, writes a dated scorecard.

Usage:
    python -m evals.run --agent v1
    python -m evals.run --agent v1 --dataset data/golden.jsonl
"""

import argparse
import datetime as dt
import json
from pathlib import Path

from anthropic import Anthropic

from agents.baseline_v1 import classify_alert as classify_v1
from evals.metrics import (
    accuracy,
    binary_confusion,
    macro_f1,
    multiclass_confusion,
    precision_recall_f1,
    wilson_ci,
)

AGENTS = {"v1": classify_v1}

SEVERITIES = [0, 1, 2, 3]
ROOT_CAUSES = [
    "capacity", "service_down", "network", "auth",
    "database", "cascade", "data_quality", "unknown",
]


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


def compute_all_metrics(results: list[dict]) -> dict:
    """Compute the full metrics bundle across the run."""
    successful = [r for r in results if not r["prediction"].get("parse_error")]
    parse_errors = [r for r in results if r["prediction"].get("parse_error")]

    # Escalate (binary)
    gt_esc = [r["alert"]["labels"]["should_escalate"] for r in successful]
    pred_esc = [r["prediction"]["should_escalate"] for r in successful]
    esc_cm = binary_confusion(gt_esc, pred_esc)
    esc_correct = sum(1 for g, p in zip(gt_esc, pred_esc) if g == p)

    # Severity (multi-class)
    gt_sev = [r["alert"]["labels"]["severity"] for r in successful]
    pred_sev = [r["prediction"]["severity"] for r in successful]
    sev_cm = multiclass_confusion(gt_sev, pred_sev, SEVERITIES)
    sev_correct = sum(1 for g, p in zip(gt_sev, pred_sev) if g == p)

    # Root cause (multi-class)
    gt_rc = [r["alert"]["labels"]["root_cause_bucket"] for r in successful]
    pred_rc = [r["prediction"]["root_cause_bucket"] for r in successful]
    rc_cm = multiclass_confusion(gt_rc, pred_rc, ROOT_CAUSES)
    rc_correct = sum(1 for g, p in zip(gt_rc, pred_rc) if g == p)

    # Overall (all 3 fields must match)
    correct_all = sum(
        1 for r in successful
        if r["prediction"]["severity"] == r["alert"]["labels"]["severity"]
        and r["prediction"]["root_cause_bucket"] == r["alert"]["labels"]["root_cause_bucket"]
        and r["prediction"]["should_escalate"] == r["alert"]["labels"]["should_escalate"]
    )

    n = len(successful)
    return {
        "n_total": len(results),
        "n_successful": n,
        "n_parse_errors": len(parse_errors),
        "escalate": {
            "cm": esc_cm,
            "metrics": precision_recall_f1(esc_cm),
            "accuracy": accuracy(gt_esc, pred_esc),
            "ci_accuracy": wilson_ci(esc_correct, n),
        },
        "severity": {
            "cm": sev_cm,
            "macro": macro_f1(sev_cm),
            "accuracy": accuracy(gt_sev, pred_sev),
            "ci_accuracy": wilson_ci(sev_correct, n),
        },
        "root_cause": {
            "cm": rc_cm,
            "macro": macro_f1(rc_cm),
            "accuracy": accuracy(gt_rc, pred_rc),
            "ci_accuracy": wilson_ci(rc_correct, n),
        },
        "overall": {
            "correct_all_fields": correct_all,
            "accuracy": correct_all / n if n else 0.0,
            "ci": wilson_ci(correct_all, n),
        },
        "parse_errors": parse_errors,
    }


def find_misses(results: list[dict]) -> list[dict]:
    """Return alerts where the agent got at least one field wrong."""
    misses = []
    for r in results:
        if r["prediction"].get("parse_error"):
            continue
        gt = r["alert"]["labels"]
        pred = r["prediction"]
        mismatches = []
        if pred["severity"] != gt["severity"]:
            mismatches.append(f"severity: gt={gt['severity']} → pred={pred['severity']}")
        if pred["root_cause_bucket"] != gt["root_cause_bucket"]:
            mismatches.append(f"root_cause: gt={gt['root_cause_bucket']} → pred={pred['root_cause_bucket']}")
        if pred["should_escalate"] != gt["should_escalate"]:
            mismatches.append(f"escalate: gt={gt['should_escalate']} → pred={pred['should_escalate']}")
        if mismatches:
            misses.append({"alert": r["alert"], "prediction": pred, "mismatches": mismatches})
    return misses


def write_scorecard(results: list[dict], metrics: dict, agent_name: str, output_path: Path) -> None:
    """Write the markdown scorecard to disk."""
    misses = find_misses(results)
    L = []
    L.append(f"# Scorecard: agent {agent_name} — {dt.date.today().isoformat()}")
    L.append("")
    L.append(f"- **Dataset:** {metrics['n_total']} alerts")
    L.append(f"- **Successful classifications:** {metrics['n_successful']}")
    L.append(f"- **Parse errors:** {metrics['n_parse_errors']}")
    L.append("")

    ov = metrics["overall"]
    L.append("## Overall (all 3 fields must match)")
    L.append("")
    L.append(f"**{ov['correct_all_fields']}/{metrics['n_successful']} alerts perfect** "
             f"({ov['accuracy']*100:.1f}%; 95% CI {ov['ci'][0]*100:.1f}–{ov['ci'][1]*100:.1f}%)")
    L.append("")

    # Escalate
    esc = metrics["escalate"]
    L.append("## Escalate (binary)")
    L.append("")
    L.append("| Metric | Value |")
    L.append("|---|---|")
    L.append(f"| Accuracy | {esc['accuracy']*100:.1f}% (95% CI {esc['ci_accuracy'][0]*100:.1f}–{esc['ci_accuracy'][1]*100:.1f}%) |")
    L.append(f"| Precision | {esc['metrics']['precision']*100:.1f}% |")
    L.append(f"| Recall | {esc['metrics']['recall']*100:.1f}% |")
    L.append(f"| F1 | {esc['metrics']['f1']*100:.1f}% |")
    L.append(f"| Confusion | TP={esc['cm']['tp']} · FP={esc['cm']['fp']} · FN={esc['cm']['fn']} · TN={esc['cm']['tn']} |")
    L.append("")

    # Severity
    sev = metrics["severity"]
    L.append("## Severity (0-3)")
    L.append("")
    L.append(f"- Accuracy: **{sev['accuracy']*100:.1f}%** (95% CI {sev['ci_accuracy'][0]*100:.1f}–{sev['ci_accuracy'][1]*100:.1f}%)")
    L.append(f"- Macro-F1: **{sev['macro']['macro_f1']*100:.1f}%**")
    L.append("")
    L.append("| Sev | Precision | Recall | F1 | TP | FP | FN |")
    L.append("|---|---|---|---|---|---|---|")
    for cls in SEVERITIES:
        pc = sev["macro"]["per_class"][cls]
        cm = sev["cm"][cls]
        L.append(f"| {cls} | {pc['precision']*100:.0f}% | {pc['recall']*100:.0f}% | {pc['f1']*100:.0f}% | {cm['tp']} | {cm['fp']} | {cm['fn']} |")
    L.append("")

    # Root cause
    rc = metrics["root_cause"]
    L.append("## Root cause (8 buckets)")
    L.append("")
    L.append(f"- Accuracy: **{rc['accuracy']*100:.1f}%** (95% CI {rc['ci_accuracy'][0]*100:.1f}–{rc['ci_accuracy'][1]*100:.1f}%)")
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
        L.append(f"| {cls} | {pc['precision']*100:.0f}% | {pc['recall']*100:.0f}% | {pc['f1']*100:.0f}% | {cm['tp']} | {cm['fp']} | {cm['fn']} |")
    L.append("")

    # Misses
    L.append(f"## Misses ({len(misses)} / {metrics['n_successful']})")
    L.append("")
    L.append("Each entry shows the mismatch, the agent's own reasoning, and the human ground-truth reasoning.")
    L.append("")
    for i, m in enumerate(misses, 1):
        alert = m["alert"]
        pred = m["prediction"]
        gt = alert["labels"]
        meta = alert["metadata"]
        L.append(f"### Miss {i} — {alert['id']} ({meta['bucket_source']}, difficulty: {meta['difficulty']})")
        L.append("")
        L.append(f"**Alert:** `{alert['raw_text']}`")
        L.append("")
        L.append("**Mismatches:**")
        for mm in m["mismatches"]:
            L.append(f"- {mm}")
        L.append("")
        L.append(f"**Agent reasoning:** {pred.get('reasoning', '(none)')}")
        L.append("")
        gt_reason = gt.get("severity_reason") or gt.get("notes") or "(none)"
        L.append(f"**Ground truth reasoning:** {gt_reason}")
        L.append("")

    # Parse errors
    if metrics["parse_errors"]:
        L.append(f"## Parse errors ({len(metrics['parse_errors'])})")
        L.append("")
        for pe in metrics["parse_errors"]:
            L.append(f"- **{pe['alert']['id']}**: {pe['prediction'].get('error', 'unknown')}")

    output_path.write_text("\n".join(L), encoding="utf-8")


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

    date_str = dt.date.today().isoformat()
    output_path = Path(args.output_dir) / f"{args.agent}_{date_str}.md"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_scorecard(results, metrics, args.agent, output_path)

    ov = metrics["overall"]
    print(f"\n{'='*66}")
    print(f"  SUMMARY  agent={args.agent}  n={metrics['n_successful']}/{metrics['n_total']}")
    print(f"{'='*66}")
    print(f"  Overall (all fields match):  {ov['correct_all_fields']:2d}/{metrics['n_successful']}  ({ov['accuracy']*100:.1f}%)")
    print(f"  Escalate F1:                 {metrics['escalate']['metrics']['f1']*100:.1f}%")
    print(f"  Severity macro-F1:           {metrics['severity']['macro']['macro_f1']*100:.1f}%")
    print(f"  Root-cause macro-F1:         {metrics['root_cause']['macro']['macro_f1']*100:.1f}%")
    print(f"  Parse errors:                {metrics['n_parse_errors']}")
    print(f"\n  Scorecard: {output_path}")
    print(f"{'='*66}")


if __name__ == "__main__":
    main()
