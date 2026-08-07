"""
metrics.py

Metrics for scoring agent predictions against golden ground truth.

Implements the concepts from Guide 02:
  - Binary confusion matrix (TP/FP/FN/TN) for should_escalate
  - Precision / Recall / F1
  - Multi-class confusion matrices for severity (0-3) and root_cause (8 values)
  - Macro-averaged F1 (unweighted per-class)
  - Wilson score confidence interval for small-n metrics

v2 additions (Guide 05):
  - Gate-aware escalate metrics: split auto-decided from queued, report gate_rate,
    compute precision/recall on the auto subset only.
  - Calibration bucketing: group (confidence, correct?) pairs by confidence range
    and compute per-bucket accuracy + Wilson CI. Validates whether self-reported
    confidence is trustworthy or a broken thermometer.
"""

import math
from typing import Any


def binary_confusion(gt_list: list[bool], pred_list: list[bool]) -> dict[str, int]:
    """Compute TP/FP/FN/TN from parallel lists of ground-truth and predicted booleans."""
    assert len(gt_list) == len(pred_list), "Lists must be same length"
    tp = sum(1 for g, p in zip(gt_list, pred_list) if g and p)
    fp = sum(1 for g, p in zip(gt_list, pred_list) if not g and p)
    fn = sum(1 for g, p in zip(gt_list, pred_list) if g and not p)
    tn = sum(1 for g, p in zip(gt_list, pred_list) if not g and not p)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def precision_recall_f1(cm: dict[str, int]) -> dict[str, float]:
    """Compute precision, recall, F1 from a confusion dict.

    Returns 0.0 for undefined values (rather than raising) so downstream
    aggregations don't crash on empty classes.
    """
    tp, fp, fn = cm["tp"], cm["fp"], cm["fn"]
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def multiclass_confusion(gt_list: list, pred_list: list, classes: list) -> dict[Any, dict[str, int]]:
    """Compute per-class TP/FP/FN counts for a multi-class problem.

    For each class C:
      TP = predicted C and ground truth was C
      FP = predicted C but ground truth was NOT C
      FN = ground truth was C but predicted something else
    TN is not meaningful for multi-class per-class analysis; omitted.

    Returns: dict mapping class label to {"tp", "fp", "fn"} counts.
    """
    assert len(gt_list) == len(pred_list), "Lists must be same length"
    result = {}
    for cls in classes:
        tp = sum(1 for g, p in zip(gt_list, pred_list) if g == cls and p == cls)
        fp = sum(1 for g, p in zip(gt_list, pred_list) if p == cls and g != cls)
        fn = sum(1 for g, p in zip(gt_list, pred_list) if g == cls and p != cls)
        result[cls] = {"tp": tp, "fp": fp, "fn": fn}
    return result


def macro_f1(multiclass_cm: dict[Any, dict[str, int]]) -> dict[str, Any]:
    """Compute per-class F1 and the unweighted macro-F1 across classes.

    Macro-F1 = simple average of per-class F1 scores. Punishes weak performance
    on rare classes; that's what we want for AIOps where critical (sev 3) is
    rare but matters most.
    """
    per_class = {}
    for cls, cm in multiclass_cm.items():
        prf = precision_recall_f1({**cm, "tn": 0})  # tn irrelevant for multi-class
        per_class[cls] = prf

    macro = sum(v["f1"] for v in per_class.values()) / len(per_class) if per_class else 0.0
    return {"per_class": per_class, "macro_f1": macro}


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Compute Wilson score confidence interval for a binomial proportion.

    Args:
        k: number of successes
        n: number of trials
        z: z-score for confidence level (1.96 = 95%, 2.576 = 99%)

    Returns:
        (lower, upper) tuple of proportions in [0.0, 1.0].

    Preferred over the naive normal-approximation CI because it doesn't produce
    invalid values (below 0 or above 1) for small n or extreme proportions.
    Guide 04 flags +/- ~10pp uncertainty at n=20; this function computes it exactly.
    """
    if n == 0:
        return (0.0, 0.0)
    p_hat = k / n
    denom = 1 + z**2 / n
    center = (p_hat + z**2 / (2 * n)) / denom
    margin = z * math.sqrt(p_hat * (1 - p_hat) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


def accuracy(gt_list: list, pred_list: list) -> float:
    """Simple accuracy. Included for reference; Guide 02 explains why it's misleading
    when classes are imbalanced. Report it, but never make a launch decision on it.
    """
    if not gt_list:
        return 0.0
    correct = sum(1 for g, p in zip(gt_list, pred_list) if g == p)
    return correct / len(gt_list)


# --------------------------------------------------------------------------
# v2 additions: gate-aware metrics and calibration bucketing
# --------------------------------------------------------------------------

def escalate_metrics_gate_aware(
    gt_list: list[bool],
    pred_list: list[bool | None],
) -> dict[str, Any]:
    """Compute escalate metrics separating auto-decided alerts from queued alerts.

    v2 introduces a HITL gate: low-confidence classifications are queued for human
    review with pred=None (see baseline_v2.py). For a fair v1-vs-v2 comparison
    we cannot count "queued" as either a hit or miss on escalate -- the agent
    deliberately deferred. Split reporting:

      - gate_rate = fraction of alerts queued (routed to human)
      - auto.precision / auto.recall / auto.f1 = escalate quality on the subset
        the agent actually decided

    A healthy v2 might auto-decide 60% of alerts at 90% precision, versus v1's
    100% auto-decide at 65% accuracy. The gate is doing real work.
    """
    assert len(gt_list) == len(pred_list), "Lists must be same length"
    n_total = len(gt_list)

    auto_pairs = [(g, p) for g, p in zip(gt_list, pred_list) if p is not None]
    n_auto = len(auto_pairs)
    n_queued = n_total - n_auto
    gate_rate = n_queued / n_total if n_total > 0 else 0.0

    if n_auto == 0:
        # Everything got queued; no auto decisions to score.
        empty_cm = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
        return {
            "n_total": n_total, "n_auto": 0, "n_queued": n_queued,
            "gate_rate": gate_rate,
            "auto": {"cm": empty_cm, "precision": 0.0, "recall": 0.0, "f1": 0.0},
        }

    gt_auto = [g for g, _ in auto_pairs]
    pred_auto = [p for _, p in auto_pairs]
    cm = binary_confusion(gt_auto, pred_auto)
    prf = precision_recall_f1(cm)

    return {
        "n_total": n_total,
        "n_auto": n_auto,
        "n_queued": n_queued,
        "gate_rate": gate_rate,
        "auto": {"cm": cm, **prf},
    }


# Default bucket edges chosen to align with the four anchor points in the CLASSIFY
# prompt's confidence rubric (Guide 05a annotation D5): 0.3 = guessing,
# 0.5 = ambiguous, 0.7 = reasonable disagreement, 0.9 = SRE consensus.
# The trailing 1.0001 ensures the last bucket includes exactly-1.0 predictions.
DEFAULT_CALIBRATION_EDGES = [0.0, 0.3, 0.5, 0.7, 0.9, 1.0001]


def calibration_buckets(
    pairs: list[tuple[float, bool]],
    edges: list[float] | None = None,
) -> list[dict[str, Any]]:
    """Bucket (confidence, was_correct) pairs by confidence range and score per-bucket accuracy.

    A calibrated model shows accuracy rising monotonically with confidence:
    the 0.9-bucket should be ~90% correct, the 0.5-bucket should be ~50% correct.
    A broken thermometer shows flat accuracy across buckets (model has no idea
    when it's wrong), making the HITL gate meaningless.

    Returns a list of bucket dicts sorted low->high, each with:
        range: str        e.g. "[0.70, 0.90)"
        n: int
        correct: int
        accuracy: float
        ci_lo, ci_hi: Wilson 95% CI on the accuracy proportion
    """
    if edges is None:
        edges = list(DEFAULT_CALIBRATION_EDGES)

    buckets = []
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        in_bucket = [(c, ok) for c, ok in pairs if lo <= c < hi]
        n = len(in_bucket)
        correct = sum(1 for _, ok in in_bucket if ok)
        acc = correct / n if n > 0 else 0.0
        ci_lo, ci_hi = wilson_ci(correct, n) if n > 0 else (0.0, 0.0)
        is_last = i == len(edges) - 2
        # Display the last bucket's upper bound as 1.0, closed on the right.
        upper_display = 1.0 if is_last else hi
        bracket = "]" if is_last else ")"
        buckets.append({
            "range": f"[{lo:.2f}, {upper_display:.2f}{bracket}",
            "n": n,
            "correct": correct,
            "accuracy": acc,
            "ci_lo": ci_lo,
            "ci_hi": ci_hi,
        })
    return buckets


if __name__ == "__main__":
    # ---- v1 sanity checks (Guide 02 running example) ----
    # 100 alerts: 20 true escalate, 80 not. Agent flagged 25 as escalate.
    # TP=18, FP=7, FN=2, TN=73. Expected: precision=72%, recall=90%, F1=80%.
    gt = [True] * 20 + [False] * 80
    pred = [True] * 18 + [False] * 2 + [True] * 7 + [False] * 73
    cm = binary_confusion(gt, pred)
    prf = precision_recall_f1(cm)
    print(f"Confusion: {cm}")
    print(f"Precision: {prf['precision']:.3f} (expected 0.720)")
    print(f"Recall:    {prf['recall']:.3f} (expected 0.900)")
    print(f"F1:        {prf['f1']:.3f} (expected 0.800)")
    print(f"Wilson CI on precision: {wilson_ci(18, 25)}")

    # ---- v2 sanity check: gate-aware escalate metrics ----
    # 10 alerts: 6 auto-decided (4 correct, 2 wrong), 4 queued (pred=None).
    # gate_rate = 4/10 = 40%. On the auto subset: TP=3, FP=1, FN=1, TN=1.
    print("\n--- Gate-aware escalate metrics ---")
    gt_v2 = [True, True, True, True, False, False, False, False, False, False]
    pred_v2 = [True, True, True, None, False, None, True, None, False, None]
    #   auto: (T,T)=TP (T,T)=TP (T,T)=TP -- (F,F)=TN -- (F,T)=FP -- (F,F)=TN --
    #   queued indices: 3, 5, 7, 9  -> n_queued=4, n_auto=6
    # Wait: index 3 is (True, None) so ground truth True got queued -> not counted.
    # auto pairs: (T,T),(T,T),(T,T),(F,F),(F,T),(F,F) => TP=3, FP=1, FN=0, TN=2.
    gm = escalate_metrics_gate_aware(gt_v2, pred_v2)
    print(f"n_total={gm['n_total']}, n_auto={gm['n_auto']}, n_queued={gm['n_queued']}")
    print(f"gate_rate={gm['gate_rate']:.2f} (expected 0.40)")
    print(f"auto.cm={gm['auto']['cm']} (expected tp=3, fp=1, fn=0, tn=2)")
    print(f"auto.precision={gm['auto']['precision']:.3f} (expected 0.750)")
    print(f"auto.recall={gm['auto']['recall']:.3f} (expected 1.000)")

    # ---- v2 sanity check: calibration bucketing ----
    # Perfectly-calibrated example: 10 preds spread across confidence,
    # correctness matches bucket ~expectation.
    print("\n--- Calibration buckets ---")
    calib_pairs = [
        (0.20, False), (0.25, False),           # bucket [0.00, 0.30): 0/2 correct
        (0.35, False), (0.45, True),            # bucket [0.30, 0.50): 1/2 correct
        (0.55, True), (0.65, False),            # bucket [0.50, 0.70): 1/2 correct
        (0.75, True), (0.85, True),             # bucket [0.70, 0.90): 2/2 correct
        (0.92, True), (0.98, True),             # bucket [0.90, 1.00]: 2/2 correct
    ]
    for b in calibration_buckets(calib_pairs):
        print(f"  {b['range']}  n={b['n']}  correct={b['correct']}  "
              f"acc={b['accuracy']:.2f}  ci=[{b['ci_lo']:.2f}, {b['ci_hi']:.2f}]")
