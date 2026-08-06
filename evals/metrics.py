"""
metrics.py

Metrics for scoring agent predictions against golden ground truth.

Implements the concepts from Guide 02:
  - Binary confusion matrix (TP/FP/FN/TN) for should_escalate
  - Precision / Recall / F1
  - Multi-class confusion matrices for severity (0-3) and root_cause (8 values)
  - Macro-averaged F1 (unweighted per-class)
  - Wilson score confidence interval for small-n metrics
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


if __name__ == "__main__":
    # Quick sanity checks on the Guide 02 running example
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
