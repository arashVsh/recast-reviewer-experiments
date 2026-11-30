from __future__ import annotations

from collections.abc import Sequence
import math
from collections import Counter


def low_fpr_metrics(clean, perturbed, rates=(0.001, 0.01)):
    """Highest empirical TPR with FPR at most the requested bound, keeping ties intact."""
    clean_counts, adv_counts = Counter(clean), Counter(perturbed)
    scores = sorted(clean_counts.keys() | adv_counts.keys(), reverse=True)
    metrics = {}
    for rate in rates:
        budget = math.floor(len(clean) * rate)
        fp = tp = 0
        threshold = None
        for score in scores:
            if fp + clean_counts[score] > budget:
                break
            fp += clean_counts[score]
            tp += adv_counts[score]
            threshold = score
        suffix = str(rate).replace(".", "p")
        metrics[f"tpr_at_fpr_{suffix}"] = tp / len(perturbed)
        metrics[f"empirical_fpr_{suffix}"] = fp / len(clean)
        metrics[f"threshold_at_fpr_{suffix}"] = threshold
    return metrics


def roc_auc(labels: Sequence[int], scores: Sequence[float]) -> float:
    if len(labels) != len(scores) or not labels:
        raise ValueError("Labels and scores must be non-empty and have equal length.")
    if any(label not in (0, 1) for label in labels):
        raise ValueError("ROC-AUC labels must be binary.")
    if any(not math.isfinite(score) for score in scores):
        raise ValueError("ROC-AUC scores must be finite.")
    positives = sum(int(label == 1) for label in labels)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        raise ValueError("ROC-AUC needs positive and negative examples.")

    ordered = sorted(enumerate(scores), key=lambda item: item[1])
    ranks = [0.0] * len(scores)
    position = 0
    while position < len(ordered):
        end = position + 1
        while end < len(ordered) and ordered[end][1] == ordered[position][1]:
            end += 1
        average_rank = ((position + 1) + end) / 2.0
        for index in range(position, end):
            ranks[ordered[index][0]] = average_rank
        position = end
    positive_rank_sum = sum(rank for rank, label in zip(ranks, labels) if label == 1)
    return (positive_rank_sum - positives * (positives + 1) / 2) / (
        positives * negatives
    )


def balanced_accuracy_threshold(
    labels: Sequence[int], scores: Sequence[float]
) -> tuple[float, float]:
    """Return a validation-only threshold and its balanced accuracy.

    Scores at or above the threshold are classified as adversarial. Ties use
    the midpoint between adjacent distinct scores, so applying the returned
    threshold reproduces the selected split.
    """
    if len(labels) != len(scores) or not labels:
        raise ValueError("Labels and scores must be non-empty and have equal length.")
    if any(label not in (0, 1) for label in labels):
        raise ValueError("Threshold labels must be binary.")
    if any(not math.isfinite(score) for score in scores):
        raise ValueError("Threshold scores must be finite.")
    positives = sum(label == 1 for label in labels)
    negatives = len(labels) - positives
    if not positives or not negatives:
        raise ValueError("Threshold selection needs both classes.")

    ordered = sorted(zip(scores, labels), reverse=True)
    true_positive = false_positive = 0
    best_accuracy = 0.5
    best_threshold = math.nextafter(ordered[0][0], math.inf)
    position = 0
    while position < len(ordered):
        score = ordered[position][0]
        end = position
        while end < len(ordered) and ordered[end][0] == score:
            if ordered[end][1] == 1:
                true_positive += 1
            else:
                false_positive += 1
            end += 1
        true_negative = negatives - false_positive
        accuracy = 0.5 * (
            true_positive / positives + true_negative / negatives
        )
        next_score = ordered[end][0] if end < len(ordered) else math.nextafter(score, -math.inf)
        threshold = (score + next_score) / 2 if math.isfinite(next_score) else score
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_threshold = threshold
        position = end
    return best_threshold, best_accuracy
