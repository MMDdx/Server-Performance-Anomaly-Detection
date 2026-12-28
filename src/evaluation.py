"""
evaluation.py
=============
Point-level and event-level evaluation of anomaly detectors.

Metrics (all computed from actual model execution):
  - Precision / Recall / F1 (point level, positive class = anomaly)
  - Confusion matrix (TN, FP, FN, TP)
  - PR-AUC  (average precision - the main threshold-free metric; the anomaly
    class is rare so PR-AUC is more informative than ROC-AUC)
  - ROC-AUC (reported as an additional metric)

Event-level metrics:
  - A *true event* is a maximal run of consecutive labelled anomalous points.
  - A true event is "detected" if at least one point inside it is predicted
    anomalous; a predicted event is "correct" if it overlaps any true event.
  - Event precision / recall / F1 are computed from these definitions and are
    clearly distinguished from point-level metrics in every report.

Point-adjust protocol (supplementary only):
  - The standard SMD evaluation trick used by OmniAnomaly et al.: if any point
    of a true anomaly event is detected, ALL points of that event count as
    detected. Reported separately, never mixed with strict point metrics.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .data_loader import RESULTS_DIR

METRICS_DIR = RESULTS_DIR / "metrics"
REPORTS_DIR = RESULTS_DIR / "reports"
FIGURES_DIR = RESULTS_DIR / "figures"

METRIC_EXPLANATIONS_FA = {
    "precision": (
        "دقت (Precision): از نقاطی که مدل «ناهنجار» اعلام کرده، چند درصد واقعاً "
        "ناهنجار بوده‌اند. نرخ هشدارهای کاذب را کنترل می‌کند."
    ),
    "recall": (
        "بازیابی (Recall): از همهٔ نقاط واقعاً ناهنجار، چند درصد توسط مدل "
        "شناسایی شده‌اند. نرخ از‌دست‌رفتن ناهنجاری‌ها را کنترل می‌کند."
    ),
    "f1": (
        "امتیاز F1: میانگین همساز (هارمونیک) دقت و بازیابی؛ معیار اصلی مقایسهٔ "
        "مدل‌ها در این پروژه."
    ),
    "pr_auc": (
        "مساحت زیر منحنی دقت-بازیابی (PR-AUC): عملکرد مدل در همهٔ آستانه‌های "
        "ممکن؛ به‌دلیل کمیابی ناهنجاری‌ها informativeتر از ROC-AUC است."
    ),
    "roc_auc": (
        "مساحت زیر منحنی ROC: احتمال اینکه نمرهٔ یک نقطهٔ ناهنجار بالاتر از یک "
        "نقطهٔ عادی باشد؛ معیار تکمیلی."
    ),
}


# ==========================================================================
# Point-level metrics
# ==========================================================================
def point_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray | None = None,
) -> dict:
    """Strict point-level metrics. All numbers come from real predictions."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    result = {
        "n_points": int(len(y_true)),
        "n_true_anomalies": int(y_true.sum()),
        "n_predicted_anomalies": int(y_pred.sum()),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "n_true_positives": int(tp),
        "n_false_positives": int(fp),
        "n_false_negatives": int(fn),
        "n_true_negatives": int(tn),
    }
    if y_score is not None and len(np.unique(y_true)) == 2:
        y_score = np.asarray(y_score, dtype=np.float64)
        result["pr_auc"] = float(average_precision_score(y_true, y_score))
        result["roc_auc"] = float(roc_auc_score(y_true, y_score))
    return result


# ==========================================================================
# Event-level metrics
# ==========================================================================
def event_segments(mask: np.ndarray) -> list[tuple[int, int]]:
    """Maximal runs of consecutive True values -> list of (start, end_inclusive)."""
    mask = np.asarray(mask).astype(bool)
    if mask.size == 0:
        return []
    padded = np.concatenate(([False], mask, [False]))
    diff = np.diff(padded.astype(int))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1) - 1
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def _overlaps(seg_a: tuple[int, int], seg_b: tuple[int, int]) -> bool:
    return seg_a[0] <= seg_b[1] and seg_b[0] <= seg_a[1]


def event_level_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Event-based detection quality (clearly separate from point metrics)."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)

    true_events = event_segments(y_true == 1)
    pred_events = event_segments(y_pred == 1)

    detected = sum(
        1 for te in true_events if any(_overlaps(te, pe) for pe in pred_events)
    )
    correct_pred = sum(
        1 for pe in pred_events if any(_overlaps(pe, te) for te in true_events)
    )

    event_recall = detected / len(true_events) if true_events else None
    event_precision = correct_pred / len(pred_events) if pred_events else None
    if event_precision is not None and event_recall is not None:
        denom = event_precision + event_recall
        event_f1 = (2 * event_precision * event_recall / denom) if denom > 0 else 0.0
    else:
        event_f1 = None

    return {
        "n_true_events": len(true_events),
        "n_pred_events": len(pred_events),
        "n_detected_true_events": int(detected),
        "n_correct_pred_events": int(correct_pred),
        "event_recall": None if event_recall is None else float(event_recall),
        "event_precision": None if event_precision is None else float(event_precision),
        "event_f1": None if event_f1 is None else float(event_f1),
    }


# ==========================================================================
# Point-adjust protocol (supplementary)
# ==========================================================================
def point_adjust(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """SMD-style point adjustment (Su et al., 2019).

    If at least one point of a true anomaly event is detected, every point of
    that event is counted as detected. Used only as a SUPPLEMENTARY metric.
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int).copy()
    for start, end in event_segments(y_true == 1):
        if y_pred[start : end + 1].any():
            y_pred[start : end + 1] = 1
    return y_pred


def point_adjusted_f1(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    adjusted = point_adjust(y_true, y_pred)
    return {
        "point_adjusted_precision": float(
            precision_score(y_true, adjusted, zero_division=0)
        ),
        "point_adjusted_recall": float(
            recall_score(y_true, adjusted, zero_division=0)
        ),
        "point_adjusted_f1": float(f1_score(y_true, adjusted, zero_division=0)),
    }


# ==========================================================================
# Persistence
# ==========================================================================
def save_metrics(name: str, payload: dict) -> Path:
    """Write a metrics JSON file under results/metrics/."""
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    path = METRICS_DIR / f"{name}.json"
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return path


def load_metrics(name: str) -> dict:
    path = METRICS_DIR / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def full_evaluation(y_true, y_pred, y_score=None) -> dict:
    """Point-level + event-level + point-adjusted metrics in one dictionary."""
    return {
        "point": point_metrics(y_true, y_pred, y_score),
        "event": event_level_metrics(y_true, y_pred),
        "point_adjusted": point_adjusted_f1(y_true, y_pred),
    }
