from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from . import config as C


def expected_calibration_error(y_true: np.ndarray, proba: np.ndarray,
                               n_bins: int = 15) -> float:
    proba = np.asarray(proba, dtype=np.float64)
    if proba.ndim == 1:
        proba = np.column_stack([1.0 - proba, proba])
    conf = proba.max(axis=1)
    pred = proba.argmax(axis=1)
    correct = (pred == np.asarray(y_true)).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(conf)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if not m.any():
            continue
        ece += m.sum() / n * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def multiclass_brier(y_true: np.ndarray, proba: np.ndarray) -> float:
    proba = np.asarray(proba, dtype=np.float64)
    if proba.ndim == 1:
        proba = np.column_stack([1.0 - proba, proba])
    onehot = np.zeros_like(proba)
    onehot[np.arange(len(y_true)), np.asarray(y_true, dtype=int)] = 1.0
    return float(np.mean(np.sum((proba - onehot) ** 2, axis=1)))


def compute(y_true: Sequence[int], proba: np.ndarray, task_type: str,
            n_classes: Optional[int] = None) -> Dict[str, float]:
    from sklearn.metrics import (
        average_precision_score, roc_auc_score, f1_score, balanced_accuracy_score,
        matthews_corrcoef, precision_score, recall_score, accuracy_score,
        confusion_matrix,
    )
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(proba, dtype=np.float64)
    if p.ndim == 1:
        p = np.column_stack([1.0 - p, p])
    pred = p.argmax(axis=1)
    out: Dict[str, float] = {}

    if task_type == "binary":
        pos = p[:, 1] if p.shape[1] > 1 else p[:, 0]
        out["auprc"] = float(average_precision_score(y, pos)) if len(np.unique(y)) > 1 else float("nan")
        out["roc_auc"] = float(roc_auc_score(y, pos)) if len(np.unique(y)) > 1 else float("nan")
        out["precision"] = float(precision_score(y, pred, zero_division=0))
        out["recall"] = float(recall_score(y, pred, zero_division=0))
        out["sensitivity"] = out["recall"]
        cm = confusion_matrix(y, pred, labels=[0, 1])
        tn, fp = int(cm[0, 0]), int(cm[0, 1])
        out["specificity"] = float(tn / (tn + fp)) if (tn + fp) else float("nan")
        out["brier"] = float(np.mean((p[:, 1] - (y == 1)) ** 2))
    else:
        out["macro_precision"] = float(precision_score(y, pred, average="macro", zero_division=0))
        out["macro_recall"] = float(recall_score(y, pred, average="macro", zero_division=0))
        out["weighted_f1"] = float(f1_score(y, pred, average="weighted", zero_division=0))
        out["brier"] = multiclass_brier(y, p)

    out["macro_f1"] = float(f1_score(y, pred, average="macro", zero_division=0))
    out["balanced_accuracy"] = float(balanced_accuracy_score(y, pred))
    out["accuracy"] = float(accuracy_score(y, pred))
    out["mcc"] = float(matthews_corrcoef(y, pred))
    out["ece"] = expected_calibration_error(y, p)
    out["n_samples"] = int(len(y))
    return out


def per_class_recall(y_true: Sequence[int], proba: np.ndarray,
                     classes: List[str]) -> Dict[str, float]:
    from sklearn.metrics import recall_score
    y = np.asarray(y_true, dtype=int)
    pred = np.asarray(proba).argmax(axis=1)
    rec = recall_score(y, pred, average=None, labels=list(range(len(classes))),
                       zero_division=0)
    return {"recall_" + c: float(r) for c, r in zip(classes, rec)}


def confusion(y_true: Sequence[int], proba: np.ndarray, n_classes: int) -> np.ndarray:
    from sklearn.metrics import confusion_matrix
    pred = np.asarray(proba).argmax(axis=1)
    return confusion_matrix(y_true, pred, labels=list(range(n_classes)))


def primary(metrics: Dict[str, float], ds: str) -> float:
    return float(metrics.get(C.primary_metric(ds), np.nan))


def degradation(clean: float, corrupted: float) -> Dict[str, float]:
    absd = clean - corrupted
    rel = absd / clean if clean not in (0.0,) and np.isfinite(clean) else float("nan")
    return dict(abs_degradation=float(absd), rel_degradation=float(rel))


def area_under_corruption_curve(levels: Sequence[float],
                                scores: Sequence[float]) -> float:
    lv = np.asarray(levels, dtype=float)
    sc = np.asarray(scores, dtype=float)
    order = np.argsort(lv)
    lv, sc = lv[order], sc[order]
    if len(lv) < 2:
        return float(sc.mean()) if len(sc) else float("nan")
    return float(np.trapezoid(sc, lv) / (lv[-1] - lv[0]))
