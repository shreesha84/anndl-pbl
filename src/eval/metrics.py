"""Evaluation metrics, thresholding (tau_val vs tau_oracle), and bootstrap CIs."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)

from src.data.eda_e0 import bootstrap_auc_ci, compute_eer


def find_optimal_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Find the EER/Youden-optimal decision threshold on a validation (or oracle) split."""
    fpr, tpr, thresholds = roc_curve(y_true, probs)
    youden_j = tpr - fpr
    best_idx = int(np.argmax(youden_j))
    return float(thresholds[best_idx])


def metrics_at_threshold(
    y_true: np.ndarray, probs: np.ndarray, threshold: float
) -> Dict[str, Any]:
    """Compute Accuracy, F1, FPR, FNR, and confusion matrix at a fixed threshold."""
    preds = (probs >= threshold).astype(np.int64)
    y_int = np.asarray(y_true, dtype=np.int64)
    tn, fp, fn, tp = confusion_matrix(y_int, preds, labels=[0, 1]).ravel()
    fpr = float(fp / max(1, fp + tn))
    fnr = float(fn / max(1, fn + tp))
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_int, preds)),
        "f1": float(f1_score(y_int, preds, zero_division=0)),
        "fpr": fpr,
        "fnr": fnr,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def evaluate_predictions(
    y_true: np.ndarray,
    probs: np.ndarray,
    tau_val: Optional[float] = None,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute complete Section 6 metrics suite from continuous probabilities."""
    y_int = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)

    auc_val = float(roc_auc_score(y_int, p))
    ci_low, ci_high = bootstrap_auc_ci(y_int, p, n_bootstrap=n_bootstrap, ci=ci, seed=seed)
    eer_val = compute_eer(y_int, p)

    tau_oracle = find_optimal_threshold(y_int, p)
    oracle_m = metrics_at_threshold(y_int, p, tau_oracle)

    out: Dict[str, Any] = {
        "roc_auc": auc_val,
        "auc_ci_low": ci_low,
        "auc_ci_high": ci_high,
        "eer": eer_val,
        "tau_oracle": tau_oracle,
        "acc_oracle": oracle_m["accuracy"],
        "f1_oracle": oracle_m["f1"],
        "fpr_oracle": oracle_m["fpr"],
        "fnr_oracle": oracle_m["fnr"],
    }
    if tau_val is not None:
        val_m = metrics_at_threshold(y_int, p, tau_val)
        out.update(
            {
                "tau_val": float(tau_val),
                "acc_val_thresh": val_m["accuracy"],
                "f1_val_thresh": val_m["f1"],
                "fpr_val_thresh": val_m["fpr"],
                "fnr_val_thresh": val_m["fnr"],
                "tn": val_m["tn"],
                "fp": val_m["fp"],
                "fn": val_m["fn"],
                "tp": val_m["tp"],
            }
        )
    return out
