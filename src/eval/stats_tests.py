"""Paired Statistical Significance Tests for Publication Rigor (Section 7.5).

Runs directly on saved `.npz` predictions (zero GPU cost):
  * Paired Bootstrap Test on delta ROC-AUC (1,000 resamples on shared indices)
  * McNemar's Test (exact two-sided binomial p-value + continuity-corrected chi2)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score


def paired_bootstrap_auc_test(
    y_true: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired bootstrap test for H0: AUC(A) == AUC(B) on shared test samples."""
    y = np.asarray(y_true, dtype=np.int64)
    pa = np.asarray(probs_a, dtype=np.float64)
    pb = np.asarray(probs_b, dtype=np.float64)
    if not (len(y) == len(pa) == len(pb)):
        raise ValueError("y_true, probs_a, and probs_b must have identical length.")

    auc_a = float(roc_auc_score(y, pa))
    auc_b = float(roc_auc_score(y, pb))
    obs_diff = auc_a - auc_b

    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        diffs.append(roc_auc_score(yb, pa[idx]) - roc_auc_score(yb, pb[idx]))

    diffs_arr = np.asarray(diffs, dtype=np.float64)
    alpha = (1.0 - ci) / 2.0
    ci_low, ci_high = np.quantile(diffs_arr, [alpha, 1.0 - alpha])

    # Two-sided paired bootstrap p-value (shifted to null mean 0)
    centered = diffs_arr - np.mean(diffs_arr)
    p_value = float((np.sum(np.abs(centered) >= abs(obs_diff)) + 1.0) / (len(centered) + 1.0))

    return {
        "auc_a": auc_a,
        "auc_b": auc_b,
        "delta_auc": obs_diff,
        "delta_ci_low": float(ci_low),
        "delta_ci_high": float(ci_high),
        "p_value": p_value,
    }


def mcnemar_test(
    y_true: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    tau_a: float = 0.5,
    tau_b: float = 0.5,
) -> Dict[str, Any]:
    """Exact two-sided McNemar's test comparing binary predictions of A vs B."""
    y = np.asarray(y_true, dtype=np.int64)
    pred_a = (np.asarray(probs_a, dtype=np.float64) >= tau_a).astype(np.int64)
    pred_b = (np.asarray(probs_b, dtype=np.float64) >= tau_b).astype(np.int64)

    correct_a = pred_a == y
    correct_b = pred_b == y

    n10 = int(np.sum(correct_a & ~correct_b))  # A right, B wrong
    n01 = int(np.sum(~correct_a & correct_b))  # A wrong, B right
    n_disc = n10 + n01

    if n_disc == 0:
        return {"n10_a_only": 0, "n01_b_only": 0, "chi2_cc": 0.0, "p_value": 1.0}

    chi2_cc = float(((abs(n10 - n01) - 1.0) ** 2) / n_disc) if abs(n10 - n01) > 0 else 0.0
    p_val = float(binomtest(min(n10, n01), n=n_disc, p=0.5, alternative="two-sided").pvalue)
    return {
        "n10_a_only": n10,
        "n01_b_only": n01,
        "chi2_cc": chi2_cc,
        "p_value": p_val,
    }


def compare_npz_models(
    npz_a: str | Path,
    npz_b: str | Path,
    tau_a: Optional[float] = None,
    tau_b: Optional[float] = None,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Load two saved `.npz` prediction files and run both significance tests."""
    da = np.load(npz_a, allow_pickle=True)
    db = np.load(npz_b, allow_pickle=True)
    if not np.array_equal(da["labels"], db["labels"]):
        raise ValueError("Cannot run paired test: label arrays do not match!")

    y = da["labels"]
    pa, pb = da["probs"], db["probs"]
    boot = paired_bootstrap_auc_test(y, pa, pb, n_bootstrap=n_bootstrap, seed=seed)
    mcn = mcnemar_test(y, pa, pb, tau_a=tau_a or 0.5, tau_b=tau_b or 0.5)
    return {
        "model_a": Path(npz_a).stem,
        "model_b": Path(npz_b).stem,
        "bootstrap_auc": boot,
        "mcnemar": mcn,
    }
