"""Step 1: Forensic EDA & E0 Metadata-Only Shortcut Audit."""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from PIL import Image
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from tqdm import tqdm

from src.data.download import IMAGE_EXTENSIONS
from src.persistence import append_metrics_row, ensure_project_dirs, save_predictions_npz


def extract_source_id(file_path: Path) -> str:
    """Derive a canonical `source_id` from an image filename stem.

    Using the base filename stem links variants across DFF folders that share
    the same source identifier (and prevents train/val/test leakage).
    """
    return file_path.stem.strip()


def _inspect_single_image(args: Tuple[Path, Path, int, str]) -> Dict[str, Any]:
    img_path, raw_root, label, generator = args
    file_size = img_path.stat().st_size
    ext = img_path.suffix.lower().lstrip(".")
    rel_path = img_path.relative_to(raw_root).as_posix()
    source_id = extract_source_id(img_path)

    try:
        with Image.open(img_path) as im:
            orig_w, orig_h = im.size
            pil_format = (im.format or ext).upper()
            mode = im.mode
        corrupt = False
    except Exception:
        orig_w, orig_h = -1, -1
        pil_format = f"CORRUPT_{ext.upper()}"
        mode = "CORRUPT"
        corrupt = True

    return {
        "path": str(img_path),
        "rel_path": rel_path,
        "label": int(label),
        "generator": generator,
        "source_id": source_id,
        "orig_w": int(orig_w),
        "orig_h": int(orig_h),
        "file_size": int(file_size),
        "file_format": pil_format,
        "file_ext": ext,
        "color_mode": mode,
        "corrupt": bool(corrupt),
    }


def scan_dff_raw(
    cfg: Dict[str, Any],
    max_workers: int | None = None,
) -> pd.DataFrame:
    """Scan all extracted DFF images and record resolution, format, and size."""
    raw_root = Path(cfg["paths"]["dff_raw_dir"])
    classes_cfg = cfg["datasets"]["dff"]["classes"]

    tasks: List[Tuple[Path, Path, int, str]] = []
    for class_name, meta in classes_cfg.items():
        class_dir = raw_root / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(
                f"Missing class directory: {class_dir}. Run download & extraction first."
            )
        label = int(meta["label"])
        generator = str(meta["generator"])
        for p in sorted(class_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS and "__MACOSX" not in p.parts:
                tasks.append((p, raw_root, label, generator))

    if not tasks:
        raise RuntimeError(f"No images found under {raw_root}.")

    workers = max_workers or min(32, (os.cpu_count() or 4) * 4)
    records: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for rec in tqdm(
            ex.map(_inspect_single_image, tasks),
            total=len(tasks),
            desc="Forensic scan (DFF raw)",
            unit="img",
        ):
            records.append(rec)

    df = pd.DataFrame(records)
    return df


def compute_forensic_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute per-class forensic distributions and cross-class source_id overlap."""
    valid = df[~df["corrupt"]].copy()
    per_class: Dict[str, Any] = {}

    for gen, gdf in df.groupby("generator"):
        gv = gdf[~gdf["corrupt"]]
        res_counts = (
            (gv["orig_w"].astype(str) + "x" + gv["orig_h"].astype(str))
            .value_counts()
            .head(5)
            .to_dict()
        )
        per_class[str(gen)] = {
            "total_images": int(len(gdf)),
            "valid_images": int(len(gv)),
            "corrupt_images": int(gdf["corrupt"].sum()),
            "unique_source_ids": int(gdf["source_id"].nunique()),
            "width": {
                "min": int(gv["orig_w"].min()) if len(gv) else None,
                "p25": float(gv["orig_w"].quantile(0.25)) if len(gv) else None,
                "median": float(gv["orig_w"].median()) if len(gv) else None,
                "p75": float(gv["orig_w"].quantile(0.75)) if len(gv) else None,
                "max": int(gv["orig_w"].max()) if len(gv) else None,
                "mean": float(gv["orig_w"].mean()) if len(gv) else None,
                "std": float(gv["orig_w"].std()) if len(gv) else None,
            },
            "height": {
                "min": int(gv["orig_h"].min()) if len(gv) else None,
                "p25": float(gv["orig_h"].quantile(0.25)) if len(gv) else None,
                "median": float(gv["orig_h"].median()) if len(gv) else None,
                "p75": float(gv["orig_h"].quantile(0.75)) if len(gv) else None,
                "max": int(gv["orig_h"].max()) if len(gv) else None,
                "mean": float(gv["orig_h"].mean()) if len(gv) else None,
                "std": float(gv["orig_h"].std()) if len(gv) else None,
            },
            "file_size_bytes": {
                "min": int(gv["file_size"].min()) if len(gv) else None,
                "median": float(gv["file_size"].median()) if len(gv) else None,
                "mean": float(gv["file_size"].mean()) if len(gv) else None,
                "max": int(gv["file_size"].max()) if len(gv) else None,
            },
            "file_formats": gv["file_format"].value_counts().to_dict(),
            "color_modes": gv["color_mode"].value_counts().to_dict(),
            "top_resolutions": res_counts,
        }

    # Check source_id overlap across generators (verifies Section 2.1 caveat)
    id_sets = {str(gen): set(gdf["source_id"]) for gen, gdf in valid.groupby("generator")}
    overlap_matrix: Dict[str, Dict[str, int]] = {}
    for g1, s1 in id_sets.items():
        overlap_matrix[g1] = {g2: int(len(s1 & s2)) for g2, s2 in id_sets.items()}

    return {
        "total_images": int(len(df)),
        "valid_images": int(len(valid)),
        "corrupt_images": int(df["corrupt"].sum()),
        "class_balance": {
            "real_0": int((valid["label"] == 0).sum()),
            "fake_1": int((valid["label"] == 1).sum()),
        },
        "per_class": per_class,
        "source_id_overlap_matrix": overlap_matrix,
    }


def compute_eer(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute Equal Error Rate (EER) from binary labels and continuous scores."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    return float(0.5 * (fpr[idx] + fnr[idx]))


def bootstrap_auc_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float]:
    """Compute percentile bootstrap CI for ROC-AUC."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    aucs = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        if len(np.unique(yb)) < 2:
            continue
        aucs.append(roc_auc_score(yb, y_score[idx]))
    alpha = (1.0 - ci) / 2.0
    low, high = np.quantile(aucs, [alpha, 1.0 - alpha])
    return float(low), float(high)


def _build_e0_pipelines(random_state: int) -> Dict[str, Pipeline]:
    num_features = ["orig_w", "orig_h", "file_size"]
    cat_features = ["file_format"]

    logreg_pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
        ]
    )
    lgbm_pre = ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
        ]
    )

    return {
        "logreg": Pipeline(
            steps=[
                ("pre", logreg_pre),
                (
                    "clf",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "lightgbm": Pipeline(
            steps=[
                ("pre", lgbm_pre),
                (
                    "clf",
                    LGBMClassifier(
                        class_weight="balanced",
                        n_estimators=200,
                        learning_rate=0.05,
                        num_leaves=31,
                        random_state=random_state,
                        n_jobs=-1,
                        verbose=-1,
                    ),
                ),
            ]
        ),
    }


def run_e0_shortcut_baseline(
    df: pd.DataFrame,
    cfg: Dict[str, Any],
    drive_project_dir: str | Path,
) -> Dict[str, Any]:
    """Run E0 Metadata-Only Shortcut Baseline using strictly [orig_w, orig_h, file_size, file_format].

    Splits strictly by `source_id` (zero overlap between train and test) and
    evaluates both Logistic Regression and LightGBM.
    """
    valid = df[~df["corrupt"]].reset_index(drop=True)
    e0_cfg = cfg["e0_shortcut_audit"]
    features = list(e0_cfg["features"])
    seed = int(e0_cfg["random_state"])
    test_size = float(e0_cfg["test_size"])
    n_folds = int(e0_cfg["n_cv_folds"])
    threshold = float(e0_cfg["shortcut_auc_threshold"])
    n_boot = int(cfg["project"]["bootstrap_samples"])
    ci_level = float(cfg["project"]["bootstrap_ci"])

    X = valid[features].copy()
    y = valid["label"].to_numpy(dtype=np.int64)
    groups = valid["source_id"].to_numpy()
    generators = valid["generator"].to_numpy()

    # Holdout split grouped strictly by source_id
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(gss.split(X, y, groups=groups))
    assert len(set(groups[train_idx]) & set(groups[test_idx])) == 0, "E0 source_id leakage!"

    X_train, y_train = X.iloc[train_idx], y[train_idx]
    X_test, y_test = X.iloc[test_idx], y[test_idx]
    gen_test = generators[test_idx]

    pipelines = _build_e0_pipelines(random_state=seed)
    results: Dict[str, Any] = {
        "features": features,
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "models": {},
    }

    roc_plot_data: Dict[str, Tuple[np.ndarray, np.ndarray, float]] = {}

    for model_name, pipe in pipelines.items():
        # 1. Holdout fit & test
        pipe.fit(X_train, y_train)
        probs = pipe.predict_proba(X_test)[:, 1]
        test_auc = float(roc_auc_score(y_test, probs))
        test_eer = compute_eer(y_test, probs)
        ci_low, ci_high = bootstrap_auc_ci(
            y_test, probs, n_bootstrap=n_boot, ci=ci_level, seed=seed
        )

        # 2. 5-fold StratifiedGroupKFold CV (grouped by source_id)
        cv_aucs: List[float] = []
        n_unique_groups = int(pd.Series(groups).nunique())
        effective_folds = min(n_folds, n_unique_groups)
        if effective_folds >= 2:
            sgkf = StratifiedGroupKFold(n_splits=effective_folds)
            for tr_i, va_i in sgkf.split(X, y, groups=groups):
                cv_pipe = _build_e0_pipelines(random_state=seed)[model_name]
                cv_pipe.fit(X.iloc[tr_i], y[tr_i])
                va_probs = cv_pipe.predict_proba(X.iloc[va_i])[:, 1]
                cv_aucs.append(float(roc_auc_score(y[va_i], va_probs)))

        cv_mean = float(np.mean(cv_aucs)) if cv_aucs else test_auc
        cv_std = float(np.std(cv_aucs)) if cv_aucs else 0.0
        shortcut_detected = bool(test_auc >= threshold)

        # Persist raw predictions (.npz) and metrics row
        preds_path = save_predictions_npz(
            drive_project_dir=drive_project_dir,
            exp_id="E0",
            model_name=model_name,
            seed=seed,
            probs=probs,
            labels=y_test,
            generators=gen_test,
        )
        append_metrics_row(
            drive_project_dir=drive_project_dir,
            row={
                "exp_id": "E0",
                "model": f"metadata_{model_name}",
                "seed": seed,
                "split": "holdout_group_test",
                "roc_auc": round(test_auc, 6),
                "auc_ci_low": round(ci_low, 6),
                "auc_ci_high": round(ci_high, 6),
                "eer": round(test_eer, 6),
                "cv_auc_mean": round(cv_mean, 6),
                "cv_auc_std": round(cv_std, 6),
                "shortcut_detected": shortcut_detected,
                "preds_path": str(preds_path),
            },
        )

        fpr, tpr, _ = roc_curve(y_test, probs)
        roc_plot_data[model_name] = (fpr, tpr, test_auc)

        results["models"][model_name] = {
            "test_roc_auc": test_auc,
            "test_auc_95ci": [ci_low, ci_high],
            "test_eer": test_eer,
            "cv_roc_auc_mean": cv_mean,
            "cv_roc_auc_std": cv_std,
            "shortcut_detected": shortcut_detected,
            "preds_npz": str(preds_path),
        }

    # Explicit forensic interpretation note
    max_auc = max(m["test_roc_auc"] for m in results["models"].values())
    if max_auc >= threshold:
        results["forensic_verdict"] = (
            f"SHORTCUT DETECTED (max metadata-only ROC-AUC = {max_auc:.4f} >> 0.50). "
            "Resolution, file size, and/or file format strongly leak real-vs-fake labels in raw DFF. "
            "Must document this explicitly and avoid claiming PNG conversion removes pre-existing "
            "compression or resize-ratio traces."
        )
    else:
        results["forensic_verdict"] = (
            f"No strong metadata-only shortcut detected (max ROC-AUC = {max_auc:.4f})."
        )

    results["_roc_plot_data"] = roc_plot_data
    return results


def plot_forensic_eda_and_e0(
    df: pd.DataFrame,
    roc_plot_data: Dict[str, Tuple[np.ndarray, np.ndarray, float]],
    out_path: str | Path,
) -> Path:
    """Save a 2x3 forensic summary figure (width, height, file size, format,
    color mode, E0 ROC).

    Uses SHARED bin edges across generators and raw counts on a log y-axis so that
    constant-resolution classes (e.g. 100% 512x512 fakes) and variable-resolution
    reals are both visible on the same axes.
    """
    valid = df[~df["corrupt"]].copy()
    fig, axes = plt.subplots(2, 3, figsize=(19, 10))

    def _shared_hist(ax, col: str, title: str, xlabel: str, transform=None) -> None:
        values = valid[col].to_numpy(dtype=np.float64)
        if transform is not None:
            values = transform(values)
        lo, hi = float(np.min(values)), float(np.max(values))
        if hi <= lo:
            hi = lo + 1.0
        bins = np.linspace(lo, hi, 61)
        for gen, gdf in valid.groupby("generator"):
            v = gdf[col].to_numpy(dtype=np.float64)
            if transform is not None:
                v = transform(v)
            ax.hist(v, bins=bins, alpha=0.55, label=str(gen), histtype="stepfilled")
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Count (log scale)")
        ax.legend()

    _shared_hist(axes[0, 0], "orig_w", "Original Width per Generator", "Width (px)")
    _shared_hist(axes[0, 1], "orig_h", "Original Height per Generator", "Height (px)")
    _shared_hist(
        axes[0, 2],
        "file_size",
        "File Size per Generator",
        "log10(File Size in KB)",
        transform=lambda x: np.log10(np.clip(x / 1024.0, 1e-2, None)),
    )

    # File format counts per generator
    ax = axes[1, 0]
    fmt_ct = pd.crosstab(valid["generator"], valid["file_format"])
    fmt_ct.plot(kind="bar", stacked=True, ax=ax)
    ax.set_title("File Format Counts per Generator")
    ax.set_xlabel("Generator")
    ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=20)

    # Color mode counts per generator (grayscale confounder check)
    ax = axes[1, 1]
    mode_ct = pd.crosstab(valid["generator"], valid["color_mode"])
    mode_ct.plot(kind="bar", stacked=True, ax=ax)
    ax.set_title("Color Mode Counts per Generator")
    ax.set_xlabel("Generator")
    ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=20)

    # E0 Metadata-Only ROC curves
    ax = axes[1, 2]
    for name, (fpr, tpr, auc_val) in roc_plot_data.items():
        ax.plot(fpr, tpr, linewidth=2, label=f"E0 {name} (AUC={auc_val:.4f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Chance (AUC=0.50)")
    ax.set_title("E0 Metadata-Only Shortcut Baseline (ROC)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")

    plt.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def replot_from_artifacts(drive_project_dir: str | Path, seed: int = 42) -> Path:
    """Regenerate the forensic figure from saved `raw_inventory.csv` + E0 `.npz`
    predictions, without re-scanning images or retraining E0."""
    root = Path(drive_project_dir)
    df = pd.read_csv(root / "eda" / "raw_inventory.csv")
    roc_plot_data: Dict[str, Tuple[np.ndarray, np.ndarray, float]] = {}
    for name in ("logreg", "lightgbm"):
        npz_path = root / "preds" / f"E0_{name}_{seed}.npz"
        if not npz_path.is_file():
            continue
        d = np.load(npz_path)
        fpr, tpr, _ = roc_curve(d["labels"], d["probs"])
        roc_plot_data[name] = (fpr, tpr, float(roc_auc_score(d["labels"], d["probs"])))
    return plot_forensic_eda_and_e0(df, roc_plot_data, root / "eda" / "e0_forensic_distributions.png")


def run_step1_pipeline(
    cfg: Dict[str, Any],
    hf_report: Dict[str, Any] | None = None,
    kaggle_report: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Execute Forensic EDA + E0 and persist all outputs to Drive."""
    drive_dir = Path(cfg["paths"]["drive_project_dir"])
    dirs = ensure_project_dirs(drive_dir)

    df = scan_dff_raw(cfg)
    inventory_path = dirs["eda"] / "raw_inventory.csv"
    df.to_csv(inventory_path, index=False)

    forensic_summary = compute_forensic_summary(df)
    e0_results = run_e0_shortcut_baseline(df, cfg, drive_project_dir=drive_dir)
    roc_plot_data = e0_results.pop("_roc_plot_data")

    plot_path = plot_forensic_eda_and_e0(
        df, roc_plot_data, dirs["eda"] / "e0_forensic_distributions.png"
    )

    full_summary = {
        "track": cfg["project"]["track"],
        "hf_verification": hf_report,
        "kaggle_verification": kaggle_report,
        "forensic_eda": forensic_summary,
        "e0_shortcut_baseline": e0_results,
        "artifacts": {
            "raw_inventory_csv": str(inventory_path),
            "forensic_plot_png": str(plot_path),
        },
    }
    summary_path = dirs["eda"] / "eda_e0_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(full_summary, f, indent=2)

    return full_summary
