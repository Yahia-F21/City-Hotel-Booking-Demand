"""Section 9 Experiment: Original vs. PCA vs. LDA comparison for Classification.

Uses the exact leakage-free 70/15/15 split from `src/classification/data.py` and
the Logistic Regression configuration documented in `outputs/classification_member1_handoff.json`,
plus HistGradientBoostingClassifier so at least two supervised classifiers are
compared across Original, PCA (90% variance), and LDA (1 component) representations.

All dimensionality-reduction transformers (PCA and LDA) are fitted strictly on
training data inside scikit-learn Pipelines (and inside CV folds) to prevent leakage.
Representations compared (per model):
    1. Original  - scaled features, no dimensionality reduction
    2. PCA       - components kept to explain 90% of the variance
    3. LDA       - a single discriminant component

Evaluation:
    Each configuration gets stratified K-fold cross-validation on the
    training data (CV F1), then is scored on the validation and test
    splits (F1, ROC-AUC, PR-AUC), plus fit time in seconds.

Outputs:
    - a results CSV (one row per model x representation)
    - figures: pca_explained_variance.png and pca_lda_comparison.png

Run directly with `python src/evaluation/pca_lda_comparison.py`
or through `main.py`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.classification.data import get_split

OUTPUT_CSV = PROJECT_ROOT / "outputs" / "classification_pca_lda_comparison.csv"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures" / "classification"
HANDOFF_PATH = PROJECT_ROOT / "outputs" / "classification_member1_handoff.json"
PCA_VARIANCE = 0.90
RANDOM_STATE = 42


def _best_val_threshold(y_val: pd.Series, probs: np.ndarray) -> float:
    grid = np.linspace(0.15, 0.85, 71)
    best_t, best_f1 = 0.5, -1.0
    for t in grid:
        score = f1_score(y_val, (probs >= t).astype(int), zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_t = float(t)
    return best_t


def _eval_split(y_true: pd.Series, probs: np.ndarray, threshold: float) -> Dict[str, float]:
    preds = (probs >= threshold).astype(int)
    return {
        "Accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "Precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "F1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "ROC_AUC": round(float(roc_auc_score(y_true, probs)), 4),
        "PR_AUC": round(float(average_precision_score(y_true, probs)), 4),
    }


def _plot_pca_variance(X_train: pd.DataFrame, n_retained: int, output_path: Path) -> Dict[str, Any]:
    scaled = StandardScaler().fit_transform(X_train)
    full_pca = PCA(random_state=RANDOM_STATE).fit(scaled)
    evr = full_pca.explained_variance_ratio_
    cum_evr = np.cumsum(evr)
    k_axis = np.arange(1, len(evr) + 1)

    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.bar(k_axis, evr * 100.0, color="#4C78A8", alpha=0.72, label="Individual Variance (%)")
    ax1.set_xlabel("Principal Component", fontsize=11)
    ax1.set_ylabel("Individual Explained Variance (%)", color="#4C78A8")
    ax1.tick_params(axis="y", labelcolor="#4C78A8")

    ax2 = ax1.twinx()
    ax2.plot(k_axis, cum_evr * 100.0, color="#E45756", linewidth=2.0, label="Cumulative Variance (%)")
    ax2.axhline(PCA_VARIANCE * 100.0, color="#2E8B57", linestyle="--", linewidth=1.4, label="90% Threshold")
    ax2.axvline(
        n_retained,
        color="#222222",
        linestyle=":",
        linewidth=1.5,
        label=f"Retained PCs = {n_retained} ({cum_evr[n_retained - 1] * 100:.1f}%)",
    )
    ax2.set_ylabel("Cumulative Explained Variance (%)", color="#E45756")
    ax2.tick_params(axis="y", labelcolor="#E45756")
    ax2.set_ylim(0, 105)

    l1, lab1 = ax1.get_legend_handles_labels()
    l2, lab2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lab1 + lab2, loc="center right", fontsize=9)
    ax1.set_title("Classification PCA Explained Variance (Fitted on Training Split Only)", fontsize=12, fontweight="bold")
    ax1.grid(True, axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)

    return {
        "n_original_features": int(X_train.shape[1]),
        "n_pca_components": int(n_retained),
        "pca_cumulative_variance": round(float(cum_evr[n_retained - 1]), 4),
    }


def _plot_comparison(df: pd.DataFrame, output_path: Path) -> None:
    models = list(dict.fromkeys(df["Model"].tolist()))
    reps = ["Original", "PCA", "LDA"]
    x = np.arange(len(models))
    width = 0.25
    colors = {"Original": "#2E86AB", "PCA": "#F18F01", "LDA": "#2B9348"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    for i, rep in enumerate(reps):
        sub = df[df["Representation"] == rep].set_index("Model").reindex(models)
        offset = (i - 1) * width
        b1 = ax1.bar(x + offset, sub["Test_F1"], width, label=rep, color=colors[rep])
        b2 = ax2.bar(x + offset, sub["Test_ROC_AUC"], width, label=rep, color=colors[rep])
        for bar in b1:
            h = bar.get_height()
            ax1.annotate(f"{h:.3f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                         xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5)
        for bar in b2:
            h = bar.get_height()
            ax2.annotate(f"{h:.3f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                         xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5)

    ax1.set_title("Classification Test F1: Original vs. PCA vs. LDA", fontsize=11.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(models)
    ax1.set_ylabel("Test F1 Score")
    ax1.set_ylim(0, 1.0)
    ax1.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax1.legend()

    ax2.set_title("Classification Test ROC-AUC: Original vs. PCA vs. LDA", fontsize=11.5, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(models)
    ax2.set_ylabel("Test ROC-AUC")
    ax2.set_ylim(0, 1.15)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="upper left")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def run_pca_lda_comparison() -> pd.DataFrame:
    """Run Original vs. PCA vs. LDA experiments for Classification (Section 9)."""
    split = get_split(include_country=True)
    X_tr, y_tr = split.X_train, split.y_train
    X_va, y_va = split.X_validation, split.y_validation
    X_te, y_te = split.X_test, split.y_test

    # Match Ahmed's documented Logistic Regression setup from handoff JSON
    lr_params = {"C": 30.0, "class_weight": "balanced", "max_iter": 2000, "random_state": RANDOM_STATE}
    if HANDOFF_PATH.exists():
        handoff = json.loads(HANDOFF_PATH.read_text(encoding="utf-8"))
        lr_params.update(handoff.get("logistic_regression_setup", {}).get("params", {}))

    # Determine retained PCA components on train split for reporting + scree plot
    pca_probe = Pipeline([("scaler", StandardScaler()), ("pca", PCA(n_components=PCA_VARIANCE, random_state=RANDOM_STATE))])
    pca_probe.fit(X_tr)
    n_pca = int(pca_probe.named_steps["pca"].n_components_)
    pca_var = float(pca_probe.named_steps["pca"].explained_variance_ratio_.sum())
    _plot_pca_variance(X_tr, n_pca, FIG_DIR / "pca_explained_variance.png")

    model_builders = {
        "LogisticRegression (Tuned)": lambda: LogisticRegression(**lr_params),
        "HistGradientBoosting (Tuned)": lambda: HistGradientBoostingClassifier(
            l2_regularization=0.1,
            learning_rate=0.15,
            max_iter=100,
            max_leaf_nodes=63,
            min_samples_leaf=10,
            random_state=RANDOM_STATE,
        ),
    }

    rep_steps = {
        "Original": [],
        "PCA": [("pca", PCA(n_components=PCA_VARIANCE, random_state=RANDOM_STATE))],
        "LDA": [("lda", LinearDiscriminantAnalysis(n_components=1))],
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows: List[Dict[str, Any]] = []

    print("=" * 76)
    print(f"CSE382 Section 9: Classification Original vs. PCA ({n_pca} PCs, {pca_var * 100:.1f}% var) vs. LDA (1 LD)")
    print("=" * 76)

    for model_name, make_clf in model_builders.items():
        for rep_name, dim_steps in rep_steps.items():
            pipe = Pipeline([("scaler", StandardScaler()), *dim_steps, ("clf", make_clf())])
            cv_res = cross_validate(pipe, X_tr, y_tr, cv=cv, scoring="f1", n_jobs=1)

            t0 = time.perf_counter()
            pipe.fit(X_tr, y_tr)
            fit_sec = time.perf_counter() - t0

            val_probs = pipe.predict_proba(X_va)[:, 1]
            threshold = _best_val_threshold(y_va, val_probs)
            val_m = _eval_split(y_va, val_probs, threshold)

            test_probs = pipe.predict_proba(X_te)[:, 1]
            test_m = _eval_split(y_te, test_probs, threshold)

            n_feats = int(X_tr.shape[1]) if rep_name == "Original" else (n_pca if rep_name == "PCA" else 1)
            row = {
                "Model": model_name,
                "Representation": rep_name,
                "FeatureCount": n_feats,
                "CV_F1_Mean": round(float(np.mean(cv_res["test_score"])), 4),
                "CV_F1_Std": round(float(np.std(cv_res["test_score"])), 4),
                "DecisionThreshold": round(threshold, 4),
                "Val_Accuracy": val_m["Accuracy"],
                "Val_F1": val_m["F1"],
                "Val_ROC_AUC": val_m["ROC_AUC"],
                "Val_PR_AUC": val_m["PR_AUC"],
                "Test_Accuracy": test_m["Accuracy"],
                "Test_Precision": test_m["Precision"],
                "Test_Recall": test_m["Recall"],
                "Test_F1": test_m["F1"],
                "Test_ROC_AUC": test_m["ROC_AUC"],
                "Test_PR_AUC": test_m["PR_AUC"],
                "FitTimeSec": round(fit_sec, 3),
            }
            rows.append(row)
            print(
                f"  {model_name:28s} | {rep_name:8s} ({n_feats:2d} dims) | "
                f"CV F1={row['CV_F1_Mean']:.4f} | Val F1={row['Val_F1']:.4f} | "
                f"Test F1={row['Test_F1']:.4f} | Test ROC-AUC={row['Test_ROC_AUC']:.4f} | {fit_sec:.2f}s"
            )

    df = pd.DataFrame(rows)
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)
    _plot_comparison(df, FIG_DIR / "pca_lda_comparison.png")
    print(f"\nSaved: {OUTPUT_CSV}")
    print(f"Saved: {FIG_DIR / 'pca_explained_variance.png'}")
    print(f"Saved: {FIG_DIR / 'pca_lda_comparison.png'}")
    return df


if __name__ == "__main__":
    run_pca_lda_comparison()
