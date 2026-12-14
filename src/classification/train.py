"""Compare booking-cancellation classifiers on the classification-local split.

The classification-local get_split() uses the fixed 70/15/15 split. CV and
tuning use training rows only, while validation rows are reserved for threshold
selection. The test partition is intentionally not used by this experiment.
"""

import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import joblib
if __package__:
    from .data import get_split
else:
    from data import get_split
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_validate,
)
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures" / "classification"
RESULTS_PATH = OUTPUT_DIR / "classification_results.csv"
FEATURE_AUDIT_PATH = OUTPUT_DIR / "classification_feature_audit.csv"
ERROR_ANALYSIS_PATH = OUTPUT_DIR / "classification_error_analysis.csv"
ARTIFACT_PATH = PROJECT_ROOT / "artifacts" / "classification_best.joblib"

RANDOM_STATE = 42
TARGET = "IsCanceled"
PRIMARY_METRIC = "f1"
CV_SPLITS = 5
SEARCH_ITERATIONS = 12
SEARCH_JOBS = 2

FORBIDDEN_FEATURES = (
    "ReservationStatus",
    "ReservationStatusDate",
    "AssignedRoomType",
    "RoomChanged",
    "BookingChanges",
    "DaysInWaitingList",
)


def _feature_audit(X: pd.DataFrame) -> pd.DataFrame:
    """Record the booking-time feature decision for the current prepared matrix."""
    columns = set(X.columns)
    rows = []

    for feature in FORBIDDEN_FEATURES:
        present = feature in columns
        rows.append(
            {
                "Feature": feature,
                "Status": "Excluded" if not present else "Present",
                "Decision": (
                    "Not present in the prepared classification matrix."
                    if not present
                    else "Remove before training: post-booking or outcome-revealing."
                ),
            }
        )

    for feature in ("ADR", "EstTotalPrice"):
        rows.append(
            {
                "Feature": feature,
                "Status": "Included" if feature in columns else "Missing",
                "Decision": (
                    "Assumed quoted at booking creation; verify against source semantics."
                    if feature in columns
                    else "Required booking-time price feature is missing."
                ),
            }
        )

    country_columns = [column for column in X if column.startswith("Country_")]
    rows.append(
        {
            "Feature": "Country",
            "Status": "Included" if country_columns else "Missing",
            "Decision": (
                "Indirect-leakage risk: may be completed at check-in; "
                "the with/without comparison is reported."
                if country_columns
                else "No Country features are present."
            ),
        }
    )
    return pd.DataFrame(rows)


def _model_specs() -> dict[str, dict[str, Any]]:
    """Return baseline estimators and compact randomized-search spaces."""
    return {
        "logistic_regression": {
            "estimator": Pipeline(
                [
                    ("scale", StandardScaler()),
                    ("model", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
                ]
            ),
            "params": {
                "model__C": [0.01, 0.1, 1.0, 10.0, 30.0, 100.0],
                "model__class_weight": [None, "balanced"],
            },
        },
        "random_forest": {
            "estimator": RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1),
            "params": {
                "n_estimators": [100, 200, 300],
                "max_depth": [None, 10, 20, 30],
                "min_samples_leaf": [1, 2, 4, 8],
                "max_features": ["sqrt", 0.5, 0.8],
                "class_weight": [None, "balanced", "balanced_subsample"],
            },
        },
        "hist_gradient_boosting": {
            "estimator": HistGradientBoostingClassifier(random_state=RANDOM_STATE),
            "params": {
                "learning_rate": [0.03, 0.05, 0.1, 0.15],
                "max_iter": [100, 200, 300],
                "max_leaf_nodes": [15, 31, 63],
                "min_samples_leaf": [10, 20, 30],
                "l2_regularization": [0.0, 0.1, 0.5, 1.0],
            },
        },
    }


def _best_f1_threshold(y_true: pd.Series, probabilities: np.ndarray) -> float:
    """Choose the F1-maximizing threshold using validation predictions only."""
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if len(thresholds) == 0:
        return 0.5
    denominator = precision[:-1] + recall[:-1]
    f1_values = np.divide(
        2 * precision[:-1] * recall[:-1],
        denominator,
        out=np.zeros_like(denominator),
        where=denominator != 0,
    )
    return float(thresholds[int(np.argmax(f1_values))])


def _measure_validation(
    y_true: pd.Series,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, float | int]:
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "ValidationAccuracy": float(accuracy_score(y_true, predictions)),
        "ValidationPrecision": float(precision_score(y_true, predictions, zero_division=0)),
        "ValidationRecall": float(recall_score(y_true, predictions, zero_division=0)),
        "ValidationF1": float(f1_score(y_true, predictions, zero_division=0)),
        "ValidationROCAUC": float(roc_auc_score(y_true, probabilities)),
        "ValidationPRAUC": float(average_precision_score(y_true, probabilities)),
        "DecisionThreshold": float(threshold),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def _fit_evaluate_configuration(
    *,
    name: str,
    configuration: str,
    estimator: Any,
    X_fit: pd.DataFrame,
    y_fit: pd.Series,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
    cv: StratifiedKFold,
    cv_mean: float,
    cv_std: float,
    cv_wall_time: float,
    mean_fold_fit_time: float,
    best_params: dict[str, Any],
    selected_for_primary_comparison: bool = True,
) -> dict[str, Any]:
    fit_start = time.perf_counter()
    estimator.fit(X_fit, y_fit)
    validation_fit_time = time.perf_counter() - fit_start
    probabilities = estimator.predict_proba(X_validation)[:, 1]
    threshold = _best_f1_threshold(y_validation, probabilities)
    metrics = _measure_validation(y_validation, probabilities, threshold)

    return {
        "Model": name,
        "Configuration": configuration,
        "PrimaryMetric": PRIMARY_METRIC,
        "CVF1Mean": cv_mean,
        "CVF1Std": cv_std,
        "CVWallTimeSeconds": cv_wall_time,
        "MeanFoldFitTimeSeconds": mean_fold_fit_time,
        "ValidationFitTimeSeconds": validation_fit_time,
        "BestParams": json.dumps(best_params, sort_keys=True, default=str),
        "SelectedForPrimaryComparison": selected_for_primary_comparison,
        **metrics,
        "_estimator": estimator,
        "_probabilities": probabilities,
    }


def _run_model_comparisons(
    X_fit: pd.DataFrame,
    y_fit: pd.Series,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
    cv: StratifiedKFold,
) -> list[dict[str, Any]]:
    rows = []
    for model_name, spec in _model_specs().items():
        baseline = spec["estimator"]
        start = time.perf_counter()
        baseline_cv = cross_validate(
            baseline,
            X_fit,
            y_fit,
            scoring=PRIMARY_METRIC,
            cv=cv,
            n_jobs=SEARCH_JOBS,
            return_train_score=False,
        )
        baseline_wall_time = time.perf_counter() - start
        rows.append(
            _fit_evaluate_configuration(
                name=model_name,
                configuration="baseline",
                estimator=baseline,
                X_fit=X_fit,
                y_fit=y_fit,
                X_validation=X_validation,
                y_validation=y_validation,
                cv=cv,
                cv_mean=float(np.mean(baseline_cv["test_score"])),
                cv_std=float(np.std(baseline_cv["test_score"], ddof=1)),
                cv_wall_time=baseline_wall_time,
                mean_fold_fit_time=float(np.mean(baseline_cv["fit_time"])),
                best_params={},
            )
        )

        search = RandomizedSearchCV(
            estimator=spec["estimator"],
            param_distributions=spec["params"],
            n_iter=SEARCH_ITERATIONS,
            scoring=PRIMARY_METRIC,
            cv=cv,
            refit=True,
            random_state=RANDOM_STATE,
            n_jobs=SEARCH_JOBS,
            pre_dispatch=SEARCH_JOBS,
            return_train_score=False,
            error_score="raise",
        )
        start = time.perf_counter()
        search.fit(X_fit, y_fit)
        search_wall_time = time.perf_counter() - start
        best_index = search.best_index_
        rows.append(
            _fit_evaluate_configuration(
                name=model_name,
                configuration="tuned",
                estimator=search.best_estimator_,
                X_fit=X_fit,
                y_fit=y_fit,
                X_validation=X_validation,
                y_validation=y_validation,
                cv=cv,
                cv_mean=float(search.cv_results_["mean_test_score"][best_index]),
                cv_std=float(search.cv_results_["std_test_score"][best_index]),
                cv_wall_time=search_wall_time,
                mean_fold_fit_time=float(search.cv_results_["mean_fit_time"][best_index]),
                best_params=search.best_params_,
            )
        )
        print(
            f"Completed {model_name}: baseline CV F1="
            f"{rows[-2]['CVF1Mean']:.4f}, tuned CV F1={rows[-1]['CVF1Mean']:.4f}"
        )
    return rows


def _run_tuned_country_excluded_random_forest(
    cv: StratifiedKFold,
) -> dict[str, Any]:
    """Tune Random Forest separately after removing all Country features."""
    split = get_split(include_country=False)
    spec = _model_specs()["random_forest"]
    search = RandomizedSearchCV(
        estimator=spec["estimator"],
        param_distributions=spec["params"],
        n_iter=SEARCH_ITERATIONS,
        scoring=PRIMARY_METRIC,
        cv=cv,
        refit=True,
        random_state=RANDOM_STATE,
        n_jobs=SEARCH_JOBS,
        pre_dispatch=SEARCH_JOBS,
        return_train_score=False,
        error_score="raise",
    )

    start = time.perf_counter()
    search.fit(split.X_train, split.y_train)
    search_wall_time = time.perf_counter() - start
    best_index = search.best_index_
    row = _fit_evaluate_configuration(
        name="random_forest",
        configuration="tuned_country_excluded",
        estimator=search.best_estimator_,
        X_fit=split.X_train,
        y_fit=split.y_train,
        X_validation=split.X_validation,
        y_validation=split.y_validation,
        cv=cv,
        cv_mean=float(search.cv_results_["mean_test_score"][best_index]),
        cv_std=float(search.cv_results_["std_test_score"][best_index]),
        cv_wall_time=search_wall_time,
        mean_fold_fit_time=float(search.cv_results_["mean_fit_time"][best_index]),
        best_params=search.best_params_,
        selected_for_primary_comparison=True,
    )
    row["_include_country"] = False
    row["_test_split"] = split
    return row


def _save_confusion_matrices(rows: list[dict[str, Any]], y_validation: pd.Series) -> None:
    columns = 4
    fig, axes = plt.subplots(2, columns, figsize=(18, 9))
    for ax, row in zip(axes.flat, rows):
        predictions = (row["_probabilities"] >= row["DecisionThreshold"]).astype(int)
        matrix = confusion_matrix(y_validation, predictions, labels=[0, 1])
        image = ax.imshow(matrix, cmap="Blues")
        ax.set_title(
            f"{row['Model']} — {row['Configuration']}\n"
            f"F1={row['ValidationF1']:.3f}, threshold={row['DecisionThreshold']:.2f}"
        )
        ax.set_xticks([0, 1], labels=["Not canceled", "Canceled"])
        ax.set_yticks([0, 1], labels=["Not canceled", "Canceled"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(matrix[i, j]), ha="center", va="center")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    for ax in axes.ravel()[len(rows) :]:
        ax.set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "confusion_matrices_validation.png", dpi=180)
    plt.close(fig)


def _save_test_confusion_matrix(
    y_test: pd.Series,
    predictions: np.ndarray,
) -> None:
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_title("Final test confusion matrix")
    ax.set_xticks([0, 1], labels=["Not canceled", "Canceled"])
    ax.set_yticks([0, 1], labels=["Not canceled", "Canceled"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "confusion_matrix_test.png", dpi=180)
    plt.close(fig)


def _save_curves(rows: list[dict[str, Any]], y_validation: pd.Series) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    for row in rows:
        fpr, tpr, _ = roc_curve(y_validation, row["_probabilities"])
        ax.plot(fpr, tpr, label=f"{row['Model']} {row['Configuration']} (AUC {row['ValidationROCAUC']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set(title="Validation ROC curves", xlabel="False positive rate", ylabel="True positive rate")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "roc_curves_validation.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    for row in rows:
        precision, recall, _ = precision_recall_curve(y_validation, row["_probabilities"])
        ax.plot(recall, precision, label=f"{row['Model']} {row['Configuration']} (AP {row['ValidationPRAUC']:.3f})")
    ax.axhline(float(y_validation.mean()), color="k", linestyle="--", linewidth=1, label="Positive prevalence")
    ax.set(title="Validation precision-recall curves", xlabel="Recall", ylabel="Precision")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "pr_curves_validation.png", dpi=180)
    plt.close(fig)


def _save_test_curves(
    y_test: pd.Series,
    probabilities: np.ndarray,
    model_name: str,
) -> None:
    fpr, tpr, _ = roc_curve(y_test, probabilities)
    roc_auc = roc_auc_score(y_test, probabilities)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, label=f"{model_name} (AUC {roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set(title="Final test ROC curve", xlabel="False positive rate", ylabel="True positive rate")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "roc_curve_test.png", dpi=180)
    plt.close(fig)

    precision, recall, _ = precision_recall_curve(y_test, probabilities)
    average_precision = average_precision_score(y_test, probabilities)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(recall, precision, label=f"{model_name} (AP {average_precision:.3f})")
    ax.axhline(float(y_test.mean()), color="k", linestyle="--", linewidth=1, label="Positive prevalence")
    ax.set(title="Final test precision-recall curve", xlabel="Recall", ylabel="Precision")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "pr_curve_test.png", dpi=180)
    plt.close(fig)


def _test_metrics(
    selected: dict[str, Any],
    y_test: pd.Series,
    probabilities: np.ndarray,
) -> dict[str, Any]:
    threshold = selected["DecisionThreshold"]
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()
    return {
        "EvaluationSplit": "test",
        "DataSource": "classification_local_get_split",
        "Model": selected["Model"],
        "Configuration": selected["Configuration"],
        "PrimaryMetric": PRIMARY_METRIC,
        "CVF1Mean": selected["CVF1Mean"],
        "CVF1Std": selected["CVF1Std"],
        "CVWallTimeSeconds": selected["CVWallTimeSeconds"],
        "MeanFoldFitTimeSeconds": selected["MeanFoldFitTimeSeconds"],
        "ValidationFitTimeSeconds": selected["ValidationFitTimeSeconds"],
        "BestParams": selected["BestParams"],
        "SelectedForPrimaryComparison": True,
        "ValidationAccuracy": selected["ValidationAccuracy"],
        "ValidationPrecision": selected["ValidationPrecision"],
        "ValidationRecall": selected["ValidationRecall"],
        "ValidationF1": selected["ValidationF1"],
        "ValidationROCAUC": selected["ValidationROCAUC"],
        "ValidationPRAUC": selected["ValidationPRAUC"],
        "DecisionThreshold": threshold,
        "TestAccuracy": float(accuracy_score(y_test, predictions)),
        "TestPrecision": float(precision_score(y_test, predictions, zero_division=0)),
        "TestRecall": float(recall_score(y_test, predictions, zero_division=0)),
        "TestF1": float(f1_score(y_test, predictions, zero_division=0)),
        "TestROCAUC": float(roc_auc_score(y_test, probabilities)),
        "TestPRAUC": float(average_precision_score(y_test, probabilities)),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def _save_error_analysis(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    predictions: np.ndarray,
) -> None:
    actual = y_test.to_numpy()
    false_negative = (actual == 1) & (predictions == 0)
    false_positive = (actual == 0) & (predictions == 1)
    rows = []
    for feature in X_test.columns:
        values = X_test[feature].to_numpy()
        rows.append(
            {
                "Feature": feature,
                "FalseNegativeMean": float(np.mean(values[false_negative]))
                if false_negative.any()
                else np.nan,
                "FalsePositiveMean": float(np.mean(values[false_positive]))
                if false_positive.any()
                else np.nan,
                "AllTestMean": float(np.mean(values)),
                "FalseNegativeCount": int(false_negative.sum()),
                "FalsePositiveCount": int(false_positive.sum()),
            }
        )
    pd.DataFrame(rows).to_csv(ERROR_ANALYSIS_PATH, index=False)


def main() -> None:
    split = get_split(include_country=True)
    X_fit = split.X_train
    y_fit = split.y_train
    X_validation = split.X_validation
    y_validation = split.y_validation
    feature_audit = _feature_audit(X_fit)
    cv = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    rows = _run_model_comparisons(X_fit, y_fit, X_validation, y_validation, cv)
    selected = max(
        rows,
        key=lambda row: (row["CVF1Mean"], -row["CVF1Std"], -row["CVWallTimeSeconds"]),
    )
    country_excluded = _run_tuned_country_excluded_random_forest(cv)
    rows.append(country_excluded)
    selected = max(
        rows,
        key=lambda row: (row["CVF1Mean"], -row["CVF1Std"], -row["CVWallTimeSeconds"]),
    )

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    _save_confusion_matrices(rows, y_validation)
    _save_curves(rows, y_validation)

    report_rows = [
        {key: value for key, value in row.items() if not key.startswith("_")}
        for row in rows
    ]
    results = pd.DataFrame(report_rows)
    results.insert(0, "EvaluationSplit", "validation")
    results.insert(1, "DataSource", "classification_local_get_split")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_PATH, index=False)
    feature_audit.to_csv(FEATURE_AUDIT_PATH, index=False)

    include_country = selected.get("_include_country", True)
    final_split = (
        split
        if include_country
        else country_excluded["_test_split"]
    )
    final_estimator = clone(selected["_estimator"])
    final_estimator.fit(
        pd.concat([final_split.X_train, final_split.X_validation]),
        pd.concat([final_split.y_train, final_split.y_validation]),
    )
    test_probabilities = final_estimator.predict_proba(final_split.X_test)[:, 1]
    test_predictions = (
        test_probabilities >= selected["DecisionThreshold"]
    ).astype(int)
    test_row = _test_metrics(selected, final_split.y_test, test_probabilities)
    results = pd.concat([results, pd.DataFrame([test_row])], ignore_index=True)
    results.to_csv(RESULTS_PATH, index=False)

    _save_test_confusion_matrix(final_split.y_test, test_predictions)
    _save_test_curves(
        final_split.y_test,
        test_probabilities,
        selected["Model"],
    )
    _save_error_analysis(
        final_split.X_test,
        final_split.y_test,
        test_predictions,
    )

    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": final_estimator,
            "threshold": float(selected["DecisionThreshold"]),
            "feature_columns": list(final_split.X_test.columns),
            "include_country": include_country,
            "model_name": selected["Model"],
            "configuration": selected["Configuration"],
            "target": TARGET,
        },
        ARTIFACT_PATH,
    )

    print("\nProvisional validation comparison (selection by mean 5-fold CV F1):")
    print(
        results[
            [
                "Model",
                "Configuration",
                "CVF1Mean",
                "CVF1Std",
                "ValidationF1",
                "ValidationPRAUC",
                "DecisionThreshold",
            ]
        ].to_string(index=False)
    )
    print(
        "\nCountry comparison: "
        f"full-country tuned CV F1={rows[3]['CVF1Mean']:.4f}; "
        f"no-country tuned CV F1={country_excluded['CVF1Mean']:.4f}."
    )
    print(
        "\nFinal test metrics:"
        f" accuracy={test_row['TestAccuracy']:.4f},"
        f" precision={test_row['TestPrecision']:.4f},"
        f" recall={test_row['TestRecall']:.4f},"
        f" F1={test_row['TestF1']:.4f},"
        f" ROC-AUC={test_row['TestROCAUC']:.4f},"
        f" PR-AUC={test_row['TestPRAUC']:.4f}."
    )
    print(f"\nResults: {RESULTS_PATH}")
    print(f"Feature audit: {FEATURE_AUDIT_PATH}")
    print(f"Error analysis: {ERROR_ANALYSIS_PATH}")
    print(f"Artifact: {ARTIFACT_PATH}")
    print(f"Validation figures: {FIGURE_DIR}")
    print("Shared-pipeline integration remains a Member 2 handoff.")


if __name__ == "__main__":
    main()
