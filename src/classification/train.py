"""Compare booking-cancellation classifiers on the prepared original split.

The available 70/15/15 original split is used as a temporary Member 4 input.
CV and tuning use training rows only, while validation rows are reserved for
threshold selection. The test partition is intentionally not read here.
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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLASSIFICATION_DATA_DIR = (
    PROJECT_ROOT
    / "src"
    / "data"
    / "output data"
    / "Classification data"
    / "original data"
)
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures" / "classification"
RESULTS_PATH = OUTPUT_DIR / "classification_results.csv"
FEATURE_AUDIT_PATH = OUTPUT_DIR / "classification_feature_audit.csv"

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


def _read_splits() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Load the available training and validation partitions."""
    train_features_path = (
        CLASSIFICATION_DATA_DIR / "Classification train data original.csv"
    )
    train_target_path = (
        CLASSIFICATION_DATA_DIR / "Classification train result original.csv"
    )
    validation_features_path = (
        CLASSIFICATION_DATA_DIR / "Classification validation data original.csv"
    )
    validation_target_path = (
        CLASSIFICATION_DATA_DIR / "Classification validation result original.csv"
    )
    paths = (
        train_features_path,
        train_target_path,
        validation_features_path,
        validation_target_path,
    )
    if not all(path.is_file() for path in paths):
        raise FileNotFoundError(
            "The temporary original classification split is incomplete; "
            f"expected files in {CLASSIFICATION_DATA_DIR}."
        )

    X_train = pd.read_csv(train_features_path)
    y_train = pd.read_csv(train_target_path)
    X_validation = pd.read_csv(validation_features_path)
    y_validation = pd.read_csv(validation_target_path)

    for frame, name in (
        (X_train, "training features"),
        (X_validation, "validation features"),
        (y_train, "training target"),
        (y_validation, "validation target"),
    ):
        if frame.empty:
            raise ValueError(f"Expected non-empty {name}.")
    if list(y_train.columns) != [TARGET] or list(y_validation.columns) != [TARGET]:
        raise ValueError("Expected a single IsCanceled target column in both targets.")
    if len(X_train) != len(y_train) or len(X_validation) != len(y_validation):
        raise ValueError("Feature and target row counts do not match.")
    if list(X_train.columns) != list(X_validation.columns):
        raise ValueError("Training and validation feature columns do not match.")

    for X, name in ((X_train, "training"), (X_validation, "validation")):
        non_numeric = X.select_dtypes(exclude="number").columns.tolist()
        if non_numeric:
            raise ValueError(f"{name} features must be numeric; found: {non_numeric}")
        if not np.isfinite(X.to_numpy()).all():
            raise ValueError(f"{name} features contain missing or non-finite values.")

    y_train = y_train[TARGET]
    y_validation = y_validation[TARGET]
    for y, name in ((y_train, "training"), (y_validation, "validation")):
        if set(y.unique()) != {0, 1}:
            raise ValueError(
                f"Expected binary target values 0 and 1 in {name}; "
                f"found {sorted(y.unique())}."
            )
    return X_train, y_train.astype(int), X_validation, y_validation.astype(int)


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


def _run_country_ablation(
    selected: dict[str, Any],
    X_fit: pd.DataFrame,
    y_fit: pd.Series,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
    cv: StratifiedKFold,
) -> dict[str, Any] | None:
    country_columns = [column for column in X_fit if column.startswith("Country_")]
    if not country_columns:
        print("Country ablation skipped: no Country_* columns found.")
        return None

    X_fit_without_country = X_fit.drop(columns=country_columns)
    X_validation_without_country = X_validation.drop(columns=country_columns)
    estimator = selected["_estimator"]
    start = time.perf_counter()
    cv_result = cross_validate(
        estimator,
        X_fit_without_country,
        y_fit,
        scoring=PRIMARY_METRIC,
        cv=cv,
        n_jobs=SEARCH_JOBS,
        return_train_score=False,
    )
    cv_wall_time = time.perf_counter() - start
    return _fit_evaluate_configuration(
        name=selected["Model"],
        configuration="country_excluded_ablation",
        estimator=estimator,
        X_fit=X_fit_without_country,
        y_fit=y_fit,
        X_validation=X_validation_without_country,
        y_validation=y_validation,
        cv=cv,
        cv_mean=float(np.mean(cv_result["test_score"])),
        cv_std=float(np.std(cv_result["test_score"], ddof=1)),
        cv_wall_time=cv_wall_time,
        mean_fold_fit_time=float(np.mean(cv_result["fit_time"])),
        best_params=json.loads(selected["BestParams"]),
        selected_for_primary_comparison=False,
    )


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


def main() -> None:
    X_fit, y_fit, X_validation, y_validation = _read_splits()
    feature_audit = _feature_audit(X_fit)
    cv = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    rows = _run_model_comparisons(X_fit, y_fit, X_validation, y_validation, cv)
    selected = max(
        rows,
        key=lambda row: (row["CVF1Mean"], -row["CVF1Std"], -row["CVWallTimeSeconds"]),
    )
    ablation = _run_country_ablation(
        selected, X_fit, y_fit, X_validation, y_validation, cv
    )
    if ablation is not None:
        rows.append(ablation)

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    _save_confusion_matrices(rows, y_validation)
    _save_curves(rows, y_validation)

    report_rows = [{key: value for key, value in row.items() if not key.startswith("_")} for row in rows]
    results = pd.DataFrame(report_rows)
    results.insert(0, "EvaluationSplit", "validation")
    results.insert(1, "DataSource", "preprocessed_original_70_15_15_split")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_PATH, index=False)
    feature_audit.to_csv(FEATURE_AUDIT_PATH, index=False)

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
    if ablation is not None:
        print(
            "\nCountry ablation for selected configuration: "
            f"CV F1 {selected['CVF1Mean']:.4f} -> {ablation['CVF1Mean']:.4f}; "
            f"validation F1 {selected['ValidationF1']:.4f} -> "
            f"{ablation['ValidationF1']:.4f}."
        )
    print(f"\nResults: {RESULTS_PATH}")
    print(f"Feature audit: {FEATURE_AUDIT_PATH}")
    print(f"Validation figures: {FIGURE_DIR}")
    print(
        "Not performed: official test evaluation, final artifact save, raw-booking "
        "error analysis, and shared-pipeline integration."
    )


if __name__ == "__main__":
    main()
