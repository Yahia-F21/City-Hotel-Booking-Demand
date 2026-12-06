

import os
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REGRESSION_DATA_DIR = Path(__file__).resolve().parent / "Regression data"
<<<<<<< Updated upstream
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "regression_baseline_results.csv"
=======
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
OUTPUT_PATH = OUTPUT_DIR / "regression_results.csv"
>>>>>>> Stashed changes
RANDOM_STATE = 42
TARGET = "ADR"
CV_FOLDS = 5
TUNING_SUBSAMPLE = 15000
POST_BOOKING_FEATURES = (
    "IsCanceled",
    "ReservationStatus",
    "ReservationStatusDate",
    "AssignedRoomType",
    "BookingChanges",
)


def load_features(path: Path) -> pd.DataFrame:
    features = pd.read_csv(path)
    if features.empty:
        raise ValueError(f"Feature file contains no rows: {path}")

    leaked_features = [name for name in POST_BOOKING_FEATURES if name in features.columns]
    if leaked_features:
        features = features.drop(columns=leaked_features)

    non_numeric = features.select_dtypes(exclude="number").columns.tolist()
    if non_numeric:
        raise ValueError(f"Features must be numeric; found: {non_numeric}")
    if not np.isfinite(features.to_numpy()).all():
        raise ValueError(f"Features contain missing or non-finite values: {path}")
    return features


def load_target(path: Path) -> pd.Series:
    target_data = pd.read_csv(path)
    if list(target_data.columns) != [TARGET]:
        raise ValueError(
            f"Expected a single {TARGET!r} target column in {path}; "
            f"found {target_data.columns.tolist()}"
        )
    target = target_data[TARGET]
    if target.empty or not np.isfinite(target.to_numpy()).all():
        raise ValueError(f"Target contains no rows or non-finite values: {path}")
    return target

def metric_row(
    model_name: str,
    configuration: str,
    cv_mae_mean: float,
    cv_mae_std: float,
    y_validation: pd.Series,
    predictions_validation: np.ndarray,
    best_params: dict,
    training_time: float,
) -> dict:
    return {
        "Model": model_name,
        "Configuration": configuration,
        "Target": TARGET,
        "PredictionTime": "At booking creation",
        "CVFold": CV_FOLDS,
        "CVMAE_mean": cv_mae_mean,
        "CVMAE_std": cv_mae_std,
        "ValidationMAE": mean_absolute_error(y_validation, predictions_validation),
        "ValidationRMSE": np.sqrt(mean_squared_error(y_validation, predictions_validation)),
        "ValidationR2": r2_score(y_validation, predictions_validation),
        "BestParams": str(best_params),
        "TrainingTimeSeconds": training_time,
    }


def save_comparison_plot(results: pd.DataFrame) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    plot = results.pivot(index="Model", columns="Configuration", values="ValidationMAE")
    ax = plot.plot(kind="bar", figsize=(9, 5))
    ax.set_title("Regression baseline vs tuned validation MAE")
    ax.set_xlabel("Model")
    ax.set_ylabel("Validation MAE")
    ax.grid(axis="y", alpha=0.25)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "regression_model_comparison.png", dpi=150)
    plt.close()


def save_diagnostic_plots(model_name: str, y_test: pd.Series, predictions: np.ndarray) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    residuals = y_test.to_numpy() - predictions

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_test, predictions, alpha=0.25, s=10)
    limits = [min(y_test.min(), predictions.min()), max(y_test.max(), predictions.max())]
    ax.plot(limits, limits, "r--")
    ax.set_title(f"{model_name}: predicted vs actual")
    ax.set_xlabel("Actual ADR")
    ax.set_ylabel("Predicted ADR")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "regression_predicted_vs_actual.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(predictions, residuals, alpha=0.25, s=10)
    ax.axhline(0, color="red", linestyle="--")
    ax.set_title(f"{model_name}: residual plot")
    ax.set_xlabel("Predicted ADR")
    ax.set_ylabel("Residual (actual - predicted)")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "regression_residuals.png", dpi=150)
    plt.close(fig)


def main() -> None:
    X_train = load_features(REGRESSION_DATA_DIR / "Regression train data.csv")
    X_validation = load_features(REGRESSION_DATA_DIR / "Regression validation data.csv")
    X_test = load_features(REGRESSION_DATA_DIR / "Regression test data.csv")
    y_train = load_target(REGRESSION_DATA_DIR / "Regression train result.csv")
    y_validation = load_target(REGRESSION_DATA_DIR / "Regression validation result.csv")
    y_test = load_target(REGRESSION_DATA_DIR / "Regression test result.csv")

    split_sets = (
        (X_train, y_train),
        (X_validation, y_validation),
        (X_test, y_test),
    )
    for X, y in split_sets:
        if len(X) != len(y):
            raise ValueError("Feature and target row counts do not match.")
    if list(X_train.columns) != list(X_validation.columns) or list(X_train.columns) != list(X_test.columns):
        raise ValueError("Training, validation, and test feature columns do not match.")

    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    models = {
        "Ridge": (
            Ridge(),
            {"alpha": [0.01, 0.1, 1.0, 10.0, 100.0]},
        ),
        "KNN": (
            KNeighborsRegressor(),
            {"n_neighbors": [3, 5, 9, 15, 25], "weights": ["uniform", "distance"], "p": [1, 2]},
        ),
        "RandomForest": (
            RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=1),
            {
                "n_estimators": [100, 200],
                "max_depth": [10, 20, None],
                "min_samples_leaf": [1, 3, 5],
                "max_features": ["sqrt", 0.7],
            },
        ),
    }

    validation_results = []
    fitted_models = {}

    for model_name, (baseline_model, search_space) in models.items():
        start = time.perf_counter()
        baseline_cv = cross_validate(
            baseline_model,
            X_train,
            y_train,
            cv=cv,
            scoring="neg_mean_absolute_error",
            n_jobs=1,
        )
        baseline_cv_mae = -baseline_cv["test_score"]
        baseline_model.fit(X_train, y_train)
        baseline_time = time.perf_counter() - start
        baseline_predictions = baseline_model.predict(X_validation)
        validation_results.append(
            metric_row(
                model_name,
                "Baseline",
                float(baseline_cv_mae.mean()),
                float(baseline_cv_mae.std()),
                y_validation,
                baseline_predictions,
                {},
                baseline_time,
            )
        )
        fitted_models[(model_name, "Baseline")] = baseline_model

        tune_count = min(TUNING_SUBSAMPLE, len(X_train))
        if tune_count < len(X_train):
            tune_index = np.random.default_rng(RANDOM_STATE).choice(
                len(X_train), size=tune_count, replace=False
            )
            X_tune = X_train.iloc[tune_index]
            y_tune = y_train.iloc[tune_index]
            tuning_note = f"CV tuning subsample: {tune_count} training rows"
        else:
            X_tune = X_train
            y_tune = y_train
            tuning_note = f"CV tuning on all {len(X_train)} training rows"

        print(f"{model_name}: {tuning_note}")
        search = GridSearchCV(
            baseline_model,
            param_grid=search_space,
            scoring="neg_mean_absolute_error",
            cv=cv,
            n_jobs=1,
            refit=True,
        )
        start = time.perf_counter()
        search.fit(X_tune, y_tune)
        tune_time = time.perf_counter() - start

        tuned_model = search.best_estimator_
        tuned_model.fit(X_train, y_train)
        tuned_predictions = tuned_model.predict(X_validation)
        tuned_full_cv = cross_validate(
            tuned_model,
            X_train,
            y_train,
            cv=cv,
            scoring="neg_mean_absolute_error",
            n_jobs=1,
        )
        tuned_full_cv_mae = -tuned_full_cv["test_score"]
        tuned_cv_mae = tuned_full_cv_mae.mean()
        tuned_cv_std = tuned_full_cv_mae.std()
        validation_results.append(
            metric_row(
                model_name,
                "Tuned",
                float(tuned_cv_mae),
                float(tuned_cv_std),
                y_validation,
                tuned_predictions,
                search.best_params_,
                tune_time,
            )
        )
        fitted_models[(model_name, "Tuned")] = tuned_model

    results = pd.DataFrame(validation_results)
    results["TrainingSamples"] = len(X_train)
    results["TestSamples"] = len(X_test)
    results["FeatureCount"] = X_train.shape[1]
    results["ExcludedFeatures"] = ", ".join(POST_BOOKING_FEATURES)
    results["TestMAE"] = np.nan
    results["TestRMSE"] = np.nan
    results["TestR2"] = np.nan

    candidate_rows = results[results["Configuration"] == "Tuned"].copy()
    candidate_rows = candidate_rows.sort_values(
        ["CVMAE_mean", "TrainingTimeSeconds"],
        ascending=[True, True],
    )
    selected_name = candidate_rows.iloc[0]["Model"]

    print("\nValidation and cross-validation comparison:")
    print(results.drop(columns=["TestMAE", "TestRMSE", "TestR2"]).to_string(index=False))

    # The test set is evaluated once after model selection.
    test_metrics = {}
    for model_name in models:
        for configuration in ("Baseline", "Tuned"):
            key = (model_name, configuration)
            model = fitted_models[key]
            predictions = model.predict(X_test)
            metrics = {
                "TestMAE": mean_absolute_error(y_test, predictions),
                "TestRMSE": np.sqrt(mean_squared_error(y_test, predictions)),
                "TestR2": r2_score(y_test, predictions),
            }
            test_metrics[key] = metrics
            mask = (results["Model"] == model_name) & (results["Configuration"] == configuration)
            results.loc[mask, ["TestMAE", "TestRMSE", "TestR2"]] = [
                metrics["TestMAE"],
                metrics["TestRMSE"],
                metrics["TestR2"],
            ]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_PATH, index=False)
    save_comparison_plot(results)

    winner = fitted_models[(selected_name, "Tuned")]
    winner_pipeline = Pipeline(
        [
            ("model_input", "passthrough"),
            ("model", winner),
        ]
    )
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    artifact_path = ARTIFACT_DIR / "regression_best.joblib"
    joblib.dump(
        {
            "pipeline": winner_pipeline,
            "model_name": selected_name,
            "feature_columns": X_train.columns.tolist(),
            "prediction_time": "At booking creation",
            "target": TARGET,
            "selection_metric": "Lowest 5-fold CV MAE; tie broken by training time",
            "test_metrics": test_metrics[(selected_name, "Tuned")],
        },
        artifact_path,
    )

    winner_predictions = winner.predict(X_test)
    save_diagnostic_plots(selected_name, y_test, winner_predictions)

    print(f"\nSelected model: {selected_name}")
    print(
        pd.DataFrame([test_metrics[(selected_name, "Tuned")]], index=[selected_name])
        .to_string()
    )
    print(f"Results saved to: {OUTPUT_PATH}")
    print(f"Winner artifact saved to: {artifact_path}")


if __name__ == "__main__":
    main()
