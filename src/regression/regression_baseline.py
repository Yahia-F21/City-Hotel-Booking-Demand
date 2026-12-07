

import os
import time
import warnings
from pathlib import Path
#YAHIA
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", message="Found unknown categories")


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "src" / "data" / "H2.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
OUTPUT_PATH = OUTPUT_DIR / "regression_results.csv"
RANDOM_STATE = 42
TARGET = "ADR"
CV_FOLDS = 5
TUNING_SUBSAMPLE = 5000
NUMERIC_FEATURES = (
    "LeadTime",
    "ArrivalDateYear",
    "MonthSin",
    "MonthCos",
    "TotalNights",
    "TotalGuests",
    "HasKids",
    "IsRepeatedGuest",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
    "HasPrevCancellation",
    "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests",
    "HasAgent",
    "HasCompany",
)
CATEGORICAL_FEATURES = (
    "Meal",
    "MarketSegment",
    "DistributionChannel",
    "DepositType",
    "CustomerType",
    "ReservedRoomType",
    "Agent",
)
EXCLUDED_FEATURES = (
    "IsCanceled",
    "ReservationStatus",
    "ReservationStatusDate",
    "AssignedRoomType",
    "BookingChanges",
    "DaysInWaitingList",
    "Company",
    "Country",
    "RoomChanged",
    "EstTotalPrice",
    "ADR",
)
PREDICTION_POINT = "At booking creation"
FEATURE_POLICY = (
    "ArrivalDateYear is retained because the planned arrival date is known at booking "
    "creation. DaysInWaitingList accrues after booking creation, and Country may be "
    "recorded at check-in, so both are excluded. Post-booking outcomes, assigned room, "
    "booking changes, company identifiers, and ADR-derived values are also excluded."
)
TARGET_POLICY = (
    "ADR=0 rows are excluded as complimentary/free stays, outside the positive-rate "
    "prediction population."
)
DATA_POLICY = (
    "Exact duplicates, ADR values >= 1000, bookings with no guests, and bookings with "
    "zero nights are removed before the random 70/15/15 train/validation/test split."
)


def load_data(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    data = pd.read_csv(path)
    if data.empty:
        raise ValueError(f"Dataset contains no rows: {path}")
    required_columns = {
        TARGET,
        "ArrivalDateYear",
        "ArrivalDateMonth",
        "LeadTime",
        "StaysInWeekendNights",
        "StaysInWeekNights",
        "Adults",
        "Children",
        "Babies",
        "Meal",
        "MarketSegment",
        "DistributionChannel",
        "IsRepeatedGuest",
        "PreviousCancellations",
        "PreviousBookingsNotCanceled",
        "ReservedRoomType",
        "DepositType",
        "Agent",
        "Company",
        "CustomerType",
        "RequiredCarParkingSpaces",
        "TotalOfSpecialRequests",
    }
    missing_columns = sorted(required_columns.difference(data.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing required H2 columns: {missing_columns}")

    text_columns = data.select_dtypes(include=["object", "string"]).columns
    for column in text_columns:
        data[column] = data[column].str.strip()
    for column in ("Agent", "Company"):
        data[column] = data[column].replace("NULL", np.nan)

    data["Children"] = data["Children"].fillna(0)
    data["Agent"] = data["Agent"].fillna("none").astype(str)
    data = data.drop_duplicates()
    data = data[
        (data[TARGET] > 0)
        & (data[TARGET] < 1000)
        & ((data["Adults"] + data["Children"] + data["Babies"]) > 0)
        & ((data["StaysInWeekendNights"] + data["StaysInWeekNights"]) > 0)
    ].copy()
    if data.empty:
        raise ValueError("No eligible positive-ADR bookings remain after data cleaning.")

    months = {
        month: index
        for index, month in enumerate(
            (
                "January", "February", "March", "April", "May", "June",
                "July", "August", "September", "October", "November", "December",
            ),
            start=1,
        )
    }
    month_number = data["ArrivalDateMonth"].map(months)
    if month_number.isna().any():
        invalid_months = data.loc[month_number.isna(), "ArrivalDateMonth"].unique().tolist()
        raise ValueError(f"Unrecognized arrival month values: {invalid_months}")

    data["TotalNights"] = data["StaysInWeekendNights"] + data["StaysInWeekNights"]
    data["TotalGuests"] = data["Adults"] + data["Children"] + data["Babies"]
    data["HasKids"] = ((data["Children"] + data["Babies"]) > 0).astype(int)
    data["HasAgent"] = data["Agent"].ne("none").astype(int)
    data["HasCompany"] = data["Company"].notna().astype(int)
    data["HasPrevCancellation"] = (data["PreviousCancellations"] > 0).astype(int)
    data["MonthSin"] = np.sin(2 * np.pi * month_number / 12)
    data["MonthCos"] = np.cos(2 * np.pi * month_number / 12)
    for column in ("LeadTime", "PreviousCancellations", "PreviousBookingsNotCanceled"):
        data[column] = np.log1p(data[column])

    features = data.loc[:, NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    target = data[TARGET]
    return features, target


def make_pipeline(model) -> Pipeline:
    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=0.01,
                    drop="if_binary",
                ),
            ),
        ]
    )
    preprocessor = ColumnTransformer(
        [
            ("numeric", numeric_pipeline, list(NUMERIC_FEATURES)),
            ("categorical", categorical_pipeline, list(CATEGORICAL_FEATURES)),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline([("preprocessor", preprocessor), ("model", model)])

def metric_row(
    model_name: str,
    configuration: str,
    cv_mae_mean: float,
    cv_mae_std: float,
    y_validation: pd.Series,
    predictions_validation: np.ndarray,
    best_params: dict,
    search_space: dict,
    training_time: float,
) -> dict:
    return {
        "Model": model_name,
        "Configuration": configuration,
        "Target": TARGET,
        "PredictionTime": PREDICTION_POINT,
        "FeaturePolicy": FEATURE_POLICY,
        "TargetPolicy": TARGET_POLICY,
        "DataPolicy": DATA_POLICY,
        "CVFold": CV_FOLDS,
        "CVMAE_mean": cv_mae_mean,
        "CVMAE_std": cv_mae_std,
        "ValidationMAE": mean_absolute_error(y_validation, predictions_validation),
        "ValidationRMSE": np.sqrt(mean_squared_error(y_validation, predictions_validation)),
        "ValidationR2": r2_score(y_validation, predictions_validation),
        "BestParams": str(best_params),
        "SearchSpace": str(search_space),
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
    X, y = load_data(DATA_PATH)
    X_train, X_holdout, y_train, y_holdout = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=RANDOM_STATE,
    )
    X_validation, X_test, y_validation, y_test = train_test_split(
        X_holdout,
        y_holdout,
        test_size=0.50,
        random_state=RANDOM_STATE,
    )

    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    models = {
        "Ridge": (
            make_pipeline(Ridge()),
            {"model__alpha": [0.1, 1.0, 10.0, 100.0]},
        ),
        "KNN": (
            make_pipeline(KNeighborsRegressor()),
            {
                "model__n_neighbors": [3, 5, 9, 15, 25],
                "model__weights": ["uniform", "distance"],
                "model__p": [1, 2],
            },
        ),
        "RandomForest": (
            make_pipeline(RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=1)),
            {
                "model__n_estimators": [50, 100],
                "model__max_depth": [10, None],
                "model__min_samples_leaf": [1, 5],
                "model__max_features": ["sqrt", 0.7],
            },
        ),
    }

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

    validation_results = []
    fitted_models = {}

    reference_model = make_pipeline(LinearRegression())
    start = time.perf_counter()
    reference_cv = cross_validate(
        reference_model,
        X_tune,
        y_tune,
        cv=cv,
        scoring="neg_mean_absolute_error",
        n_jobs=1,
    )
    reference_model.fit(X_train, y_train)
    reference_time = time.perf_counter() - start
    reference_predictions = reference_model.predict(X_validation)
    validation_results.append(
        metric_row(
            "LinearRegression",
            "Reference",
            float(-reference_cv["test_score"].mean()),
            float(reference_cv["test_score"].std()),
            y_validation,
            reference_predictions,
            {},
            {},
            reference_time,
        )
    )
    fitted_models[("LinearRegression", "Reference")] = reference_model

    for model_name, (baseline_model, search_space) in models.items():
        print(f"{model_name}: {tuning_note}")
        start = time.perf_counter()
        baseline_cv = cross_validate(
            baseline_model,
            X_tune,
            y_tune,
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
                search_space,
                baseline_time,
            )
        )
        fitted_models[(model_name, "Baseline")] = baseline_model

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

        tuned_model = search.best_estimator_
        tuned_model.fit(X_train, y_train)
        tuned_predictions = tuned_model.predict(X_validation)
        best_cv_scores = np.array(
            [
                search.cv_results_[f"split{fold}_test_score"][search.best_index_]
                for fold in range(CV_FOLDS)
            ]
        )
        tuned_cv_mae = -best_cv_scores.mean()
        tuned_cv_std = best_cv_scores.std()
        tune_time = time.perf_counter() - start
        validation_results.append(
            metric_row(
                model_name,
                "Tuned",
                float(tuned_cv_mae),
                float(tuned_cv_std),
                y_validation,
                tuned_predictions,
                search.best_params_,
                search_space,
                tune_time,
            )
        )
        fitted_models[(model_name, "Tuned")] = tuned_model

    results = pd.DataFrame(validation_results)
    results["TrainingSamples"] = len(X_train)
    results["TestSamples"] = len(X_test)
    results["FeatureCount"] = X_train.shape[1]
    results["ExcludedFeatures"] = ", ".join(EXCLUDED_FEATURES)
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
    for key, model in fitted_models.items():
        predictions = model.predict(X_test)
        metrics = {
            "TestMAE": mean_absolute_error(y_test, predictions),
            "TestRMSE": np.sqrt(mean_squared_error(y_test, predictions)),
            "TestR2": r2_score(y_test, predictions),
        }
        test_metrics[key] = metrics
        model_name, configuration = key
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
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    artifact_path = ARTIFACT_DIR / "regression_best.joblib"
    joblib.dump(
        {
            "pipeline": winner,
            "model_name": selected_name,
            "feature_columns": NUMERIC_FEATURES + CATEGORICAL_FEATURES,
            "prediction_time": PREDICTION_POINT,
            "target": TARGET,
            "selection_metric": "Lowest 5-fold CV MAE; tie broken by training time",
            "test_metrics": test_metrics[(selected_name, "Tuned")],
            "feature_policy": FEATURE_POLICY,
            "target_policy": TARGET_POLICY,
            "data_policy": DATA_POLICY,
        },
        artifact_path,
        compress=3,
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
