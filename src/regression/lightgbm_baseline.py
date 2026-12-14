import json
import os
import re
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score




PROJECT_ROOT = Path(__file__).resolve().parents[2]
REGRESSION_DATA_DIR = PROJECT_ROOT / "src" / "data" / "output data" / "Regression data"
MODEL_OUTPUT_PATH = PROJECT_ROOT / "artifacts" / "lightgbm_baseline.joblib"
RESULTS_OUTPUT_PATH = PROJECT_ROOT / "outputs" / "regression_lgbm_baseline_results.csv"

RANDOM_STATE = 42
TARGET = "ADR"
POST_BOOKING_FEATURES = ("IsCanceled",)

SAVE_MODEL = True
SAVE_RESULTS_CSV = True


def sanitize_feature_names(df: pd.DataFrame) -> pd.DataFrame:
    """Replace special characters in column names so LightGBM accepts them cleanly."""
    sanitized_cols = [re.sub(r"[^A-Za-z0-9_]+", "_", str(col)) for col in df.columns]
    if len(set(sanitized_cols)) != len(sanitized_cols):
        raise ValueError("Feature name sanitization produced duplicate column names.")
    renamed = df.copy()
    renamed.columns = sanitized_cols
    return renamed


def apply_categorical_dtypes(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    data_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cast LightGBM categorical features to shared pandas CategoricalDtype."""
    cat_meta_path = data_dir / "categorical_features.json"
    if not cat_meta_path.is_file():
        return X_train, X_val

    with open(cat_meta_path, encoding="utf-8") as f:
        raw_cat_cols = json.load(f)

    sanitized_cat_cols = [
        re.sub(r"[^A-Za-z0-9_]+", "_", str(col)) for col in raw_cat_cols
    ]

    X_tr = X_train.copy()
    X_va = X_val.copy()
    for col in sanitized_cat_cols:
        if col in X_tr.columns and col in X_va.columns:
            tr_vals = X_tr[col].astype("int64")
            va_vals = X_va[col].astype("int64")
            categories = sorted(set(tr_vals.unique()) | set(va_vals.unique()))
            dtype = pd.CategoricalDtype(categories=categories)
            X_tr[col] = tr_vals.astype(dtype)
            X_va[col] = va_vals.astype(dtype)

    return X_tr, X_va


def load_features(path: Path) -> pd.DataFrame:
    """Load numeric feature matrix, drop post-booking leakage columns, and sanitize names."""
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

    return sanitize_feature_names(features)


def load_target(path: Path) -> pd.Series:
    """Load the single-column ADR target series."""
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


def compute_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, and R2 regression metrics."""
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def main() -> None:
    """Train, evaluate, and export the baseline LightGBM Regressor."""
    X_train = load_features(REGRESSION_DATA_DIR / "Regression train data.csv")
    X_val = load_features(REGRESSION_DATA_DIR / "Regression validation data.csv")
    y_train = load_target(REGRESSION_DATA_DIR / "Regression train result.csv")
    y_val = load_target(REGRESSION_DATA_DIR / "Regression validation result.csv")

    if list(X_train.columns) != list(X_val.columns):
        raise ValueError("Training and validation feature columns do not match.")
    if len(X_train) != len(y_train) or len(X_val) != len(y_val):
        raise ValueError("Feature and target row counts do not match.")

    X_train, X_val = apply_categorical_dtypes(X_train, X_val, REGRESSION_DATA_DIR)

    baseline_model = LGBMRegressor(
        n_estimators=100,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=-1,
    )
    baseline_model.fit(X_train, y_train)
    baseline_train_metrics = compute_metrics(y_train, baseline_model.predict(X_train))
    baseline_val_metrics = compute_metrics(y_val, baseline_model.predict(X_val))

    if SAVE_MODEL:
        MODEL_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(baseline_model, MODEL_OUTPUT_PATH, compress=3)

    results = pd.DataFrame(
        [
            {
                "Model": "LGBMRegressor (Baseline)",
                "Target": TARGET,
                "PredictionTime": "At booking creation",
                "n_estimators": baseline_model.n_estimators,
                "TrainingSamples": len(X_train),
                "ValidationSamples": len(X_val),
                "FeatureCount": X_train.shape[1],
                "TrainMAE": baseline_train_metrics["MAE"],
                "TrainRMSE": baseline_train_metrics["RMSE"],
                "TrainR2": baseline_train_metrics["R2"],
                "ValMAE": baseline_val_metrics["MAE"],
                "ValRMSE": baseline_val_metrics["RMSE"],
                "ValR2": baseline_val_metrics["R2"],
            }
        ]
    )

    if SAVE_RESULTS_CSV:
        RESULTS_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(RESULTS_OUTPUT_PATH, index=False)

    print(results.to_string(index=False))
    if SAVE_MODEL:
        print(f"\nBaseline model saved to: {MODEL_OUTPUT_PATH}")
    if SAVE_RESULTS_CSV:
        print(f"Baseline results saved to: {RESULTS_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
