import json
import os
import re
from datetime import datetime
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import joblib
import numpy as np
import optuna
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REGRESSION_DATA_DIR = PROJECT_ROOT / "src" / "data" / "output data" / "Regression data"
BASELINE_MODEL_PATH = PROJECT_ROOT / "artifacts" / "lightgbm_baseline.joblib"
TUNED_MODEL_PATH = PROJECT_ROOT / "artifacts" / "lightgbm_tuned.joblib"
COMPARISON_OUTPUT_PATH = PROJECT_ROOT / "outputs" / "regression_lgbm_comparison.csv"
HISTORY_OUTPUT_PATH = PROJECT_ROOT / "outputs" / "regression_lgbm_tuning_history.csv"

RANDOM_STATE = 42
N_TRIALS = 30
CV_SPLITS = 5
TARGET = "ADR"
POST_BOOKING_FEATURES = ("IsCanceled",)

SAVE_BASELINE_MODEL = False
SAVE_TUNED_MODEL = True
SAVE_COMPARISON_CSV = True
APPEND_HISTORY_CSV = False
PRINT_TRIAL_PARAMS = True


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


def create_objective(
    X_train: pd.DataFrame,
    y_train: pd.Series,
):
    """Build an Optuna objective that minimizes 5-fold CV RMSE on the training split."""
    cv = KFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 1000, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 127),
            "max_depth": trial.suggest_int("max_depth", 4, 16),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 100),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
            "verbosity": -1,
        }

        model = LGBMRegressor(**params)
        neg_rmse_scores = cross_val_score(
            model,
            X_train,
            y_train,
            scoring="neg_root_mean_squared_error",
            cv=cv,
            n_jobs=1,
        )
        cv_rmse = float(-neg_rmse_scores.mean())
        if PRINT_TRIAL_PARAMS:
            trial_params = {
                key: params[key]
                for key in (
                    "n_estimators",
                    "learning_rate",
                    "num_leaves",
                    "max_depth",
                    "min_child_samples",
                    "subsample",
                    "subsample_freq",
                    "colsample_bytree",
                    "reg_alpha",
                    "reg_lambda",
                )
            }
            print(
                f"Trial {trial.number + 1}/{N_TRIALS} | "
                f"CV RMSE: {cv_rmse:.6f} | Params: {trial_params}"
            )
        return cv_rmse

    return objective


def load_or_train_baseline(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> LGBMRegressor:
    """Load exported baseline model if compatible with current features, otherwise fit and export it."""
    if BASELINE_MODEL_PATH.is_file():
        baseline_model = joblib.load(BASELINE_MODEL_PATH)
        expected_cols = list(
            getattr(
                baseline_model,
                "feature_name_",
                getattr(baseline_model, "feature_names_in_", []),
            )
        )
        if expected_cols == list(X_train.columns):
            return baseline_model

    baseline_model = LGBMRegressor(
        n_estimators=100,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=-1,
    )
    baseline_model.fit(X_train, y_train)
    if SAVE_BASELINE_MODEL:
        BASELINE_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(baseline_model, BASELINE_MODEL_PATH, compress=3)
    return baseline_model


def main() -> None:
    """Tune LightGBM Regressor with 5-fold CV, export .joblib model, and save comparison/history CSVs."""
    X_train = load_features(REGRESSION_DATA_DIR / "Regression train data.csv")
    X_val = load_features(REGRESSION_DATA_DIR / "Regression validation data.csv")
    y_train = load_target(REGRESSION_DATA_DIR / "Regression train result.csv")
    y_val = load_target(REGRESSION_DATA_DIR / "Regression validation result.csv")

    if list(X_train.columns) != list(X_val.columns):
        raise ValueError("Training and validation feature columns do not match.")
    if len(X_train) != len(y_train) or len(X_val) != len(y_val):
        raise ValueError("Feature and target row counts do not match.")

    X_train, X_val = apply_categorical_dtypes(X_train, X_val, REGRESSION_DATA_DIR)

    baseline_model = load_or_train_baseline(X_train, y_train)
    baseline_train_metrics = compute_metrics(y_train, baseline_model.predict(X_train))
    baseline_val_metrics = compute_metrics(y_val, baseline_model.predict(X_val))

    sampler = optuna.samplers.TPESampler(seed=RANDOM_STATE)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(
        create_objective(X_train, y_train),
        n_trials=N_TRIALS,
    )

    best_params = dict(study.best_params)
    tuned_model = LGBMRegressor(
        **best_params,
        subsample_freq=1,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=-1,
    )
    tuned_model.fit(X_train, y_train)

    if SAVE_TUNED_MODEL:
        TUNED_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(tuned_model, TUNED_MODEL_PATH, compress=3)

    tuned_train_metrics = compute_metrics(y_train, tuned_model.predict(X_train))
    tuned_val_metrics = compute_metrics(y_val, tuned_model.predict(X_val))

    comparison = pd.DataFrame(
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
                "ModelPath": str(BASELINE_MODEL_PATH.relative_to(PROJECT_ROOT)),
            },
            {
                "Model": "LGBMRegressor (Optuna Tuned)",
                "Target": TARGET,
                "PredictionTime": "At booking creation",
                "n_estimators": tuned_model.n_estimators,
                "TrainingSamples": len(X_train),
                "ValidationSamples": len(X_val),
                "FeatureCount": X_train.shape[1],
                "TrainMAE": tuned_train_metrics["MAE"],
                "TrainRMSE": tuned_train_metrics["RMSE"],
                "TrainR2": tuned_train_metrics["R2"],
                "ValMAE": tuned_val_metrics["MAE"],
                "ValRMSE": tuned_val_metrics["RMSE"],
                "ValR2": tuned_val_metrics["R2"],
                "ModelPath": str(TUNED_MODEL_PATH.relative_to(PROJECT_ROOT)),
            },
        ]
    )

    if SAVE_COMPARISON_CSV:
        COMPARISON_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        comparison.to_csv(COMPARISON_OUTPUT_PATH, index=False)

    if APPEND_HISTORY_CSV:
        HISTORY_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        history_row = pd.DataFrame(
            [
                {
                    "Timestamp": datetime.now().isoformat(timespec="seconds"),
                    "N_TRIALS": N_TRIALS,
                    "CV_SPLITS": CV_SPLITS,
                    "BestCV_RMSE": float(study.best_value),
                    "n_estimators": best_params["n_estimators"],
                    "learning_rate": best_params["learning_rate"],
                    "num_leaves": best_params["num_leaves"],
                    "max_depth": best_params["max_depth"],
                    "min_child_samples": best_params["min_child_samples"],
                    "subsample": best_params["subsample"],
                    "subsample_freq": 1,
                    "colsample_bytree": best_params["colsample_bytree"],
                    "reg_alpha": best_params["reg_alpha"],
                    "reg_lambda": best_params["reg_lambda"],
                    "TrainMAE": tuned_train_metrics["MAE"],
                    "TrainRMSE": tuned_train_metrics["RMSE"],
                    "TrainR2": tuned_train_metrics["R2"],
                    "ValMAE": tuned_val_metrics["MAE"],
                    "ValRMSE": tuned_val_metrics["RMSE"],
                    "ValR2": tuned_val_metrics["R2"],
                }
            ]
        )
        history_row.to_csv(
            HISTORY_OUTPUT_PATH,
            mode="a",
            header=not HISTORY_OUTPUT_PATH.exists(),
            index=False,
        )

    print("Best Hyperparameters:")
    print("  subsample_freq: 1")
    for key, value in best_params.items():
        print(f"  {key}: {value}")
    print(f"\nBest {CV_SPLITS}-Fold CV RMSE: {study.best_value:.6f}\n")
    print(comparison.to_string(index=False))
    if SAVE_TUNED_MODEL:
        print(f"\nTuned model saved to: {TUNED_MODEL_PATH}")
    if SAVE_COMPARISON_CSV:
        print(f"Comparison saved to: {COMPARISON_OUTPUT_PATH}")
    if APPEND_HISTORY_CSV:
        print(f"Tuning history appended to: {HISTORY_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
