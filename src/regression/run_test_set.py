"""Step 3 - select the model, then run ALL configurations on the TEST split once.

Needs the outputs of train_baseline.py and tune.py.

1. Selection (CV only, the test split is still untouched): lowest 5-fold CV MAE
   among the original-feature rows; ties (within 0.01) broken by shorter
   training time. PCA rows are the section-9 experiment and do not compete.
2. Every configuration (baseline, tuned, tuned+PCA) is fitted on the training
   split and scored on the test split in ONE pass.
3. Reports, figures and the deployed model:
     outputs/regression_results.csv           the full comparison table
     outputs/regression_pca_comparison.csv    tuned: original vs PCA
     outputs/regression_feature_importance.csv
     outputs/figures/regression_*.png
     artifacts/regression_best.joblib (+ regression_meta.json)

Run from the project root::

    python src/regression/run_test_set.py
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:  # allow "python src/regression/run_test_set.py"
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

from src.regression.common import (  # noqa: E402
    N_JOBS, SEED, TARGET, TASK, OutputPaths, jsonable, regression_metrics, with_parallel_fit,
)
from src.regression.data import load_regression_data  # noqa: E402
from src.regression.models import BASELINE_PARAMS, PCA_VARIANCE, build_pipeline  # noqa: E402
from src.regression.plots import (  # noqa: E402
    plot_comparison, plot_importance, plot_pca_comparison, plot_predicted_vs_actual, plot_residuals,
)

TIE_TOLERANCE = 0.01  # MAE units (EUR); closer CV MAEs count as a tie
SELECTION_RULE = (
    "Lowest 5-fold CV MAE on the training split; ties (within "
    f"{TIE_TOLERANCE} MAE) broken by shorter training time."
)
PREDICTION_POINT = "At booking creation (before arrival, before any status change)"
EXCLUDED_FEATURES = {
    "ADR": "target",
    "IsCanceled": "booking outcome, known only after the booking is created",
    "ReservationStatus": "final status (Check-Out/Canceled/No-Show), future information",
    "ReservationStatusDate": "date of the last status change, future information",
    "AssignedRoomType": "decided at check-in; differs from reserved room after upgrades",
    "BookingChanges": "accumulates between booking and arrival/cancellation",
    "DaysInWaitingList": "counted until confirmation, not fully known at creation",
    "Company": "mostly missing; ID column with very high cardinality",
    "EstTotalPrice / any ADR-derived column": "computed from the target (direct leakage)",
    "ArrivalDateYear / Month / WeekNumber / DayOfMonth": (
        "replaced by the single 'date' feature (days since the first arrival date)"
    ),
}
COLUMN_ORDER = ["Task", "Model", "Config", "Representation", "CV_metric", "CV_metric_mean",
                "CV_metric_std", "Val_MAE", "Val_MSE", "Val_RMSE", "Val_R2", "Test_MAE", "Test_MSE",
                "Test_RMSE", "Test_R2", "BestParams", "TrainTimeSec", "Seed", "Selected",
                "SearchMethod", "SearchCandidates", "TuneRows", "SearchCV_MAE", "TuneTimeSec", "SearchSpace"]


# ---------------------------------------------------------------------------
# Inputs from the previous steps
# ---------------------------------------------------------------------------
def load_cv_results(paths: OutputPaths) -> tuple[pd.DataFrame, dict, dict]:
    """Baseline + tuned CV tables (one table, in a stable order) and the tuned parameters."""
    if not paths.baseline_cv.exists():
        raise FileNotFoundError(f"{paths.baseline_cv} not found; run src/regression/train_baseline.py first.")
    tables = [pd.read_csv(paths.baseline_cv)]
    tuned_params, pca_info = {}, {}
    if paths.tuned_cv.exists() and paths.tuned_params.exists():
        tables.append(pd.read_csv(paths.tuned_cv))
        with open(paths.tuned_params, encoding="utf-8") as handle:
            saved = json.load(handle)
        tuned_params, pca_info = saved["tuned_params"], saved["pca"]
    else:
        print("WARNING: no tuning results found; only baseline models are compared "
              "(run src/regression/tune.py).")

    results = pd.concat(tables, ignore_index=True)
    model_order = {name: i for i, name in enumerate(BASELINE_PARAMS)}
    results = (results
               .assign(_pca=results["Representation"] == "PCA",
                       _model=results["Model"].map(model_order),
                       _config=results["Config"].map({"reference": 0, "baseline": 0, "tuned": 1}))
               .sort_values(["_pca", "_model", "_config"], kind="stable")
               .drop(columns=["_pca", "_model", "_config"])
               .reset_index(drop=True))
    return results, tuned_params, pca_info


def select_model(results: pd.DataFrame) -> pd.Series:
    """Apply SELECTION_RULE to the CV results (never to test metrics)."""
    candidates = results[results["Representation"] == "original"]
    best_mae = candidates["CV_metric_mean"].min()
    tied = candidates[candidates["CV_metric_mean"] <= best_mae + TIE_TOLERANCE]
    return tied.sort_values(["TrainTimeSec", "CV_metric_mean"]).iloc[0]


def feature_importance(pipeline: Pipeline, X_val, y_val) -> pd.DataFrame:
    """Model importances when available, otherwise permutation importance on validation."""
    model = pipeline.named_steps["model"]
    columns = list(pipeline.named_steps["preprocessor"].get_feature_names_out())
    if hasattr(model, "feature_importances_"):
        values, kind = model.feature_importances_, "model importance (gain/impurity)"
    elif hasattr(model, "coef_"):
        values, kind = np.abs(model.coef_), "|coefficient| (standardised inputs)"
    else:
        result = permutation_importance(pipeline, X_val, y_val, scoring="neg_mean_absolute_error",
                                        n_repeats=3, random_state=SEED, n_jobs=N_JOBS)
        values, kind = result.importances_mean, "permutation importance on validation (MAE increase)"
        columns = list(X_val.columns)  # permutation works on the raw input columns
    table = pd.DataFrame({"Feature": columns, "Importance": values, "Kind": kind})
    return table.sort_values("Importance", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run(output_root: Path = PROJECT_ROOT) -> pd.DataFrame:
    paths = OutputPaths(output_root)
    data = load_regression_data()
    X_train, y_train, X_test, y_test = data.X_train, data.y_train, data.X_test, data.y_test
    results, tuned_params, pca_info = load_cv_results(paths)

    # ---- 1. model selection: CV only, test still untouched ---------------
    winner_row = select_model(results)
    winner_key = (winner_row["Model"], winner_row["Config"], "original")
    keys = list(zip(results["Model"], results["Config"], results["Representation"]))
    results["Selected"] = [key == winner_key for key in keys]
    print(f"Selection rule: {SELECTION_RULE}")
    print(f"Selected: {winner_key[0]} ({winner_key[1]}) with CV MAE {winner_row['CV_metric_mean']:.3f}")

    # ---- 2. test evaluation: one pass, after selection -------------------
    print(f"\nScoring every configuration on the test split {X_test.shape} ...")
    winner, winner_pred = None, None
    for i, (name, config, representation) in enumerate(keys):
        params = tuned_params[name] if config == "tuned" else None
        pipeline = with_parallel_fit(build_pipeline(name, data, params, pca=representation == "PCA"))
        pipeline.fit(X_train, y_train)
        pred = pipeline.predict(X_test)
        metrics = regression_metrics(y_test, pred)
        for metric, value in metrics.items():
            results.loc[i, f"Test_{metric}"] = value
        label = config + ("+PCA" if representation == "PCA" else "")
        print(f"  {name:<16} {label:<9} test MAE {metrics['MAE']:7.3f}  RMSE {metrics['RMSE']:7.3f}  "
              f"R2 {metrics['R2']:.4f}")
        if (name, config, representation) == winner_key:
            winner, winner_pred = pipeline, pred

    results = results[[c for c in COLUMN_ORDER if c in results.columns]]
    results.to_csv(paths.results, index=False)

    # ---- 3a. PCA comparison (tuned models, original vs PCA) ---------------
    if pca_info:
        pca_table = results[results["Config"] == "tuned"].pivot(
            index="Model", columns="Representation",
            values=["CV_metric_mean", "Val_MAE", "Val_R2", "Test_MAE", "Test_R2", "TrainTimeSec"])
        pca_table.columns = [f"{metric}_{rep}" for metric, rep in pca_table.columns]
        pca_table.insert(0, "PCAComponents", pca_info["n_components"])
        pca_table.to_csv(paths.pca_comparison)
        plot_pca_comparison(results, paths.figures / "regression_pca_comparison.png")

    # ---- 3b. figures of the selected model --------------------------------
    winner_test = regression_metrics(y_test, winner_pred)
    plot_comparison(results, paths.figures / "regression_model_comparison.png")
    plot_predicted_vs_actual(winner_key[0], y_test, winner_pred, winner_test,
                             paths.figures / "regression_predicted_vs_actual.png")
    plot_residuals(winner_key[0], y_test, winner_pred, paths.figures / "regression_residuals.png")
    importance = feature_importance(winner, data.X_val, data.y_val)
    importance.to_csv(paths.feature_importance, index=False)
    plot_importance(winner_key[0], importance, paths.figures / "regression_feature_importance.png")

    # ---- 3c. the deployed model -------------------------------------------
    winner_metrics = results[results["Selected"]].iloc[0]
    meta = {
        "task": TASK,
        "target": TARGET,
        "model_name": winner_key[0],
        "config": winner_key[1],
        "representation": winner_key[2],
        "pca_experiment": {**pca_info, "variance_kept": PCA_VARIANCE,
                           "results_file": "outputs/regression_pca_comparison.csv"},
        "params": tuned_params.get(winner_key[0], {}) if winner_key[1] == "tuned" else {},
        "tuned_params": tuned_params,
        "selection_rule": SELECTION_RULE,
        "prediction_point": PREDICTION_POINT,
        "excluded_features": EXCLUDED_FEATURES,
        "input_columns": data.feature_columns,
        "numeric_features": data.numeric_features,
        "categorical_features": data.categorical_features,
        "encoded_columns": list(winner.named_steps["preprocessor"].get_feature_names_out()),
        "date_reference": data.date_reference,
        "input_note": (
            "The pipeline = preprocessor (StandardScaler + OneHotEncoder, fitted on the "
            "training split) -> model. It takes the 22 'input_columns' produced by "
            "src/regression/features_added.py (date = days since 'date_reference' + 1; "
            "LeadTime and previous-booking counts are log1p)."
        ),
        "data_source": "src/preprocessing/preprocessing_regression.py (imported; unencoded split)",
        "rows": {"train": len(X_train), "validation": len(data.X_val), "test": len(X_test)},
        "metrics": {
            "cv_mae_mean": float(winner_metrics["CV_metric_mean"]),
            "cv_mae_std": float(winner_metrics["CV_metric_std"]),
            "validation": {m: float(winner_metrics[f"Val_{m}"]) for m in ("MAE", "MSE", "RMSE", "R2")},
            "test": winner_test,
        },
        "seed": SEED,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    joblib.dump(winner, paths.model, compress=3)
    with open(paths.meta, "w", encoding="utf-8") as handle:
        json.dump(jsonable(meta), handle, indent=2)

    show = ["Model", "Config", "Representation", "CV_metric_mean", "CV_metric_std", "Val_MAE", "Val_RMSE",
            "Val_R2", "Test_MAE", "Test_RMSE", "Test_R2", "TrainTimeSec"]
    print("\n" + results[show].round(4).to_string(index=False))
    print(f"\nSaved: {paths.results}")
    print(f"Saved: {paths.model} (+ {paths.meta.name})")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="ADR regression: selection + final test evaluation")
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT,
                        help="folder with outputs/ and artifacts/ (default: project root)")
    args = parser.parse_args()
    run(output_root=args.output_root)


if __name__ == "__main__":
    main()
