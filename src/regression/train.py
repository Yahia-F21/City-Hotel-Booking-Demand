"""Member 3 - ADR regression: baseline vs tuned comparison, model selection,
one-time test evaluation, and the saved best pipeline.

Data source
-----------
This script does NOT read H2.csv. ``data.py`` imports the shared script
``src/preprocessing/preprocessing_regression.py`` and takes its cleaned,
feature-engineered 70/15/15 split (random_state=42) *before* encoding,
plus its ``make_preprocessor`` (StandardScaler + OneHotEncoder). Every model
here is a ``Pipeline(preprocessor -> model)``, so the scaler/encoder are
re-fitted on the training folds inside cross-validation and are saved together
with the model in the final artifact.

Models (one line each in ``_model_factories``; search spaces in search_spaces.json)
------
LinearRegression (reference, nothing to tune), KNN, RandomForest, XGBoost.

Protocol
--------
1. Every model is scored with the same 5-fold KFold CV on the training split
   (MAE), in a baseline (library defaults) and a tuned configuration.
2. Tuning uses RandomizedSearchCV on training data only
   (search spaces in ``search_spaces.json``). Slow models are searched on a
   documented random subsample of the training rows; the winning parameters
   are then re-scored on all training rows with the same folds.
3. Validation metrics are reported for every configuration as a hold-out
   sanity check; they are not used to pick hyper-parameters.
4. Selection rule: lowest 5-fold CV MAE; ties (within 0.01) broken by
   shorter training time.
5. PCA experiment (project description section 9): every tuned model is
   re-run as preprocessor -> PCA (95% of the variance) -> model on the same
   folds. These rows have Representation = "PCA"; the deployed model is chosen
   among the original-feature rows.
6. Only after the selection is fixed, every fitted model is scored on the
   test split in ONE pass, and the winner is saved to
   ``artifacts/regression_best.joblib`` with ``artifacts/regression_meta.json``.

Run from the project root::

    python src/regression/train.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:  # allow "python src/regression/train.py"
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.ensemble import RandomForestRegressor  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score  # noqa: E402
from sklearn.model_selection import (  # noqa: E402
    KFold,
    RandomizedSearchCV,
    cross_validate,
)
from sklearn.neighbors import KNeighborsRegressor  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

from src.regression.data import RegressionData, load_regression_data  # noqa: E402

from xgboost import XGBRegressor  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------
SEARCH_SPACE_PATH = Path(__file__).resolve().parent / "search_spaces.json"

TASK = "regression"
TARGET = "ADR"
SEED = 42
N_JOBS = max(1, (os.cpu_count() or 2) - 1)
PCA_VARIANCE = 0.95  # PCA keeps the fewest components that explain 95% of the variance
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
    "RequiredCarParkingSpaces": "never set for canceled bookings, so it is only known at arrival",
    "Company": "mostly missing; ID column with very high cardinality",
    "EstTotalPrice / any ADR-derived column": "computed from the target (direct leakage)",
    "ArrivalDateYear / Month / WeekNumber / DayOfMonth": (
        "replaced by the single 'date' feature (days since the first arrival date)"
    ),
}

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def _model_factories() -> dict:
    """One line per model family: name -> function returning a default model."""
    factories = {
        "LinearRegression": lambda: LinearRegression(),
        "KNN": lambda: KNeighborsRegressor(),
        "RandomForest": lambda: RandomForestRegressor(random_state=SEED, n_jobs=1),
    }
    factories["XGBoost"] = lambda: XGBRegressor(random_state=SEED, n_jobs=1, tree_method="hist", verbosity=0)
    return factories


MODEL_FACTORIES = _model_factories()


def _normalize(name: str) -> str:
    return "".join(ch for ch in name.lower() if ch.isalnum())


def resolve_model_name(name: str) -> str:
    """Accept any spelling, e.g. random_forest, randomforest or RandomForest."""
    names = {_normalize(m): m for m in MODEL_FACTORIES}
    if _normalize(name) not in names:
        raise ValueError(f"Unknown regression model {name!r}. Choose from: {', '.join(MODEL_FACTORIES)}")
    return names[_normalize(name)]


def build_pipeline(model_name: str, data: RegressionData, params: dict | None = None,
                   pca: bool = False) -> Pipeline:
    """Unfitted ``Pipeline(preprocessor -> model)`` for one model.

    The preprocessor is a fresh copy of preprocessing_regression.py's
    scaler + one-hot encoder, so it is fitted only on whatever rows the
    pipeline is trained on (a CV training fold, or the training split).
    ``params`` are plain model params (e.g. {'n_neighbors': 7}).
    ``pca=True`` inserts a PCA step between the preprocessor and the model;
    like the preprocessor, it is fitted only on the training rows of each fit.
    """
    if model_name not in MODEL_FACTORIES:
        raise KeyError(f"Unknown model {model_name!r}. Available: {sorted(MODEL_FACTORIES)}")
    model = MODEL_FACTORIES[model_name]()
    if params:
        model.set_params(**params)
    steps = [("preprocessor", data.make_preprocessor())]
    if pca:
        steps.append(("pca", PCA(n_components=PCA_VARIANCE, svd_solver="full", random_state=SEED)))
    steps.append(("model", model))
    return Pipeline(steps)


def load_search_spaces(path: Path = SEARCH_SPACE_PATH) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def get_tuned_regressor(data: RegressionData, model_name: str | None = None,
                        meta_path: Path | None = None) -> Pipeline:
    """Unfitted pipeline with the tuned parameters found by this script.

    Used by Member 1 for the with/without-PCA comparison. With no
    ``model_name`` it returns the selected (deployed) model. Requires a
    previous run of ``python src/regression/train.py``.
    """
    meta_path = meta_path or PROJECT_ROOT / "artifacts" / "regression_meta.json"
    with open(meta_path, encoding="utf-8") as handle:
        meta = json.load(handle)
    name = model_name or meta["model_name"]
    if name not in meta["tuned_params"]:
        raise KeyError(f"No tuned parameters stored for {name!r}; have {sorted(meta['tuned_params'])}")
    return build_pipeline(name, data, meta["tuned_params"][name])


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------
def regression_metrics(y_true, y_pred) -> dict[str, float]:
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def cv_mae(pipeline: Pipeline, X, y, cv) -> tuple[float, float]:
    scores = cross_validate(pipeline, X, y, cv=cv, scoring="neg_mean_absolute_error", n_jobs=N_JOBS)
    mae = -scores["test_score"]
    return float(mae.mean()), float(mae.std())


def _with_parallel_fit(pipeline: Pipeline) -> Pipeline:
    """Use all cores for a single final fit (CV already parallelises across folds)."""
    model = pipeline.named_steps["model"]
    if "n_jobs" in model.get_params():
        pipeline.set_params(model__n_jobs=N_JOBS)
    return pipeline


def _fit_timed(pipeline: Pipeline, X, y) -> float:
    start = time.perf_counter()
    pipeline.fit(X, y)
    return time.perf_counter() - start


def _jsonable(value):
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


# ---------------------------------------------------------------------------
# Tuning
# ---------------------------------------------------------------------------
def tune_model(name: str, spec: dict, data: RegressionData, cv, n_iter_override: int | None = None):
    """Run the search for one model. Returns (best_params, candidates_table, info)."""
    X_train, y_train = data.X_train, data.y_train
    space = {f"model__{k}": v for k, v in spec["space"].items()}
    tune_rows = spec.get("tune_rows")
    if tune_rows and tune_rows < len(X_train):
        idx = np.random.default_rng(SEED).choice(len(X_train), size=tune_rows, replace=False)
        X_tune, y_tune = X_train.iloc[idx], y_train.iloc[idx]
    else:
        X_tune, y_tune = X_train, y_train

    base = build_pipeline(name, data, spec.get("baseline_params"))
    n_iter = n_iter_override or spec["n_iter"]
    search = RandomizedSearchCV(base, space, n_iter=n_iter, scoring="neg_mean_absolute_error",
                                cv=cv, n_jobs=N_JOBS, refit=False, random_state=SEED)
    method = "RandomizedSearchCV"

    start = time.perf_counter()
    search.fit(X_tune, y_tune)
    tune_time = time.perf_counter() - start

    best_params = {k.removeprefix("model__"): v for k, v in search.best_params_.items()}
    info = {
        "SearchMethod": method,
        "SearchCandidates": n_iter,
        "TuneRows": len(X_tune),
        "SearchCV_MAE": float(-search.best_score_),
        "TuneTimeSec": tune_time,
        "SearchSpace": json.dumps(_jsonable(spec["space"])),
    }
    return _jsonable(best_params), search_table(name, search), info


def search_table(name: str, search) -> pd.DataFrame:
    """All candidates of one search, best first (for the report / app)."""
    res = pd.DataFrame(search.cv_results_)
    out = pd.DataFrame({
        "Model": name,
        "Rank": res["rank_test_score"],
        "CV_MAE_mean": -res["mean_test_score"],
        "CV_MAE_std": res["std_test_score"],
        "MeanFitTimeSec": res["mean_fit_time"],
        "Params": [json.dumps(_jsonable({k.removeprefix("model__"): v for k, v in p.items()}))
                   for p in res["params"]],
    })
    return out.sort_values("Rank").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
BLUE, ORANGE = "#257de0", "#f47230"          # categorical slots 1 and 2
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelcolor=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_comparison(results: pd.DataFrame, path: Path) -> None:
    results = results[results["Representation"] == "original"]
    results = results.assign(Config=results["Config"].replace({"reference": "baseline"}))
    models = list(results["Model"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    width = 0.38
    x = np.arange(len(models))
    panels = [("CV_metric_mean", "5-fold CV MAE (lower is better)", True),
              ("Val_R2", "Validation R² (higher is better)", False)]
    for ax, (column, title, with_err) in zip(axes, panels):
        for offset, config, color in ((-width / 2, "baseline", BLUE), (width / 2, "tuned", ORANGE)):
            values, errors = [], []
            for model in models:
                row = results[(results["Model"] == model) & (results["Config"] == config)]
                values.append(row[column].iloc[0] if not row.empty else np.nan)
                errors.append(row["CV_metric_std"].iloc[0] if (with_err and not row.empty) else 0)
            bars = ax.bar(x + offset, values, width - 0.04, color=color, label=config,
                          yerr=errors if with_err else None, ecolor=INK_2, capsize=3)
            for bar, value in zip(bars, values):
                if np.isfinite(value):
                    ax.annotate(f"{value:.2f}" if with_err else f"{value:.3f}",
                                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                                xytext=(0, 3), textcoords="offset points", ha="center",
                                fontsize=8, color=INK)
        ax.set_xticks(x, models, rotation=20, ha="right")
        ax.set_title(title, color=INK, fontsize=11, loc="left")
        _style(ax)
    axes[0].set_ylabel("MAE (ADR units)", color=INK_2)
    axes[1].set_ylim(0, 1)
    axes[0].legend(frameon=False, title=None)
    fig.suptitle("ADR regression: baseline vs tuned (LinearRegression = reference, no hyper-parameters)",
                 color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_predicted_vs_actual(name: str, y_true, y_pred, metrics: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 6))
    ax.scatter(y_true, y_pred, s=9, alpha=0.25, color=BLUE, edgecolors="none")
    lim = [0, max(np.max(y_true), np.max(y_pred)) * 1.03]
    ax.plot(lim, lim, color=INK_2, linestyle="--", linewidth=1.2, label="perfect prediction")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Actual ADR", color=INK_2)
    ax.set_ylabel("Predicted ADR", color=INK_2)
    ax.set_title(f"{name} (tuned) on the test split\nMAE {metrics['MAE']:.2f} | "
                 f"RMSE {metrics['RMSE']:.2f} | R² {metrics['R2']:.3f}",
                 color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, loc="upper left")
    _style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_residuals(name: str, y_true, y_pred, path: Path) -> None:
    residuals = np.asarray(y_true) - np.asarray(y_pred)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    axes[0].scatter(y_pred, residuals, s=9, alpha=0.25, color=BLUE, edgecolors="none")
    axes[0].axhline(0, color=INK_2, linestyle="--", linewidth=1.2)
    axes[0].set_xlabel("Predicted ADR", color=INK_2)
    axes[0].set_ylabel("Residual (actual - predicted)", color=INK_2)
    axes[0].set_title("Residuals vs predicted", color=INK, fontsize=11, loc="left")
    axes[1].hist(residuals, bins=80, color=BLUE, edgecolor="white", linewidth=0.5)
    axes[1].axvline(0, color=INK_2, linestyle="--", linewidth=1.2)
    axes[1].set_xlabel("Residual (actual - predicted)", color=INK_2)
    axes[1].set_ylabel("Bookings", color=INK_2)
    axes[1].set_title(f"Residual distribution (mean {residuals.mean():.2f}, "
                      f"median {np.median(residuals):.2f})", color=INK, fontsize=11, loc="left")
    for ax in axes:
        _style(ax)
    fig.suptitle(f"{name} (tuned) - test split residuals", color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def pca_variance(data: RegressionData, path: Path) -> dict:
    """Fit preprocessor + full PCA on the TRAINING split; plot cumulative explained variance."""
    encoded = data.make_preprocessor().fit_transform(data.X_train)
    pca = PCA(svd_solver="full", random_state=SEED).fit(encoded)
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    n_keep = int(np.searchsorted(cumulative, PCA_VARIANCE) + 1)

    fig, ax = plt.subplots(figsize=(8, 4.6))
    components = np.arange(1, len(cumulative) + 1)
    ax.plot(components, cumulative, color=BLUE, linewidth=2)
    ax.axhline(PCA_VARIANCE, color=INK_2, linestyle="--", linewidth=1)
    ax.axvline(n_keep, color=ORANGE, linestyle="--", linewidth=1.5)
    ax.annotate(f"{n_keep} components = {cumulative[n_keep - 1]:.1%} of variance",
                (n_keep, cumulative[n_keep - 1]), xytext=(10, -28), textcoords="offset points",
                color=INK, fontsize=9)
    ax.set_xlabel("Number of principal components", color=INK_2)
    ax.set_ylabel("Cumulative explained variance", color=INK_2)
    ax.set_ylim(0, 1.02)
    ax.set_title(f"PCA on the {encoded.shape[1]} encoded regression features (training split)",
                 color=INK, fontsize=11, loc="left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return {"n_components": n_keep, "n_encoded_features": int(encoded.shape[1]),
            "variance_explained": float(cumulative[n_keep - 1])}


def plot_pca_comparison(results: pd.DataFrame, path: Path) -> None:
    tuned = results[results["Config"] == "tuned"]
    models = list(tuned["Model"].unique())
    x, width = np.arange(len(models)), 0.38
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for offset, rep, color in ((-width / 2, "original", BLUE), (width / 2, "PCA", ORANGE)):
        sub = tuned[tuned["Representation"] == rep].set_index("Model").reindex(models)
        bars = ax.bar(x + offset, sub["CV_metric_mean"], width - 0.04, color=color,
                      yerr=sub["CV_metric_std"], ecolor=INK_2, capsize=3,
                      label="original features" if rep == "original" else "with PCA (95% variance)")
        for bar, value in zip(bars, sub["CV_metric_mean"]):
            ax.annotate(f"{value:.2f}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, color=INK)
    ax.set_xticks(x, models)
    ax.set_ylabel("5-fold CV MAE (lower is better)", color=INK_2)
    ax.set_title("Tuned models with and without PCA", color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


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


def plot_importance(name: str, table: pd.DataFrame, path: Path, top: int = 20) -> None:
    head = table.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6.5))
    ax.barh(head["Feature"], head["Importance"], color=BLUE, height=0.7)
    ax.set_title(f"{name} (tuned): top {top} features\n{table['Kind'].iloc[0]}",
                 color=INK, fontsize=11, loc="left")
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main workflow
# ---------------------------------------------------------------------------
def select_model(results: pd.DataFrame) -> pd.Series:
    """Apply SELECTION_RULE to the CV results (never to test metrics).

    Only original-feature rows compete; the PCA rows are the section-9 experiment.
    """
    candidates = results[results["Representation"] == "original"]
    best_mae = candidates["CV_metric_mean"].min()
    tied = candidates[candidates["CV_metric_mean"] <= best_mae + TIE_TOLERANCE]
    return tied.sort_values(["TrainTimeSec", "CV_metric_mean"]).iloc[0]


def _save_pca_comparison(results: pd.DataFrame, pca_info: dict, outputs: Path, figures: Path) -> None:
    pca_table = results[results["Config"] == "tuned"].pivot(
        index="Model", columns="Representation",
        values=["CV_metric_mean", "Val_MAE", "Val_R2", "Test_MAE", "Test_R2", "TrainTimeSec"])
    pca_table.columns = [f"{metric}_{rep}" for metric, rep in pca_table.columns]
    pca_table.insert(0, "PCAComponents", pca_info["n_components"])
    pca_table.to_csv(outputs / "regression_pca_comparison.csv")
    plot_pca_comparison(results, figures / "regression_pca_comparison.png")


def run(output_root: Path = PROJECT_ROOT,
        models: list[str] | None = None, n_iter_override: int | None = None) -> pd.DataFrame:
    outputs = output_root / "outputs"
    figures = outputs / "figures"
    artifacts = output_root / "artifacts"
    for folder in (outputs, figures, artifacts):
        folder.mkdir(parents=True, exist_ok=True)

    print("Loading the split from src/preprocessing/preprocessing_regression.py ...")
    data = load_regression_data()
    X_train, y_train = data.X_train, data.y_train
    X_val, y_val = data.X_val, data.y_val
    X_test, y_test = data.X_test, data.y_test
    print(f"  train {X_train.shape} | validation {X_val.shape} | test {X_test.shape} "
          f"| {len(data.numeric_features)} numeric + {len(data.categorical_features)} categorical inputs")

    config = load_search_spaces()
    cv = KFold(n_splits=config["cv_folds"], shuffle=True, random_state=SEED)
    tunable = [m for m in config["models"] if m in MODEL_FACTORIES]
    if models:
        tunable = [m for m in tunable if m in models]

    rows, fitted, search_tables, tuned_params = [], {}, [], {}

    def record(name, config_name, pipeline, cv_stats, train_time, extra, representation="original"):
        val = regression_metrics(y_val, pipeline.predict(X_val))
        train = regression_metrics(y_train, pipeline.predict(X_train))
        rows.append({
            "Task": TASK, "Model": name, "Config": config_name, "Representation": representation,
            "CV_metric": "MAE", "CV_metric_mean": cv_stats[0], "CV_metric_std": cv_stats[1],
            "Train_MAE": train["MAE"], "Train_RMSE": train["RMSE"], "Train_R2": train["R2"],
            "Val_MAE": val["MAE"], "Val_MSE": val["MSE"], "Val_RMSE": val["RMSE"], "Val_R2": val["R2"],
            "BestParams": extra.get("BestParams", "{}"), "TrainTimeSec": train_time, "Seed": SEED,
            **{k: v for k, v in extra.items() if k != "BestParams"},
        })
        fitted[(name, config_name, representation)] = pipeline
        label = config_name + ("+PCA" if representation == "PCA" else "")
        print(f"  {name:<16} {label:<9} CV MAE {cv_stats[0]:7.3f} +/- {cv_stats[1]:.3f} | "
              f"val MAE {val['MAE']:7.3f}  RMSE {val['RMSE']:7.3f}  R2 {val['R2']:.4f} | "
              f"fit {train_time:6.1f}s")

    # Reference: plain linear regression (no hyper-parameters to tune).
    if not models or "LinearRegression" in models:
        print("\n[reference] LinearRegression")
        pipe = build_pipeline("LinearRegression", data)
        stats = cv_mae(pipe, X_train, y_train, cv)
        record("LinearRegression", "reference", pipe, stats, _fit_timed(pipe, X_train, y_train),
               {"SearchMethod": "none (no hyper-parameters)"})

    for name in tunable:
        spec = config["models"][name]
        print(f"\n[{name}] baseline")
        baseline = build_pipeline(name, data, spec.get("baseline_params"))
        stats = cv_mae(baseline, X_train, y_train, cv)
        baseline = _with_parallel_fit(baseline)
        record(name, "baseline", baseline, stats, _fit_timed(baseline, X_train, y_train),
               {"BestParams": json.dumps(_jsonable(spec.get("baseline_params", {}))) + " (library defaults)",
                "SearchMethod": "none (defaults)"})

        print(f"[{name}] tuning ...")
        best_params, candidates, info = tune_model(name, spec, data, cv, n_iter_override)
        print(f"  search done in {info['TuneTimeSec']:.1f}s on {info['TuneRows']} rows -> {best_params}")
        tuned_params[name] = best_params
        search_tables.append(candidates)

        tuned = build_pipeline(name, data, best_params)
        stats = cv_mae(tuned, X_train, y_train, cv)  # same folds, all training rows
        tuned = _with_parallel_fit(tuned)
        record(name, "tuned", tuned, stats, _fit_timed(tuned, X_train, y_train),
               {"BestParams": json.dumps(best_params), **info})

    # ---- PCA experiment (section 9): every tuned model, with a PCA step ------
    pca_info = pca_variance(data, figures / "regression_pca_explained_variance.png")
    print(f"\n[PCA] {pca_info['n_components']} of {pca_info['n_encoded_features']} components "
          f"explain {PCA_VARIANCE:.0%} of the variance (fitted on the training split)")
    for name, best_params in tuned_params.items():
        pipe = build_pipeline(name, data, best_params, pca=True)
        stats = cv_mae(pipe, X_train, y_train, cv)
        pipe = _with_parallel_fit(pipe)
        record(name, "tuned", pipe, stats, _fit_timed(pipe, X_train, y_train),
               {"BestParams": json.dumps(best_params),
                "SearchMethod": f"tuned params reused; PCA keeps {PCA_VARIANCE:.0%} variance"},
               representation="PCA")

    results = pd.DataFrame(rows)

    # ---- model selection: CV only, test still untouched -------------------
    winner_row = select_model(results)
    winner_key = (winner_row["Model"], winner_row["Config"], "original")
    results["Selected"] = [key == winner_key for key in
                           zip(results["Model"], results["Config"], results["Representation"])]
    print(f"\nSelection rule: {SELECTION_RULE}")
    print(f"Selected: {winner_key[0]} ({winner_key[1]}) with CV MAE {winner_row['CV_metric_mean']:.3f}")

    # ---- final test evaluation: one pass, after selection -----------------
    test_preds = {}
    for key, pipeline in fitted.items():
        test_preds[key] = pipeline.predict(X_test)
        metrics = regression_metrics(y_test, test_preds[key])
        mask = ((results["Model"] == key[0]) & (results["Config"] == key[1])
                & (results["Representation"] == key[2]))
        for metric, value in metrics.items():
            results.loc[mask, f"Test_{metric}"] = value

    ordered = ["Task", "Model", "Config", "Representation", "CV_metric", "CV_metric_mean",
               "CV_metric_std", "Train_MAE", "Train_RMSE", "Train_R2", "Val_MAE", "Val_MSE", "Val_RMSE", "Val_R2", "Test_MAE", "Test_MSE",
               "Test_RMSE", "Test_R2", "BestParams", "TrainTimeSec", "Seed", "Selected",
               "SearchMethod", "SearchCandidates", "TuneRows", "SearchCV_MAE", "TuneTimeSec", "SearchSpace"]
    results = results[[c for c in ordered if c in results.columns]]
    results.to_csv(outputs / "regression_results.csv", index=False)
    if search_tables:
        pd.concat(search_tables, ignore_index=True).to_csv(outputs / "regression_tuning_search.csv", index=False)
    if tuned_params:
        _save_pca_comparison(results, pca_info, outputs, figures)

    # ---- figures -----------------------------------------------------------
    winner = fitted[winner_key]
    winner_test = regression_metrics(y_test, test_preds[winner_key])
    plot_comparison(results, figures / "regression_model_comparison.png")
    plot_predicted_vs_actual(winner_key[0], y_test, test_preds[winner_key], winner_test,
                             figures / "regression_predicted_vs_actual.png")
    plot_residuals(winner_key[0], y_test, test_preds[winner_key], figures / "regression_residuals.png")
    importance = feature_importance(winner, X_val, y_val)
    importance.to_csv(outputs / "regression_feature_importance.csv", index=False)
    plot_importance(winner_key[0], importance, figures / "regression_feature_importance.png")

    # ---- artifact ----------------------------------------------------------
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
            "training split) -> model. It takes the 21 'input_columns' produced by "
            "preprocessing_regression.py's feature engineering (date = days since "
            "'date_reference' + 1; LeadTime and previous-booking counts are log1p)."
        ),
        "data_source": "src/preprocessing/preprocessing_regression.py (imported; unencoded split)",
        "rows": {"train": len(X_train), "validation": len(X_val), "test": len(X_test)},
        "metrics": {
            "cv_mae_mean": float(winner_metrics["CV_metric_mean"]),
            "cv_mae_std": float(winner_metrics["CV_metric_std"]),
            "validation": {m: float(winner_metrics[f"Val_{m}"]) for m in ("MAE", "MSE", "RMSE", "R2")},
            "test": winner_test,
        },
        "seed": SEED,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    joblib.dump(winner, artifacts / "regression_best.joblib", compress=3)
    with open(artifacts / "regression_meta.json", "w", encoding="utf-8") as handle:
        json.dump(_jsonable(meta), handle, indent=2)

    show = ["Model", "Config", "Representation", "CV_metric_mean", "CV_metric_std", "Train_MAE", "Train_R2", "Val_MAE", "Val_RMSE", "Val_R2",
            "Test_MAE", "Test_RMSE", "Test_R2", "TrainTimeSec"]
    print("\n" + results[show].round(4).to_string(index=False))
    print(f"\nSaved: {outputs / 'regression_results.csv'}")
    print(f"Saved: {artifacts / 'regression_best.joblib'} (+ regression_meta.json)")
    return results


def rebuild_selected() -> str:
    """Refit the selected configuration from its saved parameters, without any search."""
    artifacts = PROJECT_ROOT / "artifacts"
    meta_path = artifacts / "regression_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    data = load_regression_data()
    pipeline = _with_parallel_fit(build_pipeline(meta["model_name"], data, meta["params"]))
    pipeline.fit(data.X_train, data.y_train)
    meta["metrics"]["validation"] = regression_metrics(data.y_val, pipeline.predict(data.X_val))
    meta["metrics"]["test"] = regression_metrics(data.y_test, pipeline.predict(data.X_test))
    joblib.dump(pipeline, artifacts / "regression_best.joblib", compress=3)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta["model_name"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Member 3: ADR regression training, tuning and selection")
    parser.add_argument("--models", nargs="*", help="run only these models; results go to outputs/partial_runs/")
    parser.add_argument("--n-iter", type=int, default=None,
                        help="override n_iter of every randomized search (e.g. 2 for a smoke test)")
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT,
                        help="folder that receives outputs/ and artifacts/ (default: project root)")
    args = parser.parse_args()
    try:
        models = [resolve_model_name(m) for m in args.models or []]
    except ValueError as error:
        parser.error(str(error))
    output_root = args.output_root
    if models and output_root == PROJECT_ROOT:
        # A subset must never replace the full comparison or the deployed model.
        output_root = PROJECT_ROOT / "outputs" / "partial_runs"
        print("Partial run: the deployed model and comparison table will not be changed.")
    run(output_root=output_root, models=models, n_iter_override=args.n_iter)


if __name__ == "__main__":
    main()
