"""Small helpers shared by the regression steps.

train_baseline.py, tune.py and run_test_set.py all use these: constants,
output file locations, metrics, cross-validation and the result-table row.
"""

from __future__ import annotations

import json
import os
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore", category=UserWarning)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SEARCH_SPACE_PATH = Path(__file__).resolve().parent / "search_spaces.json"

TASK = "regression"
TARGET = "ADR"
SEED = 42
N_JOBS = max(1, (os.cpu_count() or 2) - 1)


# ---------------------------------------------------------------------------
# Where every step reads / writes its files
# ---------------------------------------------------------------------------
@dataclass
class OutputPaths:
    root: Path = PROJECT_ROOT

    def __post_init__(self):
        self.outputs = self.root / "outputs"
        self.figures = self.outputs / "figures"
        self.artifacts = self.root / "artifacts"
        for folder in (self.outputs, self.figures, self.artifacts):
            folder.mkdir(parents=True, exist_ok=True)

        # written by train_baseline.py
        self.baseline_cv = self.outputs / "regression_baseline_cv.csv"
        # written by tune.py
        self.tuned_cv = self.outputs / "regression_tuned_cv.csv"
        self.tuned_params = self.outputs / "regression_tuned_params.json"
        self.tuning_search = self.outputs / "regression_tuning_search.csv"
        # written by run_test_set.py
        self.results = self.outputs / "regression_results.csv"
        self.pca_comparison = self.outputs / "regression_pca_comparison.csv"
        self.feature_importance = self.outputs / "regression_feature_importance.csv"
        self.model = self.artifacts / "regression_best.joblib"
        self.meta = self.artifacts / "regression_meta.json"


def load_search_spaces(path: Path = SEARCH_SPACE_PATH) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def make_cv() -> KFold:
    """The same 5 folds for every model, in every step."""
    return KFold(n_splits=load_search_spaces()["cv_folds"], shuffle=True, random_state=SEED)


# ---------------------------------------------------------------------------
# Metrics and fitting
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
    """Mean and std of the MAE over the CV folds."""
    scores = cross_validate(pipeline, X, y, cv=cv, scoring="neg_mean_absolute_error", n_jobs=N_JOBS)
    mae = -scores["test_score"]
    return float(mae.mean()), float(mae.std())


def with_parallel_fit(pipeline: Pipeline) -> Pipeline:
    """Use all cores for a single final fit (CV already parallelises across folds)."""
    model = pipeline.named_steps["model"]
    if "n_jobs" in model.get_params():
        pipeline.set_params(model__n_jobs=N_JOBS)
    return pipeline


def fit_timed(pipeline: Pipeline, X, y) -> float:
    start = time.perf_counter()
    pipeline.fit(X, y)
    return time.perf_counter() - start


def jsonable(value):
    """numpy values -> plain Python, so they can be written to JSON."""
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


# ---------------------------------------------------------------------------
# One row of the results table
# ---------------------------------------------------------------------------
def score_row(name: str, config: str, pipeline: Pipeline, cv_stats, train_time: float,
              X_val, y_val, extra: dict, representation: str = "original") -> dict:
    """Validation metrics of a FITTED pipeline + its CV score, as one result row."""
    val = regression_metrics(y_val, pipeline.predict(X_val))
    label = config + ("+PCA" if representation == "PCA" else "")
    print(f"  {name:<16} {label:<9} CV MAE {cv_stats[0]:7.3f} +/- {cv_stats[1]:.3f} | "
          f"val MAE {val['MAE']:7.3f}  RMSE {val['RMSE']:7.3f}  R2 {val['R2']:.4f} | "
          f"fit {train_time:6.1f}s")
    return {
        "Task": TASK, "Model": name, "Config": config, "Representation": representation,
        "CV_metric": "MAE", "CV_metric_mean": cv_stats[0], "CV_metric_std": cv_stats[1],
        "Val_MAE": val["MAE"], "Val_MSE": val["MSE"], "Val_RMSE": val["RMSE"], "Val_R2": val["R2"],
        "BestParams": extra.get("BestParams", "{}"), "TrainTimeSec": train_time, "Seed": SEED,
        **{k: v for k, v in extra.items() if k != "BestParams"},
    }
