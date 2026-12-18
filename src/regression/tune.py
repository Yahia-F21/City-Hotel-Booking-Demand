"""Step 2 - tune the hyper-parameters (training split only).

For each model in ``search_spaces.json``:
  1. RandomizedSearchCV (5-fold KFold, MAE). Slow models search on a random
     subsample of the training rows (``tune_rows``).
  2. The best parameters are re-scored with the same 5 folds on ALL training rows,
     so every model is compared on identical folds.
  3. Fit on the whole training split, metrics on validation (sanity check only).

Then the PCA experiment (project description section 9): every tuned model is
re-run as preprocessor -> PCA (95% of the variance) -> model on the same folds.

Writes:
  outputs/regression_tuned_cv.csv       tuned + PCA rows (read by run_test_set.py)
  outputs/regression_tuned_params.json  best parameters per model
  outputs/regression_tuning_search.csv  every candidate of every search

Run from the project root::

    python src/regression/tune.py [--models KNN] [--n-iter 2]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:  # allow "python src/regression/tune.py"
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.model_selection import RandomizedSearchCV  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

from src.regression.common import (  # noqa: E402
    N_JOBS, SEED, OutputPaths, cv_mae, fit_timed, jsonable, load_search_spaces, make_cv,
    score_row, with_parallel_fit,
)
from src.regression.data import RegressionData, load_regression_data  # noqa: E402
from src.regression.models import MODELS, PCA_VARIANCE, XGBRegressor, build_pipeline  # noqa: E402
from src.regression.plots import plot_pca_variance  # noqa: E402


# ---------------------------------------------------------------------------
# One search
# ---------------------------------------------------------------------------
def tune_model(name: str, spec: dict, data: RegressionData, cv, n_iter_override: int | None = None):
    """Run the search for one model. Returns (best_params, search_object, info)."""
    X_train, y_train = data.X_train, data.y_train
    tune_rows = spec.get("tune_rows")
    if tune_rows and tune_rows < len(X_train):
        idx = np.random.default_rng(SEED).choice(len(X_train), size=tune_rows, replace=False)
        X_tune, y_tune = X_train.iloc[idx], y_train.iloc[idx]
    else:
        X_tune, y_tune = X_train, y_train

    space = {f"model__{k}": v for k, v in spec["space"].items()}
    n_iter = n_iter_override or spec["n_iter"]
    search = RandomizedSearchCV(build_pipeline(name, data), space, n_iter=n_iter,
                                scoring="neg_mean_absolute_error", cv=cv, n_jobs=N_JOBS,
                                refit=False, random_state=SEED)
    start = time.perf_counter()
    search.fit(X_tune, y_tune)
    tune_time = time.perf_counter() - start

    best_params = {k.removeprefix("model__"): v for k, v in search.best_params_.items()}
    info = {
        "SearchMethod": "RandomizedSearchCV",
        "SearchCandidates": n_iter,
        "TuneRows": len(X_tune),
        "SearchCV_MAE": float(-search.best_score_),
        "TuneTimeSec": tune_time,
        "SearchSpace": json.dumps(jsonable(spec["space"])),
    }
    return jsonable(best_params), search, info


def search_table(name: str, search) -> pd.DataFrame:
    """All candidates of one search, best first (for the report / app)."""
    res = pd.DataFrame(search.cv_results_)
    out = pd.DataFrame({
        "Model": name,
        "Rank": res["rank_test_score"],
        "CV_MAE_mean": -res["mean_test_score"],
        "CV_MAE_std": res["std_test_score"],
        "MeanFitTimeSec": res["mean_fit_time"],
        "Params": [json.dumps(jsonable({k.removeprefix("model__"): v for k, v in p.items()}))
                   for p in res["params"]],
    })
    return out.sort_values("Rank").reset_index(drop=True)


# ---------------------------------------------------------------------------
# PCA experiment
# ---------------------------------------------------------------------------
def pca_variance(data: RegressionData, path: Path) -> dict:
    """Fit preprocessor + full PCA on the TRAINING split; plot cumulative explained variance."""
    encoded = data.make_preprocessor().fit_transform(data.X_train)
    pca = PCA(svd_solver="full", random_state=SEED).fit(encoded)
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    n_keep = int(np.searchsorted(cumulative, PCA_VARIANCE) + 1)
    plot_pca_variance(cumulative, n_keep, encoded.shape[1], PCA_VARIANCE, path)
    return {"n_components": n_keep, "n_encoded_features": int(encoded.shape[1]),
            "variance_explained": float(cumulative[n_keep - 1])}


def run_pca_experiment(data: RegressionData, tuned_params: dict, cv, paths: OutputPaths) -> tuple[list, dict]:
    pca_info = pca_variance(data, paths.figures / "regression_pca_explained_variance.png")
    print(f"\n[PCA] {pca_info['n_components']} of {pca_info['n_encoded_features']} components "
          f"explain {PCA_VARIANCE:.0%} of the variance (fitted on the training split)")
    rows = []
    for name, best_params in tuned_params.items():
        pipeline = build_pipeline(name, data, best_params, pca=True)
        stats = cv_mae(pipeline, data.X_train, data.y_train, cv)
        pipeline = with_parallel_fit(pipeline)
        train_time = fit_timed(pipeline, data.X_train, data.y_train)
        rows.append(score_row(name, "tuned", pipeline, stats, train_time, data.X_val, data.y_val,
                              {"BestParams": json.dumps(best_params),
                               "SearchMethod": f"tuned params reused; PCA keeps {PCA_VARIANCE:.0%} variance"},
                              representation="PCA"))
    return rows, pca_info


# ---------------------------------------------------------------------------
# For other members: an unfitted pipeline with the tuned parameters
# ---------------------------------------------------------------------------
def get_tuned_regressor(data: RegressionData, model_name: str | None = None,
                        params_path: Path | None = None) -> Pipeline:
    """Unfitted pipeline with the tuned parameters found by this script.

    With no ``model_name`` it returns the selected (deployed) model.
    Requires a previous run of tune.py (and run_test_set.py for the default model).
    """
    paths = OutputPaths()
    with open(params_path or paths.tuned_params, encoding="utf-8") as handle:
        tuned_params = json.load(handle)["tuned_params"]
    if model_name is None:
        with open(paths.meta, encoding="utf-8") as handle:
            model_name = json.load(handle)["model_name"]
    if model_name not in tuned_params:
        raise KeyError(f"No tuned parameters stored for {model_name!r}; have {sorted(tuned_params)}")
    return build_pipeline(model_name, data, tuned_params[model_name])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run(output_root: Path = PROJECT_ROOT, models: list[str] | None = None,
        n_iter_override: int | None = None) -> pd.DataFrame:
    paths = OutputPaths(output_root)
    data = load_regression_data()
    X_train, y_train = data.X_train, data.y_train
    print(f"Tuning | train {X_train.shape} | validation {data.X_val.shape}")

    config = load_search_spaces()
    cv = make_cv()
    if XGBRegressor is None:
        print("WARNING: xgboost is not installed; XGBoost is skipped (pip install xgboost).")
    tunable = [m for m in config["models"] if m in MODELS and (not models or m in models)]

    rows, search_tables, tuned_params = [], [], {}
    for name in tunable:
        print(f"\n[{name}] tuning ...")
        best_params, search, info = tune_model(name, config["models"][name], data, cv, n_iter_override)
        print(f"  search done in {info['TuneTimeSec']:.1f}s on {info['TuneRows']} rows -> {best_params}")
        tuned_params[name] = best_params
        search_tables.append(search_table(name, search))

        pipeline = build_pipeline(name, data, best_params)
        stats = cv_mae(pipeline, X_train, y_train, cv)  # same folds, all training rows
        pipeline = with_parallel_fit(pipeline)
        train_time = fit_timed(pipeline, X_train, y_train)
        rows.append(score_row(name, "tuned", pipeline, stats, train_time, data.X_val, data.y_val,
                              {"BestParams": json.dumps(best_params), **info}))

    pca_rows, pca_info = run_pca_experiment(data, tuned_params, cv, paths)
    results = pd.DataFrame(rows + pca_rows)

    results.to_csv(paths.tuned_cv, index=False)
    with open(paths.tuned_params, "w", encoding="utf-8") as handle:
        json.dump(jsonable({"tuned_params": tuned_params,
                            "pca": {**pca_info, "variance_kept": PCA_VARIANCE}}), handle, indent=2)
    if search_tables:
        pd.concat(search_tables, ignore_index=True).to_csv(paths.tuning_search, index=False)
    print(f"\nSaved: {paths.tuned_cv}\nSaved: {paths.tuned_params}\nSaved: {paths.tuning_search}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="ADR regression: hyper-parameter tuning")
    parser.add_argument("--models", nargs="*", help="subset of models to tune (default: all)")
    parser.add_argument("--n-iter", type=int, default=None,
                        help="override n_iter of every randomized search (e.g. 2 for a smoke test)")
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT,
                        help="folder that receives outputs/ (default: project root)")
    args = parser.parse_args()
    run(output_root=args.output_root, models=args.models, n_iter_override=args.n_iter)


if __name__ == "__main__":
    main()
