"""Step 1 - train every model with its BASELINE hyper-parameters (models.py).

For each model:
  * 5-fold CV MAE on the training split,
  * fit on the whole training split,
  * metrics on the validation split (sanity check only; the test split is not touched).

Writes ``outputs/regression_baseline_cv.csv`` (read later by run_test_set.py).

Run from the project root::

    python src/regression/train_baseline.py [--models KNN XGBoost]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:  # allow "python src/regression/train_baseline.py"
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from src.regression.common import (  # noqa: E402
    OutputPaths, cv_mae, fit_timed, load_search_spaces, make_cv, score_row, with_parallel_fit,
)
from src.regression.data import load_regression_data  # noqa: E402
from src.regression.models import BASELINE_PARAMS, MODELS, XGBRegressor, build_pipeline  # noqa: E402

REFERENCE_MODEL = "LinearRegression"  # no hyper-parameters, so it has no tuned version


def models_to_run(models: list[str] | None = None) -> list[str]:
    """LinearRegression + every model that has a search space, optionally filtered."""
    if XGBRegressor is None:
        print("WARNING: xgboost is not installed; XGBoost is skipped (pip install xgboost).")
    names = [REFERENCE_MODEL] + [m for m in load_search_spaces()["models"] if m in MODELS]
    return [m for m in names if not models or m in models]


def run(output_root: Path = PROJECT_ROOT, models: list[str] | None = None) -> pd.DataFrame:
    paths = OutputPaths(output_root)
    data = load_regression_data()
    X_train, y_train = data.X_train, data.y_train
    print(f"Baseline training | train {X_train.shape} | validation {data.X_val.shape}")
    cv = make_cv()

    rows = []
    for name in models_to_run(models):
        is_reference = name == REFERENCE_MODEL
        print(f"\n[{name}] {'reference' if is_reference else 'baseline'}")
        pipeline = build_pipeline(name, data)
        stats = cv_mae(pipeline, X_train, y_train, cv)
        pipeline = with_parallel_fit(pipeline)
        train_time = fit_timed(pipeline, X_train, y_train)

        if is_reference:
            extra = {"SearchMethod": "none (no hyper-parameters)"}
        else:
            extra = {"BestParams": json.dumps(BASELINE_PARAMS[name]) + " (library defaults)",
                     "SearchMethod": "none (defaults)"}
        rows.append(score_row(name, "reference" if is_reference else "baseline", pipeline, stats,
                              train_time, data.X_val, data.y_val, extra))

    results = pd.DataFrame(rows)
    results.to_csv(paths.baseline_cv, index=False)
    print(f"\nSaved: {paths.baseline_cv}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="ADR regression: baseline models")
    parser.add_argument("--models", nargs="*", help="subset of models to run (default: all)")
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT,
                        help="folder that receives outputs/ (default: project root)")
    args = parser.parse_args()
    run(output_root=args.output_root, models=args.models)


if __name__ == "__main__":
    main()
