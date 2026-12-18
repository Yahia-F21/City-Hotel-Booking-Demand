"""The regression models and their baseline hyper-parameters.

Baseline = the library default values. They are written out here so they
can be read at a glance (they give exactly the same models as the defaults).
The tuning search spaces are in ``search_spaces.json``.

To add a model: import it, add it to MODELS, give it its BASELINE_PARAMS,
and (if it should be tuned) add a search space to search_spaces.json.
"""

from __future__ import annotations

from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline

from src.regression.common import SEED

try:
    from xgboost import XGBRegressor
except ImportError:  # pragma: no cover - reported clearly at run time
    XGBRegressor = None

PCA_VARIANCE = 0.95  # PCA keeps the fewest components that explain 95% of the variance

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
MODELS = {
    "LinearRegression": LinearRegression,   # reference: nothing to tune
    "KNN": KNeighborsRegressor,
    "RandomForest": RandomForestRegressor,
}
if XGBRegressor is not None:
    MODELS["XGBoost"] = XGBRegressor

# Settings that are not hyper-parameters (reproducibility / speed); never tuned.
FIXED_SETTINGS = {
    "LinearRegression": {},
    "KNN": {},
    "RandomForest": {"random_state": SEED, "n_jobs": 1},
    "XGBoost": {"random_state": SEED, "n_jobs": 1, "tree_method": "hist", "verbosity": 0},
}

# ---------------------------------------------------------------------------
# Baseline hyper-parameters (= library defaults)
# ---------------------------------------------------------------------------
BASELINE_PARAMS = {
    "LinearRegression": {},
    "KNN": {
        "n_neighbors": 5,
        "weights": "uniform",
        "p": 2,
        "leaf_size": 30,
    },
    "RandomForest": {
        "n_estimators": 100,
        "max_depth": None,
        "min_samples_split": 2,
        "min_samples_leaf": 1,
        "max_features": 1.0,
    },
    "XGBoost": {
        "n_estimators": 100,
        "learning_rate": 0.3,
        "max_depth": 6,
        "min_child_weight": 1,
        "subsample": 1.0,
        "colsample_bytree": 1.0,
        "reg_lambda": 1.0,
        "gamma": 0.0,
    },
}


def build_pipeline(model_name: str, data, params: dict | None = None, pca: bool = False) -> Pipeline:
    """Unfitted ``Pipeline(preprocessor -> [PCA] -> model)``.

    The model starts from its BASELINE_PARAMS; ``params`` (e.g. tuned values)
    override them. The preprocessor is a fresh copy of preprocessing_regression.py's
    scaler + one-hot encoder, so it is fitted only on the rows the pipeline is
    trained on (a CV training fold, or the training split). Same for PCA.
    """
    if model_name not in MODELS:
        raise KeyError(f"Unknown model {model_name!r}. Available: {sorted(MODELS)}")
    model = MODELS[model_name](**FIXED_SETTINGS[model_name], **BASELINE_PARAMS[model_name])
    if params:
        model.set_params(**params)

    steps = [("preprocessor", data.make_preprocessor())]
    if pca:
        steps.append(("pca", PCA(n_components=PCA_VARIANCE, svd_solver="full", random_state=SEED)))
    steps.append(("model", model))
    return Pipeline(steps)
