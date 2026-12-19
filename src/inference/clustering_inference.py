"""Artifact-only inference utilities for Task C (Clustering).

Loads the saved preprocessing + PCA pipeline (`artifacts/clustering_preprocessor.joblib`)
and best deployable clustering model (`artifacts/clustering_best.joblib`) without
retraining, satisfying CSE382 Section 5 & Section 13.

How a raw booking becomes a customer segment (no retraining):
    1. The saved preprocessor (cleaning, scaling, encoding and PCA, fitted on
       the training data) turns the raw booking into a few PCA components.
    2. The saved clustering model (the deployed algorithm) predicts the
       cluster id from those components.
    3. The cluster id is matched with the saved segment description
       (name, summary, hotel recommendation) from segment_descriptions.json.
"""

from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.clustering.config import load_clustering_config, resolve_project_path


@lru_cache(maxsize=2)
# Cached: the saved files are read from disk once, then reused for every booking.
def load_clustering_artifacts(config_path: Path | None = None) -> Dict[str, Any]:
    """Load saved preprocessor pipeline, trained clustering model, and segment metadata."""
    cfg = load_clustering_config(config_path)
    artifacts_dir = resolve_project_path(cfg["artifacts_dir"])
    output_dir = resolve_project_path(cfg["output_dir"])

    preproc_path = artifacts_dir / "clustering_preprocessor.joblib"
    # Where the saved models (artifacts/) and the segment descriptions (outputs/) live.
    model_path = artifacts_dir / "clustering_best.joblib"
    desc_path = output_dir / "segment_descriptions.json"
    configs_path = output_dir / "best_configs.json"

    if not preproc_path.exists():
        raise FileNotFoundError(
            f"Saved clustering preprocessor not found at {preproc_path}. "
            "Run `python main.py cluster --prepare` first."
        )
    if not model_path.exists():
        raise FileNotFoundError(
            f"Saved clustering model not found at {model_path}. "
            "Run `python main.py cluster --algorithm all` first."
        )

    preprocessor = joblib.load(preproc_path)
    # Load the saved preprocessor + PCA and the saved model; the descriptions are optional.
    model = joblib.load(model_path)
    descriptions = (
        json.loads(desc_path.read_text(encoding="utf-8"))
        if desc_path.exists()
        else {"segments": {}}
    )
    best_configs = (
        json.loads(configs_path.read_text(encoding="utf-8"))
        if configs_path.exists()
        else {}
    )

    return {
        "preprocessor": preprocessor,
        "model": model,
        "descriptions": descriptions,
        "best_configs": best_configs,
    }


def assign_booking_segment(
    booking: Dict[str, Any],
    config_path: Path | None = None,
) -> Dict[str, Any]:
    """Assign a single new raw booking dictionary to a discovered customer segment."""
    bundle = load_clustering_artifacts(config_path)
    preprocessor = bundle["preprocessor"]
    model = bundle["model"]
    descriptions = bundle["descriptions"]

    df_one = pd.DataFrame([booking])
    # Raw booking -> PCA components -> predicted cluster id.
    X_pca = preprocessor.transform(df_one)
    cluster_id = int(model.predict(X_pca)[0])

    result: Dict[str, Any] = {
        "cluster_id": cluster_id,
        "deployed_algorithm": bundle["best_configs"].get("deployed_algorithm", type(model).__name__),
    }

    if hasattr(model, "predict_proba"):
        # Only some models (like GMM) can give a probability for each cluster.
        probs = model.predict_proba(X_pca)[0]
        result["cluster_probabilities"] = {str(i): round(float(p), 4) for i, p in enumerate(probs)}

    seg_info = descriptions.get("segments", {}).get(str(cluster_id))
    # Attach the segment name, summary and recommendation; use a generic label if missing.
    if seg_info:
        result["segment_name"] = seg_info["name"]
        result["summary"] = seg_info["summary"]
        result["recommendation"] = seg_info["recommendation"]
        result["segment_metrics"] = seg_info["key_metrics"]
    else:
        result["segment_name"] = f"Cluster {cluster_id}"
        result["summary"] = "Run `python main.py cluster --interpret` to generate segment descriptions."
        result["recommendation"] = ""

    return result
