"""FastAPI backend serving the CSE382 interactive GUI and real-time ML inference.

All trained models and preprocessing pipelines are loaded ONCE from `artifacts/`
at server startup (zero retraining on startup or per-prediction), delivering
low-latency real-time predictions across:
  - Task A: ADR Regression (XGBoost Tuned)
  - Task B: IsCanceled Classification (Random Forest Tuned + threshold 0.435)
  - Task C: Customer Segment Clustering (K-Means k=5)
  
Web addresses (API routes):
  GET  /                              the GUI page (index.html)
  GET  /api/health                    which saved model files exist and their size
  POST /api/predict                   one booking -> ADR, cancellation and segment
  GET  /api/overview                  saved tables, tuning configs and figures for the tabs
  POST /api/artifacts/rebuild/{task}  quickly rebuild one saved model file
  /outputs/...                        static plots saved by the experiments
"""

from __future__ import annotations

import calendar
import json
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.classification_inference import (
    build_and_save_classification_preprocessor,
    load_classification_artifacts,
    predict_cancellation,
)
from src.inference.clustering_inference import (
    assign_booking_segment,
    load_clustering_artifacts,
)
from src.regression.predict import load_artifact as load_regression_artifact
from src.regression.predict import predict_adr

WEB_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
H2_PATH = PROJECT_ROOT / "src" / "data" / "H2.csv"

# In-memory cache for dataset summary so EDA tab loads instantaneously
_EDA_CACHE: Optional[Dict[str, Any]] = None


def _df_to_clean_records(path: Path) -> List[Dict[str, Any]]:
    """Read a saved CSV into a list of dicts for JSON (NaN becomes null); empty list if missing."""
    if not path.exists():
        return []
    df = pd.read_csv(path)
    df = df.replace({np.nan: None})
    return df.to_dict(orient="records")


def _read_json_safe(path: Path) -> Dict[str, Any]:
    """Read a saved JSON file, or return an empty dict if it does not exist."""
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _artifact_status() -> List[Dict[str, Any]]:
    """List each saved model file with whether it exists and its size in MB."""
    expected = [
        ("Regression Pipeline (XGBoost Tuned)", ARTIFACTS_DIR / "regression_best.joblib"),
        ("Classification Model (Random Forest Tuned)", ARTIFACTS_DIR / "classification_best.joblib"),
        ("Classification Preprocessor", ARTIFACTS_DIR / "classification_preprocessor.joblib"),
        ("Clustering Model (K-Means k=5)", ARTIFACTS_DIR / "clustering_best.joblib"),
        ("Clustering Preprocessor + PCA", ARTIFACTS_DIR / "clustering_preprocessor.joblib"),
    ]
    rows = []
    for label, path in expected:
        exists = path.exists()
        rows.append({
            "label": label,
            "file": path.name,
            "loaded": exists,
            "size_mb": round(path.stat().st_size / (1024 * 1024), 2) if exists else 0.0,
        })
    return rows


def _warm_all_artifacts() -> None:
    """Preload all saved artifacts into memory at startup for <50ms real-time inference."""
    try:
        load_regression_artifact()
    except Exception:
        pass
    try:
        load_classification_artifacts()
    except Exception:
        pass
    try:
        load_clustering_artifacts()
    except Exception:
        pass


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Runs once at server startup: preload the saved models, then serve requests."""
    _warm_all_artifacts()
    yield


app = FastAPI(
    title="City Hotel Booking Demand — CSE382 End-to-End ML GUI",
    version="1.0.0",
    lifespan=lifespan,
)

# Serve all saved evaluation & EDA plots cleanly under /outputs/...
if OUTPUTS_DIR.exists():
    app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")


class BookingRequest(BaseModel):
    """One raw booking from the web form; the ge/le limits reject out-of-range values."""
    LeadTime: int = Field(45, ge=0, le=750)
    ArrivalDateYear: int = Field(2017, ge=2015, le=2030)
    ArrivalDateMonth: str = "August"
    ArrivalDateDayOfMonth: int = Field(12, ge=1, le=31)
    StaysInWeekendNights: int = Field(1, ge=0, le=20)
    StaysInWeekNights: int = Field(2, ge=0, le=40)
    Adults: int = Field(2, ge=0, le=10)
    Children: int = Field(1, ge=0, le=10)
    Babies: int = Field(0, ge=0, le=5)
    Meal: str = "BB"
    Country: str = "PRT"
    MarketSegment: str = "Online TA"
    DistributionChannel: str = "TA/TO"
    IsRepeatedGuest: int = Field(0, ge=0, le=1)
    PreviousCancellations: int = Field(0, ge=0, le=50)
    PreviousBookingsNotCanceled: int = Field(0, ge=0, le=100)
    ReservedRoomType: str = "A"
    DepositType: str = "No Deposit"
    Agent: str = "9"
    Company: str = "NULL"
    CustomerType: str = "Transient"
    RequiredCarParkingSpaces: int = Field(0, ge=0, le=5)
    TotalOfSpecialRequests: int = Field(1, ge=0, le=5)
    # Optional custom ADR for classification; when None, predicted ADR is used automatically
    UseCustomADR: bool = False
    CustomADR: Optional[float] = Field(None, ge=0.0, le=1000.0)


@app.get("/", response_class=HTMLResponse)
# Home page: returns the single-page GUI (index.html).
def serve_home() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/health")
def get_health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "artifacts": _artifact_status(),
    }


@app.post("/api/predict")
# Main prediction route: runs the saved models only, no retraining.
def realtime_predict(req: BookingRequest) -> Dict[str, Any]:
    """Real-time prediction across Regression, Classification, and Clustering."""
    t0 = time.perf_counter()

    if req.StaysInWeekendNights + req.StaysInWeekNights <= 0:
        raise HTTPException(status_code=400, detail="Total nights must be at least 1.")
    if req.Adults + req.Children + req.Babies <= 0:
        raise HTTPException(status_code=400, detail="Total guests must be at least 1.")

    booking = req.model_dump(exclude={"UseCustomADR", "CustomADR"})
  # Raw booking dict for the models; the custom-ADR options are only used by classification.
    month_names = [
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December",
    ]
    if booking["ArrivalDateMonth"] in month_names:
      # Clamp the day to the last day of the month (e.g. Feb 31 becomes Feb 28).
        m_num = month_names.index(booking["ArrivalDateMonth"]) + 1
        max_day = calendar.monthrange(int(booking["ArrivalDateYear"]), m_num)[1]
        if int(booking["ArrivalDateDayOfMonth"]) > max_day:
            booking["ArrivalDateDayOfMonth"] = max_day
    total_nights = req.StaysInWeekendNights + req.StaysInWeekNights

    try:
        # 1. Task A — ADR Regression
        pred_adr = float(predict_adr(booking))
        _, reg_meta = load_regression_artifact()
        reg_test = reg_meta.get("metrics", {}).get("test", {})

        # 2. Task B — IsCanceled Classification
        cls_booking = dict(booking)
        if req.UseCustomADR and req.CustomADR is not None:
            cls_booking["ADR"] = float(req.CustomADR)
            adr_source = "custom"
        else:
            cls_booking["ADR"] = pred_adr
            adr_source = "predicted"
        cls_res = predict_cancellation(cls_booking)

        # 3. Task C — Unsupervised Segment Assignment
        seg_res = assign_booking_segment(booking)
    except Exception as exc:
      # Any model or input error is sent back to the page as an HTTP 400 message.
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    est_total = round(pred_adr * total_nights, 2)

    return {
        "latency_ms": latency_ms,
        "total_nights": total_nights,
        "total_guests": req.Adults + req.Children + req.Babies,
        "regression": {
            "predicted_adr": round(pred_adr, 2),
            "estimated_total_revenue": est_total,
            "model_name": f"{reg_meta.get('model_name', 'XGBoost')} ({reg_meta.get('config', 'tuned')})",
            "test_mae": round(float(reg_test.get("MAE", 0.0)), 2),
            "test_rmse": round(float(reg_test.get("RMSE", 0.0)), 2),
            "test_r2": round(float(reg_test.get("R2", 0.0)), 4),
        },
        "classification": {
            **cls_res,
            "adr_used": round(float(cls_booking["ADR"]), 2),
            "adr_source": adr_source,
        },
        "clustering": seg_res,
    }


@app.get("/api/overview")
# Feeds the dashboard tabs: reads saved CSV/JSON results and figure paths (no training).
def get_overview() -> Dict[str, Any]:
    """Return all saved dataset stats, comparison tables, tuning configs, and figure paths."""
    global _EDA_CACHE
    if _EDA_CACHE is None and H2_PATH.exists():
        df = pd.read_csv(H2_PATH)
        clean_s = df.copy()
        for c in clean_s.columns:
            if not pd.api.types.is_numeric_dtype(clean_s[c]):
                clean_s[c] = clean_s[c].astype(str).str.strip()
        eda_dir = OUTPUTS_DIR / "EDA plots"
        eda_plots = (
            [f"/outputs/EDA plots/{p.name}" for p in sorted(eda_dir.glob("*.png"))]
            if eda_dir.exists()
            else []
        )
        _EDA_CACHE = {
            "raw_rows": int(df.shape[0]),
            "raw_cols": int(df.shape[1]),
            "duplicates": int(clean_s.duplicated().sum()),
            "missing_children": int(df["Children"].isna().sum()),
            "missing_country": int(df["Country"].isna().sum()),
            "null_agent": int((clean_s["Agent"] == "NULL").sum()),
            "null_company": int((clean_s["Company"] == "NULL").sum()),
            "adr_outliers": int((df["ADR"] >= 1000).sum()),
            "adr_mean": round(float(df["ADR"].mean()), 2),
            "adr_median": round(float(df["ADR"].median()), 2),
            "adr_max": round(float(df["ADR"].max()), 2),
            "cancel_rate_pct": round(float(df["IsCanceled"].mean() * 100.0), 2),
            "eda_plots": eda_plots,
        }

    reg_figs = [
        ("Model Comparison (Baseline vs. Tuned)", "/outputs/figures/regression_model_comparison.png"),
        ("Predicted vs. Actual ADR (Test Set)", "/outputs/figures/regression_predicted_vs_actual.png"),
        ("Residual Diagnostics", "/outputs/figures/regression_residuals.png"),
        ("Permutation Feature Importance", "/outputs/figures/regression_feature_importance.png"),
        ("Regression PCA Explained Variance", "/outputs/figures/regression_pca_explained_variance.png"),
        ("Regression Original vs. PCA Comparison", "/outputs/figures/regression_pca_comparison.png"),
    ]
    cls_figs = [
        ("Validation ROC Curves", "/outputs/figures/classification/roc_curves_validation.png"),
        ("Validation Precision-Recall Curves", "/outputs/figures/classification/pr_curves_validation.png"),
        ("Validation Confusion Matrices", "/outputs/figures/classification/confusion_matrices_validation.png"),
        ("Final Test Confusion Matrix", "/outputs/figures/classification/confusion_matrix_test.png"),
        ("Final Test ROC Curve", "/outputs/figures/classification/roc_curve_test.png"),
        ("Final Test PR Curve", "/outputs/figures/classification/pr_curve_test.png"),
    ]
    pca_lda_figs = [
        ("Classification PCA Explained Variance", "/outputs/figures/classification/pca_explained_variance.png"),
        ("Classification Original vs. PCA vs. LDA", "/outputs/figures/classification/pca_lda_comparison.png"),
        ("Regression PCA Explained Variance", "/outputs/figures/regression_pca_explained_variance.png"),
        ("Regression Original vs. PCA Comparison", "/outputs/figures/regression_pca_comparison.png"),
    ]
    cl_figs = [
        ("PCA Scree & Cumulative Variance (5 PCs = 95.1%)", "/outputs/clustering/pca_scree.png"),
        ("Baseline vs. Tuned (3 Algorithms)", "/outputs/clustering/baseline_vs_tuned.png"),
        ("K-Means Elbow & Validation Curves", "/outputs/clustering/kmeans_elbow_silhouette.png"),
        ("Agglomerative Truncated Dendrogram", "/outputs/clustering/dendrogram.png"),
        ("GMM BIC & Silhouette Curves", "/outputs/clustering/gmm_bic.png"),
        ("2D PCA Cluster Comparison (All 3 Tuned)", "/outputs/clustering/clusters_pca_2d.png"),
        ("Segment Behavioural Z-Score Heatmap", "/outputs/clustering/cluster_profile_heatmap.png"),
        ("LeadTime & Post-Hoc ADR Boxplots", "/outputs/clustering/cluster_adr_leadtime_boxplots.png"),
        ("MarketSegment Mix & Post-Hoc Outcomes", "/outputs/clustering/cluster_market_segment_bar.png"),
    ]

    def _only_existing(pairs):
        out = []
        for title, url in pairs:
            rel = url.removeprefix("/outputs/")
            if (OUTPUTS_DIR / rel).exists():
                out.append({"title": title, "url": url})
        return out

    from src.classification.train import (
        CV_SPLITS as CLS_CV_SPLITS,
        PRIMARY_METRIC as CLS_PRIMARY_METRIC,
        SEARCH_ITERATIONS as CLS_SEARCH_ITERATIONS,
        _model_specs as _cls_model_specs,
    )

    cls_search_spaces = {
        "search_method": f"RandomizedSearchCV (n_iter={CLS_SEARCH_ITERATIONS})",
        "cv_folds": CLS_CV_SPLITS,
        "optimization_metric": f"Stratified {CLS_CV_SPLITS}-fold CV {CLS_PRIMARY_METRIC.upper()} + Validation F1 decision threshold",
        "selection_rule": "Highest mean Stratified 5-fold CV F1; ties broken by lower CV std, then shorter CV wall time.",
        "models": {
            name: {
                "n_iter": CLS_SEARCH_ITERATIONS,
                "space": spec["params"],
            }
            for name, spec in _cls_model_specs().items()
        },
    }

    lgbm_search_space = {
        "search_method": "Optuna TPESampler (30 trials)",
        "cv_folds": 5,
        "optimization_metric": "5-fold CV RMSE (neg_root_mean_squared_error)",
        "space": {
            "n_estimators": "int [100..1000, step=50]",
            "learning_rate": "float [0.01..0.20, log]",
            "num_leaves": "int [15..127]",
            "max_depth": "int [4..16]",
            "min_child_samples": "int [10..100]",
            "subsample": "float [0.6..1.0]",
            "colsample_bytree": "float [0.5..1.0]",
            "reg_alpha": "float [1e-8..10.0, log]",
            "reg_lambda": "float [1e-8..10.0, log]",
        },
    }

    return {
        "artifacts": _artifact_status(),
        "eda": _EDA_CACHE or {},
        "regression": {
            "results": _df_to_clean_records(OUTPUTS_DIR / "regression_results.csv"),
            "lgbm_results": _df_to_clean_records(OUTPUTS_DIR / "regression_lgbm_comparison.csv"),
            "lgbm_history": _df_to_clean_records(OUTPUTS_DIR / "regression_lgbm_tuning_history.csv"),
            "lgbm_search_space": lgbm_search_space,
            "pca_comparison": _df_to_clean_records(OUTPUTS_DIR / "regression_pca_comparison.csv"),
            "meta": _read_json_safe(ARTIFACTS_DIR / "regression_meta.json"),
            "search_spaces": _read_json_safe(PROJECT_ROOT / "src" / "regression" / "search_spaces.json"),
            "figures": _only_existing(reg_figs),
        },
        "classification": {
            "results": _df_to_clean_records(OUTPUTS_DIR / "classification_results.csv"),
            "pca_lda_comparison": _df_to_clean_records(OUTPUTS_DIR / "classification_pca_lda_comparison.csv"),
            "error_analysis": _df_to_clean_records(OUTPUTS_DIR / "classification_error_analysis.csv"),
            "feature_audit": _df_to_clean_records(OUTPUTS_DIR / "classification_feature_audit.csv"),
            "handoff": _read_json_safe(OUTPUTS_DIR / "classification_member1_handoff.json"),
            "search_spaces": cls_search_spaces,
            "figures": _only_existing(cls_figs),
        },
        "pca_lda": {
          # Part 1 results: regression PCA and classification PCA/LDA tables from outputs/.
            "regression_pca": _df_to_clean_records(OUTPUTS_DIR / "regression_pca_comparison.csv"),
            "classification_pca_lda": _df_to_clean_records(OUTPUTS_DIR / "classification_pca_lda_comparison.csv"),
            "figures": _only_existing(pca_lda_figs),
        },
        "clustering": {
            "comparison": _df_to_clean_records(OUTPUTS_DIR / "clustering" / "clustering_comparison.csv"),
            "profiles": _df_to_clean_records(OUTPUTS_DIR / "clustering" / "cluster_profiles.csv"),
            "best_configs": _read_json_safe(OUTPUTS_DIR / "clustering" / "best_configs.json"),
            "descriptions": _read_json_safe(OUTPUTS_DIR / "clustering" / "segment_descriptions.json"),
            "pca_summary": _read_json_safe(OUTPUTS_DIR / "clustering" / "pca_summary.json"),
            "figures": _only_existing(cl_figs),
        },
    }


@app.post("/api/artifacts/rebuild/{task}")
# Refits one saved inference file on demand (classification only rebuilds its preprocessor).
def rebuild_artifact(task: str) -> Dict[str, Any]:
    """Fast-rebuild saved inference artifacts on demand from the GUI."""
    import joblib

    t0 = time.perf_counter()
    if task == "regression":
        from src.regression.data import load_regression_data
        from src.regression.train import _with_parallel_fit, build_pipeline, regression_metrics

        meta_path = ARTIFACTS_DIR / "regression_meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        data = load_regression_data()
        pipe = _with_parallel_fit(build_pipeline(meta["model_name"], data, meta["params"]))
        pipe.fit(data.X_train, data.y_train)
        meta["metrics"]["validation"] = regression_metrics(data.y_val, pipe.predict(data.X_val))
        meta["metrics"]["test"] = regression_metrics(data.y_test, pipe.predict(data.X_test))
        joblib.dump(pipe, ARTIFACTS_DIR / "regression_best.joblib", compress=3)
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        load_regression_artifact.cache_clear()
        load_regression_artifact()
        msg = f"Rebuilt regression_best.joblib (XGBoost Tuned) in {time.perf_counter() - t0:.1f}s."
    elif task == "classification":
        build_and_save_classification_preprocessor(include_country=True)
        load_classification_artifacts.cache_clear()
        load_classification_artifacts()
        msg = f"Rebuilt classification_preprocessor.joblib in {time.perf_counter() - t0:.1f}s."
    elif task == "clustering":
        from sklearn.cluster import KMeans
        from src.preprocessing.preprocessing_clustering import build_clustering_data

        X_cluster, _, _, _ = build_clustering_data(save=True)
        km = KMeans(n_clusters=5, init="k-means++", n_init=30, random_state=42).fit(X_cluster.to_numpy(dtype=float))
        joblib.dump(km, ARTIFACTS_DIR / "clustering_best.joblib")
        load_clustering_artifacts.cache_clear()
        load_clustering_artifacts()
        msg = f"Rebuilt clustering_preprocessor.joblib & clustering_best.joblib in {time.perf_counter() - t0:.1f}s."
    else:
        raise HTTPException(status_code=400, detail=f"Unknown task '{task}'.")

    return {"status": "ok", "message": msg, "artifacts": _artifact_status()}
