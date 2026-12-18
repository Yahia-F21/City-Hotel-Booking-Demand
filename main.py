"""Main unified CLI for CSE382 - City Hotel Booking Demand (Tasks A, B, and C).

Supports every requirement in CSE382 Sections 13 & 14 without opening notebooks
or editing source code:

    python main.py analyze
    python main.py train --task regression [--fast | --model lightgbm]
    python main.py train --task classification [--fast]
    python main.py tune --task all
    python main.py evaluate --task all
    python main.py cluster --view
    python main.py cluster --algorithm kmeans
    python main.py cluster --assign
    python main.py predict --task regression --input src/regression/sample_booking.json
    python main.py predict --task classification --input src/regression/sample_booking.json
    python main.py predict --task all --input src/regression/sample_booking.json
    python main.py gui [--host 127.0.0.1] [--port 8000] [--no-browser]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.clustering.config import load_clustering_config, resolve_project_path

H2_PATH = PROJECT_ROOT / "src" / "data" / "H2.csv"
SAMPLE_BOOKING_PATH = PROJECT_ROOT / "src" / "regression" / "sample_booking.json"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _prompt_with_default(prompt_text: str, default: Any, cast):
    raw = input(f"{prompt_text} [{default}]: ").strip()
    if raw == "":
        return default
    return cast(raw)


def _run_module_script(rel_script: str, extra_args: list[str] | None = None) -> None:
    cmd = [sys.executable, str(PROJECT_ROOT / rel_script)]
    if extra_args:
        cmd.extend(extra_args)
    print(f"Running: {' '.join(cmd)}")
    res = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    if res.returncode != 0:
        sys.exit(res.returncode)


def _load_booking_for_predict(args: argparse.Namespace, ask_adr: bool = False) -> Dict[str, Any]:
    with open(SAMPLE_BOOKING_PATH, encoding="utf-8") as fh:
        sample = json.load(fh)
    sample.setdefault("ADR", 125.0)
    sample.setdefault("Company", "NULL")

    if getattr(args, "interactive", False):
        print("Enter booking details (press Enter to keep the default in brackets):")
        booking: Dict[str, Any] = {}
        fields = list(sample.keys())
        if not ask_adr and "ADR" in fields:
            fields.remove("ADR")
        for field in fields:
            ans = input(f"  {field} [{sample[field]}]: ").strip()
            booking[field] = ans if ans else sample[field]
        return booking

    input_path = getattr(args, "input", None)
    if input_path:
        with open(input_path, encoding="utf-8") as fh:
            data = json.load(fh)
        return data

    return sample


# ---------------------------------------------------------------------------
# 1. `analyze` — Dataset Info & EDA Summary
# ---------------------------------------------------------------------------
def handle_analyze_command() -> None:
    if not H2_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {H2_PATH}")

    df = pd.read_csv(H2_PATH)
    clean_str = df.copy()
    for c in clean_str.columns:
        if not pd.api.types.is_numeric_dtype(clean_str[c]):
            clean_str[c] = clean_str[c].astype(str).str.strip()

    n_raw, n_cols = df.shape
    n_dups = int(clean_str.duplicated().sum())
    n_null_agent = int((clean_str["Agent"] == "NULL").sum())
    n_null_company = int((clean_str["Company"] == "NULL").sum())
    n_na_children = int(df["Children"].isna().sum())
    n_na_country = int(df["Country"].isna().sum())
    n_adr_outlier = int((df["ADR"] >= 1000).sum())
    n_zero_guests = int(((df["Adults"] + df["Children"].fillna(0) + df["Babies"]) <= 0).sum())
    n_zero_nights = int(((df["StaysInWeekendNights"] + df["StaysInWeekNights"]) <= 0).sum())

    print("=" * 78)
    print("CSE382 DATASET ANALYSIS — CITY HOTEL (H2.csv)")
    print("=" * 78)
    print(f"File Path       : {H2_PATH}")
    print(f"Raw Dimensions  : {n_raw:,} bookings x {n_cols} source variables")
    print(f"Exact Duplicates: {n_dups:,} rows ({n_dups / n_raw * 100:.1f}%)")
    print(f"Missing Values  : Children={n_na_children}, Country={n_na_country}, "
          f"Agent('NULL')={n_null_agent:,}, Company('NULL')={n_null_company:,}")
    print(f"Anomalies       : ADR>=1000={n_adr_outlier} (max={df['ADR'].max():.2f}), "
          f"ZeroGuests={n_zero_guests}, ZeroNights={n_zero_nights}")
    print(f"Target ADR      : mean={df['ADR'].mean():.2f}, median={df['ADR'].median():.2f}, "
          f"min={df['ADR'].min():.2f}, max={df['ADR'].max():.2f}")
    print(f"Target Cancel % : {df['IsCanceled'].mean() * 100:.2f}% canceled "
          f"({int(df['IsCanceled'].sum()):,} canceled / {int((df['IsCanceled'] == 0).sum()):,} not canceled)")

    eda_dir = PROJECT_ROOT / "outputs" / "EDA plots"
    if eda_dir.exists():
        plots = sorted(p.name for p in eda_dir.glob("*.png"))
        print(f"\nSaved EDA Figures ({len(plots)}) in outputs/EDA plots/:")
        for p in plots:
            print(f"  - {p}")


# ---------------------------------------------------------------------------
# 2. `train` — Train Models or Fast-Build Local Inference Artifacts
# ---------------------------------------------------------------------------
def handle_train_command(args: argparse.Namespace) -> None:
    task = args.task

    if task == "regression":
        if args.model == "lightgbm":
            _run_module_script("src/regression/lightgbm_baseline.py")
            return
        if args.fast:
            import joblib
            from src.regression.data import load_regression_data
            from src.regression.train import _with_parallel_fit, build_pipeline, regression_metrics

            meta_path = PROJECT_ROOT / "artifacts" / "regression_meta.json"
            if not meta_path.exists():
                raise FileNotFoundError(f"{meta_path} not found; run without --fast first.")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            data = load_regression_data()
            pipe = _with_parallel_fit(build_pipeline(meta["model_name"], data, meta["params"]))
            pipe.fit(data.X_train, data.y_train)
            val_m = regression_metrics(data.y_val, pipe.predict(data.X_val))
            test_m = regression_metrics(data.y_test, pipe.predict(data.X_test))
            out_path = PROJECT_ROOT / "artifacts" / "regression_best.joblib"
            joblib.dump(pipe, out_path, compress=3)
            meta["metrics"]["validation"] = val_m
            meta["metrics"]["test"] = test_m
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            print(f"Fast-fitted selected regression model ({meta['model_name']} {meta['config']}) -> {out_path}")
            print("Test metrics:", {k: round(v, 4) for k, v in test_m.items()})
            return

        extra = ["--models", args.model] if args.model and args.model != "all" else []
        _run_module_script("src/regression/train.py", extra)

    elif task == "classification":
        from src.inference.classification_inference import build_and_save_classification_preprocessor

        if args.fast:
            p = build_and_save_classification_preprocessor(include_country=True)
            print(f"Saved classification preprocessor artifact: {p}")
            return
        _run_module_script("src/classification/train.py")
        p = build_and_save_classification_preprocessor(include_country=True)
        print(f"Saved classification preprocessor artifact: {p}")

    elif task == "clustering":
        from src.preprocessing.preprocessing_clustering import build_clustering_data
        from src.clustering.run_clustering import run_clustering_experiments
        from src.clustering.interpret import interpret_clusters

        build_clustering_data(save=True)
        algos = None if (not args.model or args.model == "all") else [args.model]
        run_clustering_experiments(algorithms=algos)
        if algos is None:
            interpret_clusters()


# ---------------------------------------------------------------------------
# 3. `tune` — Inspect or Run Hyperparameter Tuning
# ---------------------------------------------------------------------------
def handle_tune_command(args: argparse.Namespace) -> None:
    task = args.task

    if args.run:
        if task == "regression":
            if args.model == "lightgbm":
                _run_module_script("src/tuning/lightgbm_tuning.py")
            else:
                extra = ["--models", args.model] if args.model and args.model != "all" else []
                _run_module_script("src/regression/train.py", extra)
        elif task == "classification":
            _run_module_script("src/classification/train.py")
        elif task == "clustering":
            from src.clustering.run_clustering import run_clustering_experiments
            algos = None if (not args.model or args.model == "all") else [args.model]
            run_clustering_experiments(algorithms=algos)
        elif task == "all":
            _run_module_script("src/regression/train.py")
            _run_module_script("src/classification/train.py")
            from src.clustering.run_clustering import run_clustering_experiments
            run_clustering_experiments(algorithms=None)
        return

    # Inspect saved hyperparameter tuning configurations & search spaces
    print("=" * 78)
    print("SAVED HYPERPARAMETER TUNING SPACES & BEST CONFIGURATIONS")
    print("=" * 78)

    if task in ("regression", "all"):
        ss_path = PROJECT_ROOT / "src" / "regression" / "search_spaces.json"
        meta_path = PROJECT_ROOT / "artifacts" / "regression_meta.json"
        lgbm_path = PROJECT_ROOT / "outputs" / "regression_lgbm_comparison.csv"
        print("\n[Task A — Regression Tuning]")
        if ss_path.exists():
            print("  Search Spaces (RandomizedSearchCV):", ss_path.name)
            ss = json.loads(ss_path.read_text(encoding="utf-8"))
            models_dict = ss.get("models", ss)
            for m_name, spec in models_dict.items():
                if isinstance(spec, dict):
                    params_keys = list((spec.get("space") or spec.get("params") or {}).keys())
                    print(f"    - {m_name:12s}: n_iter={spec.get('n_iter')}, tune_rows={spec.get('tune_rows')}, params={params_keys}")
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            print(f"  Selected Model : {meta['model_name']} ({meta['config']})")
            print(f"  Best Params    : {json.dumps(meta['params'])}")
            print(f"  Selection Rule : {meta['selection_rule']}")
        if lgbm_path.exists():
            print("\n  LightGBM (Optuna Tuning Comparison):")
            df_lgbm = pd.read_csv(lgbm_path)[["Model", "n_estimators", "ValMAE", "ValRMSE", "ValR2"]]
            print(df_lgbm.round(4).to_string(index=False))

    if task in ("classification", "all"):
        cls_path = PROJECT_ROOT / "outputs" / "classification_results.csv"
        ho_path = PROJECT_ROOT / "outputs" / "classification_member1_handoff.json"
        from src.classification.train import SEARCH_ITERATIONS as CLS_N_ITER, _model_specs as _cls_specs

        print("\n[Task B — Classification Tuning]")
        print(f"  Search Spaces (RandomizedSearchCV, n_iter={CLS_N_ITER}, Stratified 5-fold CV F1):")
        for m_name, spec in _cls_specs().items():
            print(f"    - {m_name:23s}: {json.dumps(spec['params'])}")
        if cls_path.exists():
            df_cls = pd.read_csv(cls_path)
            tuned = df_cls[(df_cls["EvaluationSplit"] == "validation") & (df_cls["Configuration"].str.contains("tuned"))]
            cols = ["Model", "Configuration", "CVF1Mean", "ValidationF1", "DecisionThreshold", "CVWallTimeSeconds", "ValidationFitTimeSeconds", "BestParams"]
            print(tuned[cols].round(4).to_string(index=False))
        if ho_path.exists():
            ho = json.loads(ho_path.read_text(encoding="utf-8"))
            tc = ho.get("tuned_classifier", {})
            print(f"  Selected Model : {tc.get('model_name')} ({tc.get('configuration')}), threshold={tc.get('threshold'):.4f}")

    if task in ("clustering", "all"):
        bc_path = PROJECT_ROOT / "outputs" / "clustering" / "best_configs.json"
        print("\n[Task C — Clustering Parameter Optimization (Unsupervised Criteria Only)]")
        if bc_path.exists():
            bc = json.loads(bc_path.read_text(encoding="utf-8"))
            for algo, info in bc.get("algorithms", {}).items():
                tm = info.get("tuned_metrics", {})
                print(
                    f"  - {algo:13s}: best={json.dumps(info.get('best_params'))} | "
                    f"Sil={tm.get('silhouette')}, DB={tm.get('davies_bouldin')}, Valid={tm.get('valid')}"
                )
            print(f"  Deployed Model : {bc.get('deployed_algorithm')}")


# ---------------------------------------------------------------------------
# 4. `evaluate` — Unified Model Comparison & PCA/LDA Evaluation View
# ---------------------------------------------------------------------------
def handle_evaluate_command(args: argparse.Namespace) -> None:
    task = args.task

    if args.run_pca_lda:
        from src.evaluation.pca_lda_comparison import run_pca_lda_comparison
        run_pca_lda_comparison()
        return

    print("=" * 78)
    print("CSE382 UNIFIED MODEL COMPARISON & EVALUATION RESULTS")
    print("=" * 78)

    if task in ("regression", "all"):
        reg_csv = PROJECT_ROOT / "outputs" / "regression_results.csv"
        lgbm_csv = PROJECT_ROOT / "outputs" / "regression_lgbm_comparison.csv"
        print("\n[Task A — Regression (Target: ADR)]")
        if reg_csv.exists():
            df_reg = pd.read_csv(reg_csv)
            cols = ["Model", "Config", "Representation", "CV_metric_mean", "Val_MAE", "Test_MAE", "Test_RMSE", "Test_R2", "TrainTimeSec", "Selected"]
            cols = [c for c in cols if c in df_reg.columns]
            print(df_reg[cols].round(4).to_string(index=False))
        if lgbm_csv.exists():
            print("\n  Additional Model — LightGBM (Baseline vs. Optuna Tuned):")
            df_l = pd.read_csv(lgbm_csv)[["Model", "ValMAE", "ValRMSE", "ValR2"]]
            print(df_l.round(4).to_string(index=False))

    if task in ("classification", "all"):
        cls_csv = PROJECT_ROOT / "outputs" / "classification_results.csv"
        print("\n[Task B — Classification (Target: IsCanceled)]")
        if cls_csv.exists():
            df_cls = pd.read_csv(cls_csv)
            cols = [
                "EvaluationSplit", "Model", "Configuration", "CVF1Mean",
                "ValidationF1", "ValidationROCAUC", "ValidationPRAUC",
                "TestAccuracy", "TestPrecision", "TestRecall", "TestF1", "TestROCAUC",
            ]
            cols = [c for c in cols if c in df_cls.columns]
            print(df_cls[cols].round(4).to_string(index=False))

    if task in ("pca_lda", "all"):
        reg_pca = PROJECT_ROOT / "outputs" / "regression_pca_comparison.csv"
        cls_pca_lda = PROJECT_ROOT / "outputs" / "classification_pca_lda_comparison.csv"
        print("\n[Section 9 — PCA & LDA Comparisons]")
        if reg_pca.exists():
            print("  Regression (Original vs. PCA 95% variance):")
            print(pd.read_csv(reg_pca).round(4).to_string(index=False))
        if cls_pca_lda.exists():
            print("\n  Classification (Original vs. PCA 90% variance vs. LDA 1 component):")
            cols = ["Model", "Representation", "FeatureCount", "CV_F1_Mean", "Val_F1", "Test_F1", "Test_ROC_AUC", "Test_PR_AUC", "FitTimeSec"]
            print(pd.read_csv(cls_pca_lda)[cols].round(4).to_string(index=False))

    if task in ("clustering", "all"):
        cl_csv = PROJECT_ROOT / "outputs" / "clustering" / "clustering_comparison.csv"
        prof_csv = PROJECT_ROOT / "outputs" / "clustering" / "cluster_profiles.csv"
        print("\n[Task C — Unsupervised Clustering (3 Algorithms, Baseline vs. Tuned)]")
        if cl_csv.exists():
            cols = ["algorithm", "version", "n_clusters", "silhouette", "davies_bouldin", "calinski_harabasz", "smallest_cluster_pct", "noise_pct", "stability_ari_mean", "valid"]
            df_cl = pd.read_csv(cl_csv)
            print(df_cl[[c for c in cols if c in df_cl.columns]].round(4).to_string(index=False))
        if prof_csv.exists():
            print("\n  Selected Model (Tuned K-Means, k=5) — Discovered Segments:")
            p_cols = ["Cluster", "SegmentName", "SharePct", "MedianLeadTime", "MedianNights", "PostHocMedianADR", "PostHocCancelRatePct"]
            print(pd.read_csv(prof_csv)[p_cols].to_string(index=False))


# ---------------------------------------------------------------------------
# 5. `predict` — Live Saved-Artifact Inference (Regression / Classification / All)
# ---------------------------------------------------------------------------
def handle_predict_command(args: argparse.Namespace) -> None:
    """Predict from saved artifacts only: ADR, cancellation and customer segment."""
    task = args.task
    booking = _load_booking_for_predict(args, ask_adr=(task == "classification"))

    print("=" * 78)
    print(f"CSE382 LIVE INFERENCE (Loaded from Saved Artifacts — Zero Retraining)")
    print("=" * 78)

    predicted_adr: float | None = None

    if task in ("regression", "all"):
        from src.regression.predict import load_artifact, predict_adr

        predicted_adr = predict_adr(booking)
        _, meta = load_artifact()
        test = meta["metrics"]["test"]
        print(f"\n[Task A — ADR Regression Prediction]")
        print(f"  Predicted ADR : EUR {predicted_adr:.2f} / night")
        print(f"  Deployed Model: {meta['model_name']} ({meta['config']}) | Test MAE={test['MAE']:.2f}, R2={test['R2']:.4f}")

    if task in ("classification", "all"):
        from src.inference.classification_inference import predict_cancellation

        cls_booking = dict(booking)
        used_pred_adr = False
        if "ADR" not in cls_booking or cls_booking["ADR"] in (None, ""):
            cls_booking["ADR"] = predicted_adr if predicted_adr is not None else 125.0
            used_pred_adr = predicted_adr is not None

        res = predict_cancellation(cls_booking)
        print(f"\n[Task B — IsCanceled Classification Prediction]")
        if used_pred_adr:
            print(f"  (Used predicted ADR = EUR {cls_booking['ADR']:.2f} as quoted booking rate)")
        print(f"  Prediction    : {res['predicted_label']} (class={res['predicted_class']})")
        print(f"  Cancel Prob.  : {res['cancel_probability'] * 100:.2f}% (decision threshold = {res['decision_threshold'] * 100:.2f}%)")
        print(f"  Deployed Model: {res['model_name']} ({res['configuration']})")

    if task in ("clustering", "all"):
        from src.inference.clustering_inference import assign_booking_segment

        seg = assign_booking_segment(booking)
        print(f"\n[Task C — Customer Segment Assignment]")
        print(f"  Assigned Group: Cluster {seg['cluster_id']} - {seg['segment_name']}")
        print(f"  Deployed Model: {seg['deployed_algorithm']} (k=5)")
        print(f"  Segment Notes : {seg['summary']}")
        if seg.get("recommendation"):
            print(f"  Hotel Action  : {seg['recommendation']}")


# ---------------------------------------------------------------------------
# 6. `cluster` — Task C Clustering CLI (Preserved Full Feature Set)
# ---------------------------------------------------------------------------
def _view_clustering_results() -> None:
    """Display saved PCA summary, model comparison, best configs, and segment profiles."""
    cfg = load_clustering_config()
    output_dir = resolve_project_path(cfg["output_dir"])

    pca_path = output_dir / "pca_summary.json"
    comp_path = output_dir / "clustering_comparison.csv"
    cfg_path = output_dir / "best_configs.json"
    prof_path = output_dir / "cluster_profiles.csv"
    desc_path = output_dir / "segment_descriptions.json"

    if not comp_path.exists():
        print(
            f"No saved clustering results found in {output_dir}.\n"
            "Run `python main.py cluster --algorithm all` first."
        )
        return

    print("=" * 76)
    print("CSE382 TASK C: SAVED CLUSTERING ANALYSIS (Loaded from Saved Outputs)")
    print("=" * 76)

    if pca_path.exists():
        pca_info = json.loads(pca_path.read_text(encoding="utf-8"))
        print(
            f"\n[1] Preprocessing & PCA Summary\n"
            f"    Rows: {pca_info['raw_rows']:,} raw -> {pca_info['cleaned_rows']:,} cleaned\n"
            f"    Encoded dims: {pca_info['encoded_dimensions']} -> "
            f"{pca_info['retained_components']} PCs "
            f"({pca_info['retained_cumulative_variance'] * 100:.2f}% cumulative variance, "
            f"threshold={pca_info['variance_threshold'] * 100:.0f}%)"
        )

    comp_df = pd.read_csv(comp_path)
    print("\n[2] Model Comparison (Baseline vs. Tuned)")
    print(comp_df.to_string(index=False))

    if cfg_path.exists():
        best_info = json.loads(cfg_path.read_text(encoding="utf-8"))
        print("\n[3] Final Model Selection")
        print(f"    Overall best algorithm : {best_info.get('overall_best_algorithm', 'N/A')}")
        print(f"    Deployed model artifact: {best_info.get('deployed_algorithm', 'N/A')}")
        print(f"    Rationale              : {best_info.get('selection_rationale', 'N/A')}")

    if prof_path.exists():
        prof_df = pd.read_csv(prof_path)
        cols = [
            "Cluster", "SegmentName", "Count", "SharePct", "MedianLeadTime", "MedianNights",
            "MeanWeekendSharePct", "MeanGuests", "HasKidsPct", "MeanSpecialRequests",
            "PostHocMedianADR", "PostHocCancelRatePct",
        ]
        cols = [c for c in cols if c in prof_df.columns]
        print("\n[4] Discovered Customer Segments (Post-Hoc ADR & Cancel Rate Excluded from Inputs)")
        print(prof_df[cols].to_string(index=False))

    if desc_path.exists():
        desc = json.loads(desc_path.read_text(encoding="utf-8"))
        print("\n[5] Segment Interpretations & Hotel Recommendations")
        for _, seg in sorted(desc.get("segments", {}).items(), key=lambda kv: int(kv[0])):
            print(f"\n  * Cluster {seg['cluster_id']} - {seg['name']} ({seg['share_pct']:.1f}%)")
            print(f"    Profile: {seg['summary']}")
            print(f"    Action : {seg['recommendation']}")


def _assign_booking_cli(args: argparse.Namespace) -> None:
    """Assign a booking to its segment using saved artifacts (no retraining)."""
    from src.inference.clustering_inference import assign_booking_segment

    provided_flags = any(
        getattr(args, field) is not None
        for field in (
            "lead_time", "weekday_nights", "weekend_nights", "adults", "children",
            "babies", "special_requests", "repeated_guest", "parking",
            "market_segment", "customer_type",
        )
    )

    if provided_flags:
        booking: Dict[str, Any] = {
            "LeadTime": args.lead_time if args.lead_time is not None else 30,
            "StaysInWeekNights": args.weekday_nights if args.weekday_nights is not None else 2,
            "StaysInWeekendNights": args.weekend_nights if args.weekend_nights is not None else 1,
            "Adults": args.adults if args.adults is not None else 2,
            "Children": args.children if args.children is not None else 0,
            "Babies": args.babies if args.babies is not None else 0,
            "IsRepeatedGuest": args.repeated_guest if args.repeated_guest is not None else 0,
            "RequiredCarParkingSpaces": args.parking if args.parking is not None else 0,
            "TotalOfSpecialRequests": args.special_requests if args.special_requests is not None else 0,
            "MarketSegment": args.market_segment or "Online TA",
            "CustomerType": args.customer_type or "Transient",
        }
    else:
        print("Enter booking details (press Enter to accept the default shown in brackets):")
        booking = {
            "LeadTime": _prompt_with_default("LeadTime (days before arrival)", 45, float),
            "StaysInWeekNights": _prompt_with_default("StaysInWeekNights", 2, int),
            "StaysInWeekendNights": _prompt_with_default("StaysInWeekendNights", 1, int),
            "Adults": _prompt_with_default("Adults", 2, int),
            "Children": _prompt_with_default("Children", 0, int),
            "Babies": _prompt_with_default("Babies", 0, int),
            "IsRepeatedGuest": _prompt_with_default("IsRepeatedGuest (0 or 1)", 0, int),
            "RequiredCarParkingSpaces": _prompt_with_default("RequiredCarParkingSpaces", 0, int),
            "TotalOfSpecialRequests": _prompt_with_default("TotalOfSpecialRequests", 1, int),
            "MarketSegment": _prompt_with_default(
                "MarketSegment (Online TA / Offline TA/TO / Direct / Groups / Corporate)",
                "Online TA",
                str,
            ),
            "CustomerType": _prompt_with_default(
                "CustomerType (Transient / Transient-Party / Contract / Group)",
                "Transient",
                str,
            ),
        }

    result = assign_booking_segment(booking)
    print("\n" + "=" * 72)
    print("BOOKING SEGMENT ASSIGNMENT (Loaded from Saved Artifacts)")
    print("=" * 72)
    print(f"Deployed Model : {result['deployed_algorithm']}")
    print(f"Assigned Group : Cluster {result['cluster_id']} - {result['segment_name']}")
    if "cluster_probabilities" in result:
        probs_str = ", ".join(f"C{k}: {v * 100:.1f}%" for k, v in result["cluster_probabilities"].items())
        print(f"Probabilities  : {probs_str}")
    print(f"Segment Profile: {result['summary']}")
    if result.get("recommendation"):
        print(f"Recommendation : {result['recommendation']}")


def handle_cluster_command(args: argparse.Namespace) -> None:
    """Dispatch `python main.py cluster ...` actions."""
    did_action = False

    if args.prepare:
        from src.preprocessing.preprocessing_clustering import build_clustering_data

        X_cluster, _, _, summary = build_clustering_data(save=True)
        print(
            f"Prepared clustering data: {X_cluster.shape[0]:,} rows x {X_cluster.shape[1]} PCs "
            f"({summary['retained_cumulative_variance'] * 100:.2f}% variance). "
            "Saved preprocessor artifact to artifacts/clustering_preprocessor.joblib."
        )
        did_action = True

    if args.algorithm:
        from src.clustering.run_clustering import run_clustering_experiments

        algos = None if args.algorithm == "all" else [args.algorithm]
        run_clustering_experiments(algorithms=algos)
        if args.algorithm == "all":
            from src.clustering.interpret import interpret_clusters

            print()
            interpret_clusters()
        did_action = True

    if args.interpret and args.algorithm != "all":
        from src.clustering.interpret import interpret_clusters

        interpret_clusters()
        did_action = True

    if args.view:
        _view_clustering_results()
        did_action = True

    if args.assign:
        _assign_booking_cli(args)
        did_action = True

    if not did_action:
        _view_clustering_results()


# ---------------------------------------------------------------------------
# 7. `gui` — Interactive Web GUI & Real-Time Prediction Server (FastAPI)
# ---------------------------------------------------------------------------
def handle_gui_command(args: argparse.Namespace) -> None:
    """Launch the FastAPI real-time prediction & analytics web GUI."""
    import threading
    import time
    import webbrowser
    import uvicorn

    url = f"http://{args.host}:{args.port}"
    print("=" * 78)
    print("CSE382 INTERACTIVE WEB GUI — CITY HOTEL BOOKING DEMAND")
    print("=" * 78)
    print(f"Serving real-time predictions & analytics at: {url}")
    print("All trained models load once from artifacts/ (zero retraining on startup).")
    print("Press Ctrl+C to stop the server.")

    if not args.no_browser:
        def _open_when_ready() -> None:
            time.sleep(1.2)
            webbrowser.open(url)
        threading.Thread(target=_open_when_ready, daemon=True).start()

    uvicorn.run("src.web.server:app", host=args.host, port=args.port, log_level="info")


# ---------------------------------------------------------------------------
# CLI Argument Parser
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    """Define every CLI sub-command and its options."""
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="CSE382 End-to-End Machine Learning CLI — City Hotel Booking Demand (H2)",
    )
    subparsers = parser.add_subparsers(dest="command")

    # analyze
    subparsers.add_parser("analyze", help="Inspect H2.csv dataset statistics, missingness, anomalies, and EDA plots.")

    # train
    train_p = subparsers.add_parser("train", help="Train models or fast-rebuild saved inference artifacts.")
    train_p.add_argument("--task", required=True, choices=["regression", "classification", "clustering"])
    train_p.add_argument("--model", default="all", help="Optional model subset (e.g., XGBoost, RandomForest, KNN, lightgbm, kmeans).")
    train_p.add_argument("--fast", action="store_true", help="Fast-fit only the selected deployed artifact from saved best params.")

    # tune
    tune_p = subparsers.add_parser("tune", help="Inspect saved hyperparameter tuning results or re-run tuning.")
    tune_p.add_argument("--task", choices=["regression", "classification", "clustering", "all"], default="all")
    tune_p.add_argument("--model", default="all", help="Optional model name when passing --run.")
    tune_p.add_argument("--run", action="store_true", help="Re-run hyperparameter optimization instead of viewing saved results.")

    # evaluate
    eval_p = subparsers.add_parser("evaluate", help="Display unified baseline-vs-tuned comparison & PCA/LDA tables.")
    eval_p.add_argument("--task", choices=["regression", "classification", "clustering", "pca_lda", "all"], default="all")
    eval_p.add_argument("--run-pca-lda", action="store_true", help="Re-run Section 9 Classification Original vs. PCA vs. LDA experiment.")

    # predict
    pred_p = subparsers.add_parser("predict", help="Run live inference on a booking using saved artifacts (zero retraining).")
    pred_p.add_argument("--task", choices=["regression", "classification", "clustering", "all"], default="all")
    pred_grp = pred_p.add_mutually_exclusive_group()
    pred_grp.add_argument("--input", type=Path, default=None, help="JSON file with one raw booking (default: sample_booking.json).")
    pred_grp.add_argument("--interactive", action="store_true", help="Enter booking fields interactively in the terminal.")

    # cluster (full Task C CLI)
    cluster_p = subparsers.add_parser("cluster", help="Run, inspect, or use Task C unsupervised clustering models.")
    cluster_p.add_argument("--prepare", action="store_true", help="Rebuild clustering datasets, PCA scree plot & preprocessor artifact.")
    cluster_p.add_argument("--algorithm", choices=["all", "kmeans", "agglomerative", "gmm"], default=None)
    cluster_p.add_argument("--interpret", action="store_true", help="Generate segment profiles, descriptions, and profiling charts.")
    cluster_p.add_argument("--view", action="store_true", help="Display saved clustering comparison, configs & segment profiles.")
    cluster_p.add_argument("--assign", action="store_true", help="Assign a new booking to a segment using saved artifacts.")
    cluster_p.add_argument("--lead-time", type=float, default=None)
    cluster_p.add_argument("--weekday-nights", type=int, default=None)
    cluster_p.add_argument("--weekend-nights", type=int, default=None)
    cluster_p.add_argument("--adults", type=int, default=None)
    cluster_p.add_argument("--children", type=int, default=None)
    cluster_p.add_argument("--babies", type=int, default=None)
    cluster_p.add_argument("--special-requests", type=int, default=None)
    cluster_p.add_argument("--repeated-guest", type=int, default=None)
    cluster_p.add_argument("--parking", type=int, default=None)
    cluster_p.add_argument("--market-segment", type=str, default=None)
    cluster_p.add_argument("--customer-type", type=str, default=None)

    # gui
    gui_p = subparsers.add_parser("gui", help="Launch the interactive FastAPI web GUI for real-time predictions & analytics.")
    gui_p.add_argument("--host", default="127.0.0.1", help="Host interface to bind (default: 127.0.0.1).")
    gui_p.add_argument("--port", type=int, default=8000, help="Port to listen on (default: 8000).")
    gui_p.add_argument("--no-browser", action="store_true", help="Do not automatically open the browser tab.")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "analyze":
        handle_analyze_command()
    elif args.command == "train":
        handle_train_command(args)
    elif args.command == "tune":
        handle_tune_command(args)
    elif args.command == "evaluate":
        handle_evaluate_command(args)
    elif args.command == "predict":
        handle_predict_command(args)
    elif args.command == "cluster":
        handle_cluster_command(args)
    elif args.command == "gui":
        handle_gui_command(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
