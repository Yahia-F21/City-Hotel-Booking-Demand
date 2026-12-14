"""Preprocessing pipeline for Task C (Unsupervised Clustering).

Refactored from a top-level script into a reusable function `build_clustering_data()`
so `main.py` and modeling scripts can invoke it cleanly.

Key design choices (documented for the CSE382 Leakage Audit & Section 9/10):
1. Leakage-free input subset: excludes `IsCanceled`, `ReservationStatus`,
   `ReservationStatusDate`, `AssignedRoomType`, `BookingChanges`,
   `DaysInWaitingList`, `PreviousCancellations`, and `ADR`.
2. Balanced mixed-type scaling:
   - Continuous behaviour features -> StandardScaler
   - Binary indicator flags (HasKids, IsRepeatedGuest, HasParking) -> kept in [0, 1]
     so rare flags (~3% positive) do not explode Euclidean distance to +5.8 sigma
   - Low-cardinality categorical channels (MarketSegment, CustomerType) ->
     OneHotEncoder with rare-level grouping (`min_frequency=0.01`) and block
     down-weighting by 1 / sqrt(n_levels).
   - High-cardinality ID/geo columns (Country, Agent, Company) and uniform
     calendar parts (ArrivalDateYear/Month/Week/Day) are excluded from the
     distance space (kept in `Clustering original rows.csv` for post-hoc profiling).
3. PCA retaining >= 90% cumulative explained variance, with scree plot saved to
   `outputs/clustering/pca_scree.png`.
4. Saves reusable sklearn Pipeline (`artifacts/clustering_preprocessor.joblib`)
   for live inference without retraining.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.clustering.config import load_clustering_config, resolve_project_path
from src.features.clustering_features import (
    BlockWeightedOneHotEncoder,
    ClusteringFeatureBuilder,
)

warnings.filterwarnings("ignore", message="Found unknown categories")


def clean_h2_for_clustering(df_raw: pd.DataFrame, drop_duplicates: bool = True, max_adr: float = 1000.0) -> pd.DataFrame:
    """Clean raw H2 bookings consistently with the project's EDA findings."""
    df = df_raw.copy()

    # Strip whitespace padding from every text column (e.g. "HB      ", "       NULL")
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].astype(str).str.strip()
            df.loc[df[col].isin(["nan", "NaN", "None"]), col] = np.nan

    for nullable_id in ("Company", "Agent"):
        if nullable_id in df.columns:
            df.loc[df[nullable_id] == "NULL", nullable_id] = np.nan

    df["Children"] = pd.to_numeric(df["Children"], errors="coerce").fillna(0)
    df["Country"] = df["Country"].fillna("unknown")

    if drop_duplicates:
        df = df.drop_duplicates()

    # Remove documented invalid/extreme records
    df = df[df["ADR"] < max_adr]
    df = df[(df["Adults"] + df["Children"] + df["Babies"]) > 0]
    df = df[(df["StaysInWeekendNights"] + df["StaysInWeekNights"]) > 0]
    df = df.copy().reset_index(drop=True)

    # Helpful human-readable columns kept for post-hoc profiling (not used directly unless selected)
    df["TotalNights"] = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    df["WeekendShare"] = df["StaysInWeekendNights"] / df["TotalNights"]
    df["TotalGuests"] = df["Adults"] + df["Children"] + df["Babies"]
    df["HasKids"] = ((df["Children"] + df["Babies"]) > 0).astype(int)
    df["HasParking"] = (df["RequiredCarParkingSpaces"] > 0).astype(int)
    return df


def make_clustering_pipeline(cfg: Dict[str, Any]) -> Pipeline:
    """Construct the end-to-end clustering preprocessing + PCA sklearn Pipeline."""
    cont_cols = list(cfg["continuous_features"])
    bin_cols = list(cfg["binary_features"])
    cat_cols = list(cfg["categorical_features"])
    min_freq = float(cfg["min_category_frequency"])
    pca_var = float(cfg["pca_variance_threshold"])
    seed = int(cfg["random_state"])

    transformers = [
        ("cont", StandardScaler(), cont_cols),
        ("bin", "passthrough", bin_cols),
    ]
    for cat_col in cat_cols:
        transformers.append(
            (f"cat_{cat_col.lower()}", BlockWeightedOneHotEncoder(min_frequency=min_freq), [cat_col])
        )

    column_transformer = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return Pipeline(
        steps=[
            ("features", ClusteringFeatureBuilder()),
            ("encode_scale", column_transformer),
            ("pca", PCA(n_components=pca_var, random_state=seed)),
        ]
    )


def save_pca_scree_plot(
    full_pca: PCA,
    n_retained: int,
    variance_threshold: float,
    output_path: Path,
) -> None:
    """Save individual & cumulative PCA explained variance plot (Section 9)."""
    evr = full_pca.explained_variance_ratio_
    cum_evr = np.cumsum(evr)
    components = np.arange(1, len(evr) + 1)

    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax1.bar(
        components,
        evr * 100.0,
        color="#4C78A8",
        alpha=0.75,
        label="Individual Variance (%)",
    )
    ax1.set_xlabel("Principal Component", fontsize=11)
    ax1.set_ylabel("Individual Explained Variance (%)", color="#4C78A8", fontsize=11)
    ax1.tick_params(axis="y", labelcolor="#4C78A8")
    ax1.set_xticks(components)

    ax2 = ax1.twinx()
    ax2.plot(
        components,
        cum_evr * 100.0,
        color="#E45756",
        marker="o",
        linewidth=2,
        label="Cumulative Variance (%)",
    )
    ax2.axhline(
        variance_threshold * 100.0,
        color="#2E8B57",
        linestyle="--",
        linewidth=1.5,
        label=f"Threshold ({variance_threshold * 100:.0f}%)",
    )
    ax2.axvline(
        n_retained,
        color="#333333",
        linestyle=":",
        linewidth=1.5,
        label=f"Retained PCs = {n_retained} ({cum_evr[n_retained - 1] * 100:.1f}%)",
    )
    ax2.set_ylabel("Cumulative Explained Variance (%)", color="#E45756", fontsize=11)
    ax2.tick_params(axis="y", labelcolor="#E45756")
    ax2.set_ylim(0, 105)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=9)

    ax1.set_title("Clustering PCA Scree & Cumulative Explained Variance", fontsize=12, fontweight="bold")
    ax1.grid(True, axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def build_clustering_data(
    save: bool = True,
    config_path: Path | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Pipeline, Dict[str, Any]]:
    """Run cleaning, feature engineering, mixed scaling, and PCA for clustering.

    Returns:
        X_cluster: PCA-transformed feature DataFrame ready for clustering algorithms.
        df_clean: Aligned cleaned original rows (unscaled) for post-hoc profiling.
        pipeline: Fitted end-to-end sklearn Pipeline (saved to artifacts/).
        pca_summary: Dictionary with variance ratios and dimensions for reporting.
    """
    cfg = load_clustering_config(config_path)
    input_csv = resolve_project_path(cfg["dataset_path"])
    data_dir = resolve_project_path(cfg["data_dir"])
    output_dir = resolve_project_path(cfg["output_dir"])
    artifacts_dir = resolve_project_path(cfg["artifacts_dir"])

    if not input_csv.exists():
        raise FileNotFoundError(f"Dataset not found at {input_csv}")

    df_raw = pd.read_csv(input_csv)
    df_clean = clean_h2_for_clustering(
        df_raw,
        drop_duplicates=bool(cfg["drop_duplicates"]),
        max_adr=float(cfg["max_adr"]),
    )

    pipeline = make_clustering_pipeline(cfg)
    X_pca_arr = pipeline.fit_transform(df_clean)

    pca_step: PCA = pipeline.named_steps["pca"]
    n_retained = int(pca_step.n_components_)
    pc_cols = [f"PC{i + 1}" for i in range(n_retained)]
    X_cluster = pd.DataFrame(X_pca_arr, columns=pc_cols, index=df_clean.index)

    # Fit a full PCA on the pre-PCA encoded matrix solely to record the full scree curve
    X_encoded = pipeline.named_steps["encode_scale"].transform(
        pipeline.named_steps["features"].transform(df_clean)
    )
    full_pca = PCA(random_state=int(cfg["random_state"])).fit(X_encoded)

    pca_summary: Dict[str, Any] = {
        "raw_rows": int(len(df_raw)),
        "cleaned_rows": int(len(df_clean)),
        "encoded_dimensions": int(X_encoded.shape[1]),
        "variance_threshold": float(cfg["pca_variance_threshold"]),
        "retained_components": n_retained,
        "retained_cumulative_variance": round(float(pca_step.explained_variance_ratio_.sum()), 6),
        "retained_variance_ratios": [round(float(v), 6) for v in pca_step.explained_variance_ratio_],
        "all_variance_ratios": [round(float(v), 6) for v in full_pca.explained_variance_ratio_],
        "continuous_features": list(cfg["continuous_features"]),
        "binary_features": list(cfg["binary_features"]),
        "categorical_features": list(cfg["categorical_features"]),
    }

    if save:
        data_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)
        artifacts_dir.mkdir(parents=True, exist_ok=True)

        X_cluster.to_csv(data_dir / "Clustering data.csv", index=False)
        df_clean.to_csv(data_dir / "Clustering original rows.csv", index=False)

        joblib.dump(pipeline, artifacts_dir / "clustering_preprocessor.joblib")

        save_pca_scree_plot(
            full_pca=full_pca,
            n_retained=n_retained,
            variance_threshold=float(cfg["pca_variance_threshold"]),
            output_path=output_dir / "pca_scree.png",
        )
        (output_dir / "pca_summary.json").write_text(
            json.dumps(pca_summary, indent=2), encoding="utf-8"
        )

    return X_cluster, df_clean, pipeline, pca_summary


def main() -> None:
    X_cluster, df_clean, _, summary = build_clustering_data(save=True)
    print("Clustering preprocessing complete.")
    print(
        f"Rows: {summary['raw_rows']:,} raw -> {summary['cleaned_rows']:,} cleaned | "
        f"Features: {summary['encoded_dimensions']} encoded -> "
        f"{summary['retained_components']} PCs "
        f"({summary['retained_cumulative_variance'] * 100:.2f}% variance)"
    )
    print(f"X_cluster shape: {X_cluster.shape} | df_clean shape: {df_clean.shape}")


if __name__ == "__main__":
    main()
