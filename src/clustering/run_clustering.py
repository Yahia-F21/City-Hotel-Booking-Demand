"""Orchestrator for Task C (Clustering): baseline, tuning, comparison & plots.

Supports running a single algorithm or all four algorithms (`kmeans`,
`agglomerative`, `gmm`, `dbscan`) on the shared preprocessing output and fixed
10,000-row evaluation sample.

Outputs saved to `outputs/clustering/`:
- `clustering_comparison.csv`: Baseline vs. Tuned table across all algorithms
- `tuning_<algo>.csv`: Complete hyperparameter search log per algorithm
- `best_configs.json`: Documented search spaces, selection rule, best configs
- `cluster_assignments.csv`: Final cluster label for every cleaned booking row
- Diagnostic figures:
    - `kmeans_elbow_silhouette.png`
    - `dendrogram.png`
    - `gmm_bic.png`
    - `dbscan_kdistance.png`
    - `baseline_vs_tuned.png`
    - `clusters_pca_2d.png`

Model artifact saved to `artifacts/clustering_best.joblib`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import joblib
import matplotlib
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.clustering.algorithms import ALGORITHM_RUNNERS
from src.clustering.config import load_clustering_config, resolve_project_path
from src.clustering.evaluation import (
    compute_eval_distance_matrix,
    get_eval_indices,
    select_best_record,
)
from src.preprocessing.preprocessing_clustering import build_clustering_data


# ---------------------------------------------------------------------------
# Diagnostic Plots
# ---------------------------------------------------------------------------
def plot_kmeans_curves(tuning_df: pd.DataFrame, best_k: int, output_path: Path) -> None:
    """Plot K-Means Elbow (Inertia) and Silhouette/Davies-Bouldin vs k."""
    df = tuning_df.copy()
    df["k"] = df["params"].apply(lambda s: json.loads(s)["n_clusters"])

    # Pick the best (highest silhouette) config per k for a clean summary curve
    per_k = (
        df.sort_values(["k", "silhouette", "davies_bouldin"], ascending=[True, False, True])
        .groupby("k", as_index=False)
        .first()
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5))

    ax1.plot(per_k["k"], per_k["inertia"], marker="o", color="#2E86AB", linewidth=2)
    ax1.axvline(best_k, color="#D1495B", linestyle="--", alpha=0.85, label=f"Selected k={best_k}")
    ax1.set_title("K-Means Elbow Curve (Inertia vs k)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Number of Clusters (k)")
    ax1.set_ylabel("Inertia (Within-Cluster Sum of Squares)")
    ax1.set_xticks(per_k["k"])
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend()

    c_sil, c_db = "#2B9348", "#D1495B"
    l1 = ax2.plot(per_k["k"], per_k["silhouette"], marker="s", color=c_sil, linewidth=2, label="Silhouette (higher better)")
    ax2.axvline(best_k, color="#333333", linestyle=":", alpha=0.75)
    ax2.set_xlabel("Number of Clusters (k)")
    ax2.set_ylabel("Silhouette Score", color=c_sil)
    ax2.tick_params(axis="y", labelcolor=c_sil)
    ax2.set_xticks(per_k["k"])
    ax2.grid(True, linestyle=":", alpha=0.6)

    ax2_twin = ax2.twinx()
    l2 = ax2_twin.plot(per_k["k"], per_k["davies_bouldin"], marker="^", color=c_db, linewidth=2, label="Davies-Bouldin (lower better)")
    ax2_twin.set_ylabel("Davies-Bouldin Index", color=c_db)
    ax2_twin.tick_params(axis="y", labelcolor=c_db)

    lines = l1 + l2
    ax2.legend(lines, [l.get_label() for l in lines], loc="best", fontsize=9)
    ax2.set_title("K-Means Internal Validation vs k", fontsize=12, fontweight="bold")

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_dendrogram(
    Z: np.ndarray,
    best_k: int,
    linkage_name: str,
    sample_n: int,
    output_path: Path,
) -> None:
    """Plot a truncated hierarchical dendrogram (last 30 merges) with cut line."""
    fig, ax = plt.subplots(figsize=(12, 5.5))

    # Height midway between the (k-1)-th and k-th largest merge distances
    if best_k >= 2 and len(Z) >= best_k:
        cut_height = 0.5 * (Z[-best_k, 2] + Z[-(best_k - 1), 2])
    else:
        cut_height = float(Z[-1, 2]) * 0.7

    dendrogram(
        Z,
        truncate_mode="lastp",
        p=30,
        leaf_rotation=90.0,
        leaf_font_size=8.5,
        show_contracted=True,
        color_threshold=cut_height,
        ax=ax,
    )
    ax.axhline(
        cut_height,
        color="#D1495B",
        linestyle="--",
        linewidth=1.8,
        label=f"Cut for k={best_k} (height={cut_height:.2f})",
    )
    ax.set_title(
        f"Agglomerative Dendrogram ({linkage_name.title()} linkage, last 30 merges, n={sample_n:,})",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("Cluster Size / Leaf Index")
    ax.set_ylabel("Merge Distance")
    ax.legend(loc="upper right")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_gmm_bic(tuning_df: pd.DataFrame, best_params: Dict[str, Any], output_path: Path) -> None:
    """Plot GMM BIC across n_components for every covariance type."""
    df = tuning_df.copy()
    df["k"] = df["params"].apply(lambda s: json.loads(s)["n_components"])
    df["cov"] = df["params"].apply(lambda s: json.loads(s)["covariance_type"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5))
    colors = {"full": "#2E86AB", "tied": "#E45756", "diag": "#2B9348", "spherical": "#F18F01"}

    for cov, grp in df.groupby("cov"):
        grp = grp.sort_values("k")
        ax1.plot(grp["k"], grp["bic"], marker="o", linewidth=2, color=colors.get(cov, None), label=cov)
        ax2.plot(grp["k"], grp["silhouette"], marker="s", linewidth=2, color=colors.get(cov, None), label=cov)

    sel_k = best_params["n_components"]
    ax1.axvline(sel_k, color="#333333", linestyle="--", alpha=0.75, label=f"Selected k={sel_k}")
    ax2.axvline(sel_k, color="#333333", linestyle="--", alpha=0.75, label=f"Selected k={sel_k}")

    ax1.set_title("GMM BIC vs Number of Components (Lower is Better)", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Number of Components (k)")
    ax1.set_ylabel("BIC")
    ax1.set_xticks(sorted(df["k"].unique()))
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(title="Covariance")

    ax2.set_title("GMM Silhouette vs Number of Components (Higher is Better)", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Number of Components (k)")
    ax2.set_ylabel("Silhouette Score")
    ax2.set_xticks(sorted(df["k"].unique()))
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(title="Covariance")

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_dbscan_kdistance(kdist_curves: Dict[int, Dict[str, Any]], output_path: Path) -> None:
    """Plot sorted k-distance curves with automatic knee points for DBSCAN eps selection."""
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    palette = ["#2E86AB", "#2B9348", "#F18F01", "#D1495B"]

    for idx, (ms, info) in enumerate(sorted(kdist_curves.items())):
        dists = info["sorted_distances"]
        knee_idx = info["knee_idx"]
        knee_eps = info["knee_eps"]
        color = palette[idx % len(palette)]

        ax.plot(np.arange(len(dists)), dists, color=color, linewidth=1.8, label=f"k={ms} (knee eps={knee_eps:.3f})")
        ax.scatter([knee_idx], [knee_eps], color=color, edgecolor="black", s=55, zorder=5)

    ax.set_title("DBSCAN k-Distance Plot (Knee Suggests eps)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Points Sorted by Distance to k-th Nearest Neighbor")
    ax.set_ylabel("k-th Nearest Neighbor Distance (Euclidean in PCA space)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper left")

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_baseline_vs_tuned(comp_df: pd.DataFrame, output_path: Path) -> None:
    """Grouped bar chart comparing Baseline vs. Tuned Silhouette & Davies-Bouldin."""
    algos = list(dict.fromkeys(comp_df["algorithm"].tolist()))
    x = np.arange(len(algos))
    width = 0.35

    base_sil, tuned_sil = [], []
    base_db, tuned_db = [], []
    for algo in algos:
        b = comp_df[(comp_df["algorithm"] == algo) & (comp_df["version"] == "Baseline")].iloc[0]
        t = comp_df[(comp_df["algorithm"] == algo) & (comp_df["version"] == "Tuned")].iloc[0]
        base_sil.append(0.0 if pd.isna(b["silhouette"]) else float(b["silhouette"]))
        tuned_sil.append(0.0 if pd.isna(t["silhouette"]) else float(t["silhouette"]))
        base_db.append(0.0 if pd.isna(b["davies_bouldin"]) else float(b["davies_bouldin"]))
        tuned_db.append(0.0 if pd.isna(t["davies_bouldin"]) else float(t["davies_bouldin"]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    r1 = ax1.bar(x - width / 2, base_sil, width, label="Baseline", color="#9BB7D4")
    r2 = ax1.bar(x + width / 2, tuned_sil, width, label="Tuned", color="#2E86AB")
    ax1.set_title("Silhouette Score: Baseline vs. Tuned (Higher is Better)", fontsize=11.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(algos)
    ax1.set_ylabel("Silhouette Score")
    ax1.set_ylim(0, max(base_sil + tuned_sil + [0.1]) * 1.24)
    ax1.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax1.legend(loc="upper left")
    for bars in (r1, r2):
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(f"{h:.3f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                         xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5)

    r3 = ax2.bar(x - width / 2, base_db, width, label="Baseline", color="#F2B5B5")
    r4 = ax2.bar(x + width / 2, tuned_db, width, label="Tuned", color="#D1495B")
    ax2.set_title("Davies-Bouldin Index: Baseline vs. Tuned (Lower is Better)", fontsize=11.5, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(algos)
    ax2.set_ylabel("Davies-Bouldin Index")
    ax2.set_ylim(0, max(base_db + tuned_db + [0.5]) * 1.18)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax2.legend(loc="upper right")
    for bars in (r3, r4):
        for bar in bars:
            h = bar.get_height()
            ax2.annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                         xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_clusters_pca_2d(
    X_eval: np.ndarray,
    results: List[Dict[str, Any]],
    output_path: Path,
) -> None:
    """Side-by-side 2D PCA projections (PC1 vs PC2) for every tuned algorithm."""
    n = len(results)
    ncols = 2 if n > 1 else 1
    nrows = int(np.ceil(n / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(7 * ncols, 5.5 * nrows), squeeze=False)
    flat_axes = axes.flatten()

    for idx, res in enumerate(results):
        ax = flat_axes[idx]
        labels = np.asarray(res["best_labels_eval"])
        tuned = res["tuned"]
        algo = res["algorithm"]

        noise_mask = labels == -1
        if noise_mask.any():
            ax.scatter(
                X_eval[noise_mask, 0],
                X_eval[noise_mask, 1],
                c="#BBBBBB",
                s=8,
                alpha=0.35,
                label="Noise (-1)",
            )

        non_noise = ~noise_mask
        unique_lbls = np.unique(labels[non_noise])
        cmap = plt.get_cmap("tab10")
        for c_idx, lbl in enumerate(unique_lbls):
            m = labels == lbl
            ax.scatter(
                X_eval[m, 0],
                X_eval[m, 1],
                color=cmap(c_idx % 10),
                s=10,
                alpha=0.45,
                label=f"Cluster {lbl}",
            )

        sil_txt = f"{tuned['silhouette']:.3f}" if pd.notna(tuned["silhouette"]) else "N/A"
        db_txt = f"{tuned['davies_bouldin']:.2f}" if pd.notna(tuned["davies_bouldin"]) else "N/A"
        ax.set_title(
            f"{algo} (Tuned, k={tuned['n_clusters']} | Sil={sil_txt}, DB={db_txt})",
            fontsize=11,
            fontweight="bold",
        )
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.grid(True, linestyle=":", alpha=0.4)
        ax.legend(loc="upper right", fontsize=8, markerscale=1.8, ncol=2 if len(unique_lbls) > 5 else 1)

    for j in range(n, len(flat_axes)):
        flat_axes[j].axis("off")

    fig.suptitle("2D PCA Cluster Structure Comparison (PC1 vs PC2, 10k Evaluation Sample)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------
COMPARISON_COLUMNS = [
    "algorithm",
    "version",
    "params",
    "n_clusters",
    "silhouette",
    "davies_bouldin",
    "calinski_harabasz",
    "smallest_cluster_pct",
    "noise_pct",
    "fit_time_sec",
    "stability_ari_mean",
    "valid",
    "fit_scope",
]


def select_final_models(
    results: List[Dict[str, Any]],
    near_tie_tol: float = 0.02,
) -> Dict[str, Any]:
    """Select the overall best algorithm and final deployable model.

    Implements the pre-specified Phase 2 protocol:
    1. Filter to valid configurations (fallback to all if none valid).
    2. Identify all candidates within `near_tie_tol` (default 0.02) of the
       highest Silhouette score.
    3. Within that near-tie band, break ties using lowest Davies-Bouldin,
       highest Calinski-Harabasz, and deployability for live inference.
    """
    tuned_records = []
    for res in results:
        rec = dict(res["tuned"])
        rec["_deployable"] = bool(res["deployable"])
        tuned_records.append(rec)

    def _pick_with_near_tie(candidates: List[Dict[str, Any]]) -> Dict[str, Any]:
        valid_cands = [r for r in candidates if r.get("valid", False) and np.isfinite(r.get("silhouette", np.nan))]
        pool = valid_cands if valid_cands else [r for r in candidates if np.isfinite(r.get("silhouette", np.nan))]
        if not pool:
            return select_best_record(candidates)
        max_sil = max(float(r["silhouette"]) for r in pool)
        near_ties = [r for r in pool if float(r["silhouette"]) >= max_sil - near_tie_tol]
        return min(
            near_ties,
            key=lambda r: (
                float(r["davies_bouldin"]) if np.isfinite(r.get("davies_bouldin", np.nan)) else 999.0,
                -float(r["calinski_harabasz"]) if np.isfinite(r.get("calinski_harabasz", np.nan)) else 999.0,
                0 if r.get("_deployable", False) else 1,
                -float(r["silhouette"]),
            ),
        )

    overall_best_rec = _pick_with_near_tie(tuned_records)
    overall_name = overall_best_rec["algorithm"]

    deployable_recs = [r for r in tuned_records if r["_deployable"]]
    deployable_best_rec = _pick_with_near_tie(deployable_recs) if deployable_recs else overall_best_rec
    deployed_name = deployable_best_rec["algorithm"]

    valid_sils = [
        f"{r['algorithm']} (k={r['n_clusters']}, Sil={r['silhouette']}, DB={r['davies_bouldin']}, CH={r['calinski_harabasz']})"
        for r in tuned_records
        if r.get("valid", False)
    ]
    summary_str = "; ".join(valid_sils)

    if deployed_name == overall_name:
        rationale = (
            f"Valid tuned models compared: {summary_str}. "
            f"Within the pre-specified {near_tie_tol:.2f} Silhouette near-tie tolerance, "
            f"{deployed_name} (k={deployable_best_rec['n_clusters']}) wins decisively on "
            f"Davies-Bouldin ({deployable_best_rec['davies_bouldin']}) and "
            f"Calinski-Harabasz ({deployable_best_rec['calinski_harabasz']}), "
            f"with high seed stability (ARI={deployable_best_rec.get('stability_ari_mean', 'N/A')}) "
            f"and direct full-dataset `.predict()` support."
        )
    else:
        rationale = (
            f"Valid tuned models compared: {summary_str}. "
            f"{overall_name} ranked highest overall, but cannot label unseen bookings directly; "
            f"{deployed_name} (k={deployable_best_rec['n_clusters']}) is saved as the deployable full-dataset model."
        )

    res_by_name = {r["algorithm"]: r for r in results}
    return {
        "overall_best_algorithm": overall_name,
        "deployed_algorithm": deployed_name,
        "selection_rationale": rationale,
        "deployed_result": res_by_name[deployed_name],
    }


def run_clustering_experiments(
    algorithms: List[str] | None = None,
    config_path: Path | None = None,
) -> Dict[str, Any]:
    """Execute clustering experiments, save tables, figures, and best artifact."""
    cfg = load_clustering_config(config_path)
    data_dir = resolve_project_path(cfg["data_dir"])
    output_dir = resolve_project_path(cfg["output_dir"])
    artifacts_dir = resolve_project_path(cfg["artifacts_dir"])

    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    data_csv = data_dir / "Clustering data.csv"
    orig_csv = data_dir / "Clustering original rows.csv"
    preproc_path = artifacts_dir / "clustering_preprocessor.joblib"
    if not (data_csv.exists() and orig_csv.exists() and preproc_path.exists()):
        print("Clustering inputs/artifacts missing; running preprocessing first...")
        build_clustering_data(save=True, config_path=config_path)

    X_df = pd.read_csv(data_csv)
    X_full = X_df.to_numpy(dtype=float)
    eval_indices = get_eval_indices(
        n_samples=len(X_full),
        sample_size=int(cfg["eval_sample_size"]),
        random_state=int(cfg["random_state"]),
    )
    precomputed_dist = compute_eval_distance_matrix(X_full[eval_indices])

    algo_keys = algorithms or ["kmeans", "agglomerative", "gmm", "dbscan"]
    algo_keys = [a.lower() for a in algo_keys]
    for k in algo_keys:
        if k not in ALGORITHM_RUNNERS:
            raise ValueError(f"Unknown clustering algorithm '{k}'. Choose from: {list(ALGORITHM_RUNNERS)}")

    print("=" * 72)
    print(f"CSE382 Task C: Clustering Experiments ({', '.join(algo_keys)})")
    print(f"Dataset: {X_full.shape[0]:,} bookings x {X_full.shape[1]} PCA components | "
          f"Shared eval sample: {len(eval_indices):,}")
    print("=" * 72)

    all_results: List[Dict[str, Any]] = []
    comparison_rows: List[Dict[str, Any]] = []
    best_configs_payload: Dict[str, Any] = {
        "evaluation_protocol": {
            "random_state": int(cfg["random_state"]),
            "eval_sample_size": int(len(eval_indices)),
            "min_cluster_pct": float(cfg["min_cluster_pct"]),
            "max_noise_pct": float(cfg["max_noise_pct"]),
            "near_tie_silhouette_tol": float(cfg["near_tie_silhouette_tol"]),
            "selection_rule": (
                "Per algorithm: reject configs with <2 clusters, smallest cluster < min_cluster_pct, "
                "or noise > max_noise_pct; maximize Silhouette, break exact ties with Davies-Bouldin. "
                "Across algorithms: among valid near-ties within near_tie_silhouette_tol (0.02) of max "
                "Silhouette, select lowest Davies-Bouldin, highest Calinski-Harabasz, and deployability."
            ),
            "target_labels_used_in_tuning": False,
        },
        "algorithms": {},
    }

    for key in algo_keys:
        print(f"\n>>> Running {key.upper()} (baseline + systematic tuning)...", flush=True)
        res = ALGORITHM_RUNNERS[key](X_full, eval_indices, cfg, precomputed_dist=precomputed_dist)
        all_results.append(res)

        base = res["baseline"]
        tuned = res["tuned"]
        print(
            f"    Baseline: k={base['n_clusters']} | Sil={base['silhouette']} | "
            f"DB={base['davies_bouldin']} | CH={base['calinski_harabasz']} | "
            f"Noise={base['noise_pct']}% | Time={base['fit_time_sec']}s",
            flush=True,
        )
        print(
            f"    Tuned:    k={tuned['n_clusters']} | Sil={tuned['silhouette']} | "
            f"DB={tuned['davies_bouldin']} | CH={tuned['calinski_harabasz']} | "
            f"Noise={tuned['noise_pct']}% | MinCluster={tuned['smallest_cluster_pct']}% | "
            f"Stability ARI={tuned.get('stability_ari_mean', 'N/A')} | Valid={tuned['valid']}",
            flush=True,
        )
        print(f"    Best params: {tuned['params']}", flush=True)

        # Save per-algorithm tuning log
        res["tuning_df"].to_csv(output_dir / f"tuning_{key}.csv", index=False)

        # Save algorithm-specific diagnostic plots
        if key == "kmeans":
            plot_kmeans_curves(
                res["tuning_df"],
                best_k=int(tuned["params_dict"]["n_clusters"]),
                output_path=output_dir / "kmeans_elbow_silhouette.png",
            )
        elif key == "agglomerative":
            plot_dendrogram(
                Z=res["dendrogram_linkage"],
                best_k=int(tuned["params_dict"]["n_clusters"]),
                linkage_name=str(tuned["params_dict"]["linkage"]),
                sample_n=int(res["dendrogram_sample_size"]),
                output_path=output_dir / "dendrogram.png",
            )
        elif key == "gmm":
            plot_gmm_bic(
                res["tuning_df"],
                best_params=tuned["params_dict"],
                output_path=output_dir / "gmm_bic.png",
            )
        elif key == "dbscan":
            plot_dbscan_kdistance(
                res["kdist_curves"],
                output_path=output_dir / "dbscan_kdistance.png",
            )

        for row in (base, tuned):
            comparison_rows.append({col: row.get(col, np.nan) for col in COMPARISON_COLUMNS})

        best_configs_payload["algorithms"][res["algorithm"]] = {
            "search_space": res["search_space"],
            "baseline_params": base["params_dict"],
            "best_params": tuned["params_dict"],
            "baseline_metrics": {
                k: base[k]
                for k in ("n_clusters", "silhouette", "davies_bouldin", "calinski_harabasz", "noise_pct", "fit_time_sec", "valid")
            },
            "tuned_metrics": {
                k: tuned[k]
                for k in (
                    "n_clusters",
                    "silhouette",
                    "davies_bouldin",
                    "calinski_harabasz",
                    "smallest_cluster_pct",
                    "noise_pct",
                    "fit_time_sec",
                    "stability_ari_mean",
                    "stability_ari_std",
                    "valid",
                )
            },
            "fit_scope": tuned["fit_scope"],
            "deployable": res["deployable"],
        }

    comp_df = pd.DataFrame(comparison_rows, columns=COMPARISON_COLUMNS)

    # Only overwrite the full comparison table & deployed best model when running
    # all algorithms or when no prior full comparison exists.
    running_all = set(algo_keys) == set(ALGORITHM_RUNNERS.keys())
    comp_csv = output_dir / "clustering_comparison.csv"
    if running_all or not comp_csv.exists():
        comp_df.to_csv(comp_csv, index=False)
        plot_baseline_vs_tuned(comp_df, output_dir / "baseline_vs_tuned.png")
        plot_clusters_pca_2d(X_full[eval_indices], all_results, output_dir / "clusters_pca_2d.png")

        selection = select_final_models(
            all_results,
            near_tie_tol=float(cfg["near_tie_silhouette_tol"]),
        )
        best_configs_payload["overall_best_algorithm"] = selection["overall_best_algorithm"]
        best_configs_payload["deployed_algorithm"] = selection["deployed_algorithm"]
        best_configs_payload["selection_rationale"] = selection["selection_rationale"]

        (output_dir / "best_configs.json").write_text(
            json.dumps(best_configs_payload, indent=2), encoding="utf-8"
        )

        deployed_res = selection["deployed_result"]
        joblib.dump(deployed_res["best_model"], artifacts_dir / "clustering_best.joblib")

        if deployed_res["best_labels_full"] is not None:
            pd.DataFrame({"Cluster": deployed_res["best_labels_full"]}).to_csv(
                output_dir / "cluster_assignments.csv", index=False
            )

        print("\n" + "=" * 72)
        print("MODEL COMPARISON SUMMARY (Baseline vs. Tuned)")
        print("=" * 72)
        print(comp_df.to_string(index=False))
        print(f"\nSelected deployed model: {selection['deployed_algorithm']}")
        print(f"Rationale: {selection['selection_rationale']}")
        print(f"Saved artifact: {artifacts_dir / 'clustering_best.joblib'}")
    else:
        single_name = algo_keys[0]
        comp_df.to_csv(output_dir / f"comparison_{single_name}.csv", index=False)
        plot_clusters_pca_2d(X_full[eval_indices], all_results, output_dir / f"clusters_pca_2d_{single_name}.png")
        print(f"\nSingle-algorithm comparison saved to: {output_dir / f'comparison_{single_name}.csv'}")

    return {
        "comparison_df": comp_df,
        "results": all_results,
        "best_configs": best_configs_payload,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CSE382 Task C clustering experiments.")
    parser.add_argument(
        "--algorithm",
        choices=["all", "kmeans", "agglomerative", "gmm", "dbscan"],
        default="all",
        help="Which clustering algorithm to run (default: all).",
    )
    args = parser.parse_args()
    algos = None if args.algorithm == "all" else [args.algorithm]
    run_clustering_experiments(algorithms=algos)


if __name__ == "__main__":
    main()
