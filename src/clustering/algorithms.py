"""Baseline and systematically tuned clustering algorithms (Task C).

Covers all 4 candidate algorithms listed in CSE382 Section 10:
1. K-Means (full dataset, tuned over n_clusters, init, n_init)
2. Agglomerative Hierarchical Clustering (10k representative sample, tuned over
   n_clusters & linkage, plus truncated dendrogram linkage matrix)
3. Gaussian Mixture Model (full dataset, tuned over n_components &
   covariance_type, with BIC recorded for principled model selection)
4. DBSCAN (10k representative sample, k-distance knee detection + grid over
   eps multipliers & min_samples)

All tuning is strictly unsupervised (Silhouette / Davies-Bouldin / Calinski-
Harabasz / BIC) — target labels are never passed or inspected.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage as scipy_linkage
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors

from src.clustering.evaluation import (
    evaluate_clustering,
    measure_seed_stability,
    select_best_record,
)


def _format_params(params: Dict[str, Any]) -> str:
    return json.dumps(params, sort_keys=True)


# ---------------------------------------------------------------------------
# 1. K-Means
# ---------------------------------------------------------------------------
def run_kmeans(
    X_full: np.ndarray,
    eval_indices: np.ndarray,
    cfg: Dict[str, Any],
    precomputed_dist: np.ndarray | None = None,
) -> Dict[str, Any]:
    """Run K-Means baseline and full hyperparameter grid on the full dataset."""
    seed = int(cfg["random_state"])
    min_pct = float(cfg["min_cluster_pct"])
    max_noise = float(cfg["max_noise_pct"])
    km_cfg = cfg["kmeans"]

    # --- Baseline ---
    b_params = dict(km_cfg["baseline"])
    t0 = time.perf_counter()
    base_model = KMeans(
        n_clusters=int(b_params["n_clusters"]),
        init=str(b_params["init"]),
        n_init=int(b_params["n_init"]),
        random_state=seed,
    )
    base_labels = base_model.fit_predict(X_full)
    base_time = time.perf_counter() - t0
    base_metrics = evaluate_clustering(
        X_full,
        base_labels,
        fit_time_sec=base_time,
        eval_indices=eval_indices,
        min_cluster_pct=min_pct,
        max_noise_pct=max_noise,
        precomputed_dist=precomputed_dist,
    )
    base_metrics.update(
        {
            "algorithm": "K-Means",
            "version": "Baseline",
            "params": _format_params(b_params),
            "params_dict": b_params,
            "inertia": round(float(base_model.inertia_), 2),
            "fit_scope": f"full ({len(X_full):,})",
        }
    )

    # --- Systematic Grid Search ---
    grid = km_cfg["grid"]
    records: List[Dict[str, Any]] = []
    for k in grid["n_clusters"]:
        for init in grid["init"]:
            for n_init in grid["n_init"]:
                params = {"n_clusters": int(k), "init": str(init), "n_init": int(n_init)}
                t0 = time.perf_counter()
                model = KMeans(
                    n_clusters=params["n_clusters"],
                    init=params["init"],
                    n_init=params["n_init"],
                    random_state=seed,
                )
                labels = model.fit_predict(X_full)
                dt = time.perf_counter() - t0
                rec = evaluate_clustering(
                    X_full,
                    labels,
                    fit_time_sec=dt,
                    eval_indices=eval_indices,
                    min_cluster_pct=min_pct,
                    max_noise_pct=max_noise,
                    precomputed_dist=precomputed_dist,
                )
                rec.update(
                    {
                        "algorithm": "K-Means",
                        "version": "Tuned",
                        "params": _format_params(params),
                        "params_dict": params,
                        "inertia": round(float(model.inertia_), 2),
                        "fit_scope": f"full ({len(X_full):,})",
                    }
                )
                records.append(rec)

    best_rec = select_best_record(records)
    best_params = dict(best_rec["params_dict"])

    # Refit best model & measure multi-seed stability
    t0 = time.perf_counter()
    best_model = KMeans(
        n_clusters=best_params["n_clusters"],
        init=best_params["init"],
        n_init=best_params["n_init"],
        random_state=seed,
    )
    best_labels = best_model.fit_predict(X_full)
    best_rec = dict(best_rec)
    best_rec["fit_time_sec"] = round(time.perf_counter() - t0, 3)

    stability = measure_seed_stability(
        lambda data, s: KMeans(
            n_clusters=best_params["n_clusters"],
            init=best_params["init"],
            n_init=best_params["n_init"],
            random_state=s,
        ).fit_predict(data),
        X_full,
        seeds=cfg["stability_seeds"],
        eval_indices=eval_indices,
    )
    best_rec.update(stability)

    tuning_df = pd.DataFrame(
        [{k: v for k, v in r.items() if k != "params_dict"} for r in records]
    )

    return {
        "algorithm": "K-Means",
        "baseline": base_metrics,
        "tuned": best_rec,
        "tuning_df": tuning_df,
        "best_model": best_model,
        "best_labels_full": best_labels,
        "best_labels_eval": best_labels[eval_indices],
        "search_space": grid,
        "deployable": True,
    }


# ---------------------------------------------------------------------------
# 2. Agglomerative Hierarchical Clustering
# ---------------------------------------------------------------------------
def run_agglomerative(
    X_full: np.ndarray,
    eval_indices: np.ndarray,
    cfg: Dict[str, Any],
    precomputed_dist: np.ndarray | None = None,
) -> Dict[str, Any]:
    """Run Agglomerative baseline, tuning on the 10k sample, and dendrogram data."""
    seed = int(cfg["random_state"])
    min_pct = float(cfg["min_cluster_pct"])
    max_noise = float(cfg["max_noise_pct"])
    agg_cfg = cfg["agglomerative"]

    X_sample = X_full[eval_indices]
    sample_label = f"sample ({len(X_sample):,})"

    # --- Baseline ---
    b_params = dict(agg_cfg["baseline"])
    t0 = time.perf_counter()
    base_model = AgglomerativeClustering(
        n_clusters=int(b_params["n_clusters"]),
        linkage=str(b_params["linkage"]),
    )
    base_labels = base_model.fit_predict(X_sample)
    base_time = time.perf_counter() - t0
    base_metrics = evaluate_clustering(
        X_sample,
        base_labels,
        fit_time_sec=base_time,
        eval_indices=None,
        min_cluster_pct=min_pct,
        max_noise_pct=max_noise,
        precomputed_dist=precomputed_dist,
    )
    base_metrics.update(
        {
            "algorithm": "Agglomerative",
            "version": "Baseline",
            "params": _format_params(b_params),
            "params_dict": b_params,
            "fit_scope": sample_label,
        }
    )

    # --- Systematic Grid Search ---
    # Build each linkage hierarchy once via SciPy (mathematically identical to
    # sklearn AgglomerativeClustering with Euclidean distance) and cut at each k.
    grid = agg_cfg["grid"]
    records: List[Dict[str, Any]] = []
    for method in grid["linkage"]:
        t_tree = time.perf_counter()
        Z = scipy_linkage(X_sample, method=str(method))
        tree_time = time.perf_counter() - t_tree

        for k in grid["n_clusters"]:
            params = {"n_clusters": int(k), "linkage": str(method)}
            t_cut = time.perf_counter()
            labels = fcluster(Z, t=int(k), criterion="maxclust") - 1
            cut_time = time.perf_counter() - t_cut

            rec = evaluate_clustering(
                X_sample,
                labels,
                fit_time_sec=tree_time + cut_time,
                eval_indices=None,
                min_cluster_pct=min_pct,
                max_noise_pct=max_noise,
                precomputed_dist=precomputed_dist,
            )
            rec.update(
                {
                    "algorithm": "Agglomerative",
                    "version": "Tuned",
                    "params": _format_params(params),
                    "params_dict": params,
                    "fit_scope": sample_label,
                }
            )
            records.append(rec)

    best_rec = select_best_record(records)
    best_params = dict(best_rec["params_dict"])

    # Fit canonical sklearn estimator for the chosen best configuration
    t0 = time.perf_counter()
    best_model = AgglomerativeClustering(
        n_clusters=best_params["n_clusters"],
        linkage=best_params["linkage"],
    )
    best_labels_eval = best_model.fit_predict(X_sample)
    best_rec = dict(best_rec)
    best_rec["fit_time_sec"] = round(time.perf_counter() - t0, 3)

    # Agglomerative is deterministic on a fixed sample -> seed stability = 1.0
    best_rec["stability_ari_mean"] = 1.0
    best_rec["stability_ari_std"] = 0.0
    best_rec["stability_seeds_tested"] = 1

    # Compute linkage matrix on a clean subsample for the dendrogram plot
    dendro_n = min(int(cfg["dendrogram_sample_size"]), len(X_sample))
    rng = np.random.RandomState(seed)
    dendro_idx = np.sort(rng.choice(len(X_sample), size=dendro_n, replace=False))
    Z_dendro = scipy_linkage(X_sample[dendro_idx], method=best_params["linkage"])

    tuning_df = pd.DataFrame(
        [{k: v for k, v in r.items() if k != "params_dict"} for r in records]
    )

    return {
        "algorithm": "Agglomerative",
        "baseline": base_metrics,
        "tuned": best_rec,
        "tuning_df": tuning_df,
        "best_model": best_model,
        "best_labels_full": None,  # sample-only; cannot predict unseen rows directly
        "best_labels_eval": best_labels_eval,
        "dendrogram_linkage": Z_dendro,
        "dendrogram_sample_size": dendro_n,
        "search_space": grid,
        "deployable": False,
    }


# ---------------------------------------------------------------------------
# 3. Gaussian Mixture Model (GMM)
# ---------------------------------------------------------------------------
def run_gmm(
    X_full: np.ndarray,
    eval_indices: np.ndarray,
    cfg: Dict[str, Any],
    precomputed_dist: np.ndarray | None = None,
) -> Dict[str, Any]:
    """Run GMM baseline and grid over n_components & covariance_type on full data."""
    seed = int(cfg["random_state"])
    min_pct = float(cfg["min_cluster_pct"])
    max_noise = float(cfg["max_noise_pct"])
    gmm_cfg = cfg["gmm"]

    # --- Baseline ---
    b_params = dict(gmm_cfg["baseline"])
    t0 = time.perf_counter()
    base_model = GaussianMixture(
        n_components=int(b_params["n_components"]),
        covariance_type=str(b_params["covariance_type"]),
        reg_covar=1e-5,
        random_state=seed,
    )
    base_labels = base_model.fit_predict(X_full)
    base_time = time.perf_counter() - t0
    base_metrics = evaluate_clustering(
        X_full,
        base_labels,
        fit_time_sec=base_time,
        eval_indices=eval_indices,
        min_cluster_pct=min_pct,
        max_noise_pct=max_noise,
        precomputed_dist=precomputed_dist,
    )
    base_metrics.update(
        {
            "algorithm": "GMM",
            "version": "Baseline",
            "params": _format_params(b_params),
            "params_dict": b_params,
            "bic": round(float(base_model.bic(X_full)), 2),
            "aic": round(float(base_model.aic(X_full)), 2),
            "fit_scope": f"full ({len(X_full):,})",
        }
    )

    # --- Systematic Grid Search ---
    grid = gmm_cfg["grid"]
    records: List[Dict[str, Any]] = []
    for k in grid["n_components"]:
        for cov in grid["covariance_type"]:
            params = {"n_components": int(k), "covariance_type": str(cov)}
            t0 = time.perf_counter()
            model = GaussianMixture(
                n_components=params["n_components"],
                covariance_type=params["covariance_type"],
                reg_covar=1e-5,
                n_init=1,
                random_state=seed,
            )
            labels = model.fit_predict(X_full)
            dt = time.perf_counter() - t0
            rec = evaluate_clustering(
                X_full,
                labels,
                fit_time_sec=dt,
                eval_indices=eval_indices,
                min_cluster_pct=min_pct,
                max_noise_pct=max_noise,
                precomputed_dist=precomputed_dist,
            )
            rec.update(
                {
                    "algorithm": "GMM",
                    "version": "Tuned",
                    "params": _format_params(params),
                    "params_dict": params,
                    "bic": round(float(model.bic(X_full)), 2),
                    "aic": round(float(model.aic(X_full)), 2),
                    "fit_scope": f"full ({len(X_full):,})",
                }
            )
            records.append(rec)

    best_rec = select_best_record(records)
    best_params = dict(best_rec["params_dict"])

    t0 = time.perf_counter()
    best_model = GaussianMixture(
        n_components=best_params["n_components"],
        covariance_type=best_params["covariance_type"],
        reg_covar=1e-5,
        n_init=3,
        random_state=seed,
    )
    best_labels = best_model.fit_predict(X_full)
    best_rec = dict(best_rec)
    best_rec["fit_time_sec"] = round(time.perf_counter() - t0, 3)

    stability = measure_seed_stability(
        lambda data, s: GaussianMixture(
            n_components=best_params["n_components"],
            covariance_type=best_params["covariance_type"],
            reg_covar=1e-5,
            n_init=1,
            random_state=s,
        ).fit_predict(data),
        X_full,
        seeds=cfg["stability_seeds"],
        eval_indices=eval_indices,
    )
    best_rec.update(stability)

    tuning_df = pd.DataFrame(
        [{k: v for k, v in r.items() if k != "params_dict"} for r in records]
    )

    return {
        "algorithm": "GMM",
        "baseline": base_metrics,
        "tuned": best_rec,
        "tuning_df": tuning_df,
        "best_model": best_model,
        "best_labels_full": best_labels,
        "best_labels_eval": best_labels[eval_indices],
        "search_space": grid,
        "deployable": True,
    }


# ---------------------------------------------------------------------------
# 4. DBSCAN (with automatic k-distance knee estimation)
# ---------------------------------------------------------------------------
def _detect_kdistance_knee(sorted_distances: np.ndarray) -> Tuple[int, float]:
    """Find the knee of a monotonically increasing curve via max line distance."""
    n = len(sorted_distances)
    x = np.linspace(0.0, 1.0, n)
    y = sorted_distances.astype(float)
    y_min, y_max = float(y[0]), float(y[-1])
    if y_max <= y_min:
        return n // 2, float(y[n // 2])
    y_norm = (y - y_min) / (y_max - y_min)

    # Perpendicular distance to the diagonal from (0, 0) to (1, 1)
    # Points below the diagonal (convex elbow) have x - y_norm > 0
    diff = x - y_norm
    knee_idx = int(np.argmax(diff))
    return knee_idx, float(y[knee_idx])


def run_dbscan(
    X_full: np.ndarray,
    eval_indices: np.ndarray,
    cfg: Dict[str, Any],
    precomputed_dist: np.ndarray | None = None,
) -> Dict[str, Any]:
    """Run DBSCAN baseline and k-distance-guided eps/min_samples grid on 10k sample."""
    min_pct = float(cfg["min_cluster_pct"])
    max_noise = float(cfg["max_noise_pct"])
    db_cfg = cfg["dbscan"]

    X_sample = X_full[eval_indices]
    sample_label = f"sample ({len(X_sample):,})"

    # --- Baseline ---
    b_params = dict(db_cfg["baseline"])
    t0 = time.perf_counter()
    base_model = DBSCAN(
        eps=float(b_params["eps"]),
        min_samples=int(b_params["min_samples"]),
        n_jobs=-1,
    )
    base_labels = base_model.fit_predict(X_sample)
    base_time = time.perf_counter() - t0
    base_metrics = evaluate_clustering(
        X_sample,
        base_labels,
        fit_time_sec=base_time,
        eval_indices=None,
        min_cluster_pct=min_pct,
        max_noise_pct=max_noise,
        precomputed_dist=precomputed_dist,
    )
    base_metrics.update(
        {
            "algorithm": "DBSCAN",
            "version": "Baseline",
            "params": _format_params(b_params),
            "params_dict": b_params,
            "fit_scope": sample_label,
        }
    )

    # --- k-distance estimation & Grid Search ---
    grid = db_cfg["grid"]
    min_samples_list = [int(ms) for ms in grid["min_samples"]]
    eps_mults = [float(m) for m in grid["eps_multipliers"]]

    max_k = max(min_samples_list)
    nn = NearestNeighbors(n_neighbors=max_k, n_jobs=-1).fit(X_sample)
    all_dists, _ = nn.kneighbors(X_sample)

    kdist_curves: Dict[int, Dict[str, Any]] = {}
    records: List[Dict[str, Any]] = []

    for ms in min_samples_list:
        sorted_d = np.sort(all_dists[:, ms - 1])
        knee_idx, knee_eps = _detect_kdistance_knee(sorted_d)
        kdist_curves[ms] = {
            "sorted_distances": sorted_d,
            "knee_idx": knee_idx,
            "knee_eps": round(knee_eps, 4),
        }

        for mult in eps_mults:
            eps_val = round(float(knee_eps * mult), 4)
            if eps_val <= 0:
                continue
            params = {"eps": eps_val, "min_samples": ms}
            t0 = time.perf_counter()
            model = DBSCAN(eps=eps_val, min_samples=ms, n_jobs=-1)
            labels = model.fit_predict(X_sample)
            dt = time.perf_counter() - t0

            rec = evaluate_clustering(
                X_sample,
                labels,
                fit_time_sec=dt,
                eval_indices=None,
                min_cluster_pct=min_pct,
                max_noise_pct=max_noise,
                precomputed_dist=precomputed_dist,
            )
            rec.update(
                {
                    "algorithm": "DBSCAN",
                    "version": "Tuned",
                    "params": _format_params(params),
                    "params_dict": params,
                    "knee_eps": round(knee_eps, 4),
                    "eps_multiplier": mult,
                    "fit_scope": sample_label,
                }
            )
            records.append(rec)

    best_rec = select_best_record(records)
    best_params = dict(best_rec["params_dict"])

    t0 = time.perf_counter()
    best_model = DBSCAN(
        eps=best_params["eps"],
        min_samples=best_params["min_samples"],
        n_jobs=-1,
    )
    best_labels_eval = best_model.fit_predict(X_sample)
    best_rec = dict(best_rec)
    best_rec["fit_time_sec"] = round(time.perf_counter() - t0, 3)

    # DBSCAN is deterministic on a fixed dataset
    best_rec["stability_ari_mean"] = 1.0
    best_rec["stability_ari_std"] = 0.0
    best_rec["stability_seeds_tested"] = 1

    tuning_df = pd.DataFrame(
        [{k: v for k, v in r.items() if k != "params_dict"} for r in records]
    )

    return {
        "algorithm": "DBSCAN",
        "baseline": base_metrics,
        "tuned": best_rec,
        "tuning_df": tuning_df,
        "best_model": best_model,
        "best_labels_full": None,
        "best_labels_eval": best_labels_eval,
        "kdist_curves": kdist_curves,
        "search_space": {
            "min_samples": min_samples_list,
            "eps_multipliers": eps_mults,
            "detected_knee_eps": {str(ms): v["knee_eps"] for ms, v in kdist_curves.items()},
        },
        "deployable": False,
    }


ALGORITHM_RUNNERS = {
    "kmeans": run_kmeans,
    "agglomerative": run_agglomerative,
    "gmm": run_gmm,
    "dbscan": run_dbscan,
}
