"""Fair unsupervised evaluation & stability utilities for Task C (Clustering).

Key design points (CSE382 Sections 10, 11, 12):
- Every algorithm is evaluated with the exact same internal metrics on the exact
  same fixed random sample (`eval_indices`, default 10,000 rows, seed=42).
- No supervised labels (`IsCanceled`, `ADR`) are ever used to evaluate or tune.
- Configurations with degenerate tiny clusters (< min_cluster_pct) or excessive
  unassigned noise (> max_noise_pct) are flagged `Valid = False`.
- Stability is measured via pairwise Adjusted Rand Index (ARI) across multiple
  random seeds.
"""

from __future__ import annotations

from itertools import combinations
from typing import Any, Callable, Dict, Iterable, Optional

import numpy as np
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    pairwise_distances,
    silhouette_score,
)


def compute_eval_distance_matrix(X_eval: np.ndarray) -> np.ndarray:
    """Precompute the pairwise Euclidean distance matrix on the shared sample once."""
    D = pairwise_distances(X_eval, metric="euclidean").astype(np.float32, copy=False)
    np.maximum(D, 0.0, out=D)
    np.fill_diagonal(D, 0.0)
    return D


def get_eval_indices(n_samples: int, sample_size: int = 10000, random_state: int = 42) -> np.ndarray:
    """Return a deterministic, sorted index subset shared across all algorithms."""
    size = min(int(sample_size), int(n_samples))
    rng = np.random.RandomState(random_state)
    indices = rng.choice(n_samples, size=size, replace=False)
    return np.sort(indices)


def evaluate_clustering(
    X: np.ndarray,
    labels: np.ndarray,
    fit_time_sec: float = 0.0,
    eval_indices: Optional[np.ndarray] = None,
    min_cluster_pct: float = 3.0,
    max_noise_pct: float = 20.0,
    precomputed_dist: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute internal clustering metrics and validity flags.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix aligned with `labels` (either full dataset or sample).
    labels : np.ndarray
        Cluster assignments (`-1` denotes unassigned noise, if any).
    fit_time_sec : float
        Wall-clock training/fitting duration in seconds.
    eval_indices : np.ndarray | None
        Shared sample indices when `X` and `labels` cover the full dataset.
        Pass `None` when `X` and `labels` are already the shared sample.
    min_cluster_pct : float
        Minimum acceptable share (%) of the smallest non-noise cluster.
    max_noise_pct : float
        Maximum acceptable share (%) of noise points (`label == -1`).
    """
    labels_arr = np.asarray(labels)
    total_n = len(labels_arr)

    noise_mask_all = labels_arr == -1
    noise_pct = float(noise_mask_all.mean() * 100.0) if total_n > 0 else 100.0

    non_noise_all = labels_arr[~noise_mask_all]
    unique_clusters, counts = np.unique(non_noise_all, return_counts=True)
    n_clusters = int(len(unique_clusters))

    if n_clusters > 0 and total_n > 0:
        smallest_cluster_pct = float(counts.min() / total_n * 100.0)
        largest_cluster_pct = float(counts.max() / total_n * 100.0)
    else:
        smallest_cluster_pct = 0.0
        largest_cluster_pct = 0.0

    rejection_reasons = []
    if n_clusters < 2:
        rejection_reasons.append("fewer_than_2_clusters")
    if smallest_cluster_pct < min_cluster_pct:
        rejection_reasons.append(f"min_cluster<{min_cluster_pct:.1f}%")
    if noise_pct > max_noise_pct:
        rejection_reasons.append(f"noise>{max_noise_pct:.1f}%")
    valid = len(rejection_reasons) == 0

    # Slice to shared evaluation sample if evaluating full-dataset predictions
    if eval_indices is not None and len(labels_arr) > len(eval_indices):
        X_eval = X[eval_indices]
        y_eval = labels_arr[eval_indices]
    else:
        X_eval = X
        y_eval = labels_arr

    # Exclude unassigned noise points (-1), if any, when computing internal indices
    keep = y_eval != -1
    X_clean = X_eval[keep]
    y_clean = y_eval[keep]
    n_eval_clusters = len(np.unique(y_clean))

    if n_eval_clusters >= 2 and len(y_clean) > n_eval_clusters:
        if precomputed_dist is not None and len(precomputed_dist) == len(y_eval):
            D_use = precomputed_dist if keep.all() else precomputed_dist[np.ix_(keep, keep)]
            sil = float(silhouette_score(D_use, y_clean, metric="precomputed"))
        else:
            sil = float(silhouette_score(X_clean, y_clean))
        db = float(davies_bouldin_score(X_clean, y_clean))
        ch = float(calinski_harabasz_score(X_clean, y_clean))
    else:
        sil = float("nan")
        db = float("nan")
        ch = float("nan")

    return {
        "n_clusters": n_clusters,
        "silhouette": round(sil, 4) if np.isfinite(sil) else np.nan,
        "davies_bouldin": round(db, 4) if np.isfinite(db) else np.nan,
        "calinski_harabasz": round(ch, 2) if np.isfinite(ch) else np.nan,
        "smallest_cluster_pct": round(smallest_cluster_pct, 2),
        "largest_cluster_pct": round(largest_cluster_pct, 2),
        "noise_pct": round(noise_pct, 2),
        "fit_time_sec": round(float(fit_time_sec), 3),
        "valid": valid,
        "rejection_reason": "; ".join(rejection_reasons) if rejection_reasons else "",
    }


def _score_tuple(rec: Dict[str, Any]) -> tuple:
    """Ranking key implementing the pre-specified selection rule.

    1. Valid configurations outrank rejected ones.
    2. Higher Silhouette is better (rounded to 4 decimals so ties within 1e-4
       defer to Davies-Bouldin).
    3. Lower Davies-Bouldin is better.
    4. Higher Calinski-Harabasz breaks any remaining tie.
    """
    valid_flag = 1 if rec.get("valid", False) else 0
    sil = rec.get("silhouette", np.nan)
    db = rec.get("davies_bouldin", np.nan)
    ch = rec.get("calinski_harabasz", np.nan)

    has_score = 1 if np.isfinite(sil) else 0
    sil_key = round(float(sil), 4) if np.isfinite(sil) else -999.0
    db_key = -float(db) if np.isfinite(db) else -999.0
    ch_key = float(ch) if np.isfinite(ch) else -999.0
    return (valid_flag, has_score, sil_key, db_key, ch_key)


def select_best_record(records: list[Dict[str, Any]]) -> Dict[str, Any]:
    """Select the highest-ranked configuration using the unsupervised rule."""
    if not records:
        raise ValueError("Cannot select best configuration from an empty list.")
    return max(records, key=_score_tuple)


def measure_seed_stability(
    fit_predict_fn: Callable[[np.ndarray, int], np.ndarray],
    X: np.ndarray,
    seeds: Iterable[int] = (42, 7, 13, 21, 99),
    eval_indices: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Measure clustering reproducibility across random seeds via pairwise ARI."""
    seed_list = list(seeds)
    runs = []
    for seed in seed_list:
        labels = np.asarray(fit_predict_fn(X, seed))
        if eval_indices is not None and len(labels) > len(eval_indices):
            labels = labels[eval_indices]
        runs.append(labels)

    aris = [float(adjusted_rand_score(a, b)) for a, b in combinations(runs, 2)]
    return {
        "stability_ari_mean": round(float(np.mean(aris)), 4) if aris else 1.0,
        "stability_ari_std": round(float(np.std(aris)), 4) if aris else 0.0,
        "stability_seeds_tested": len(seed_list),
    }
