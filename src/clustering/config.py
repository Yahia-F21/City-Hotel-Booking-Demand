"""Configuration loader for Task C (Clustering).

Reads `config.yaml` from the project root using PyYAML when installed, and
falls back to a lightweight built-in parser for our structured YAML schema so
the pipeline stays runnable even in minimal Python environments.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config.yaml"

DEFAULT_CLUSTERING_CONFIG: Dict[str, Any] = {
    "dataset_path": "src/data/H2.csv",
    "random_state": 42,
    "drop_duplicates": True,
    "max_adr": 1000.0,
    "data_dir": "src/data/output data/Clustering data",
    "output_dir": "outputs/clustering",
    "artifacts_dir": "artifacts",
    "continuous_features": [
        "LeadTimeLog",
        "TotalNightsLog",
        "WeekendShare",
        "TotalGuests",
        "TotalOfSpecialRequests",
    ],
    "binary_features": [
        "HasKids",
        "IsRepeatedGuest",
        "HasParking",
    ],
    "categorical_features": [
        "MarketSegment",
        "CustomerType",
    ],
    "min_category_frequency": 0.01,
    "pca_variance_threshold": 0.90,
    "eval_sample_size": 10000,
    "dendrogram_sample_size": 2000,
    "min_cluster_pct": 3.0,
    "max_noise_pct": 20.0,
    "near_tie_silhouette_tol": 0.02,
    "stability_seeds": [42, 7, 13, 21, 99],
    "kmeans": {
        "baseline": {"n_clusters": 3, "init": "k-means++", "n_init": 10},
        "grid": {
            "n_clusters": [2, 3, 4, 5, 6, 7, 8, 9, 10],
            "init": ["k-means++", "random"],
            "n_init": [10, 30],
        },
    },
    "agglomerative": {
        "baseline": {"n_clusters": 3, "linkage": "ward"},
        "grid": {
            "n_clusters": [2, 3, 4, 5, 6, 7, 8, 9, 10],
            "linkage": ["ward", "complete", "average"],
        },
    },
    "gmm": {
        "baseline": {"n_components": 3, "covariance_type": "full"},
        "grid": {
            "n_components": [2, 3, 4, 5, 6, 7, 8, 9, 10],
            "covariance_type": ["full", "tied", "diag", "spherical"],
        },
    },
    "dbscan": {
        "baseline": {"eps": 0.5, "min_samples": 5},
        "grid": {
            "min_samples": [10, 20, 50, 100],
            "eps_multipliers": [0.5, 0.7, 0.85, 1.0, 1.15, 1.3, 1.5],
        },
    },
}


def _parse_scalar(raw: str) -> Any:
    text = raw.strip()
    if text == "":
        return ""
    low = text.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "none", "~"):
        return None
    if text.startswith("[") and text.endswith("]"):
        inner = text[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(part) for part in inner.split(",")]
    try:
        return ast.literal_eval(text)
    except Exception:
        return text.strip("\"'")


def _parse_simple_yaml(text: str) -> Dict[str, Any]:
    """Minimal indentation-based parser for nested mappings and lists."""
    root: Dict[str, Any] = {}
    stack: list[tuple[int, Any]] = [(-1, root)]

    lines = text.splitlines()
    for idx, raw_line in enumerate(lines):
        # Strip inline comments outside quotes
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.lstrip(" ")

        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]

        if stripped.startswith("- "):
            item = _parse_scalar(stripped[2:])
            if isinstance(parent, list):
                parent.append(item)
            continue

        if ":" not in stripped:
            continue
        key, val_part = stripped.split(":", 1)
        key = key.strip()
        val_part = val_part.strip()

        if val_part == "":
            # Peek ahead to decide whether the child is a list or a dict
            container: Any = {}
            for nxt in lines[idx + 1 :]:
                nxt_clean = nxt.split("#", 1)[0].rstrip()
                if not nxt_clean.strip():
                    continue
                if nxt_clean.lstrip(" ").startswith("- "):
                    container = []
                break
            if isinstance(parent, dict):
                parent[key] = container
                stack.append((indent, container))
        else:
            if isinstance(parent, dict):
                parent[key] = _parse_scalar(val_part)

    return root


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def load_clustering_config(config_path: Path | None = None) -> Dict[str, Any]:
    """Load the `clustering` section of `config.yaml` merged over safe defaults."""
    path = config_path or CONFIG_PATH
    cfg = dict(DEFAULT_CLUSTERING_CONFIG)

    if path.exists():
        raw_text = path.read_text(encoding="utf-8")
        try:
            import yaml  # type: ignore

            parsed = yaml.safe_load(raw_text) or {}
        except ImportError:
            parsed = _parse_simple_yaml(raw_text)

        project_section = parsed.get("project", {}) or {}
        clustering_section = parsed.get("clustering", {}) or {}
        if "dataset_path" in project_section and "dataset_path" not in clustering_section:
            clustering_section["dataset_path"] = project_section["dataset_path"]
        cfg = _deep_merge(cfg, clustering_section)

    return cfg


def resolve_project_path(rel_or_abs: str | Path) -> Path:
    """Resolve a path relative to the repository root."""
    p = Path(rel_or_abs)
    return p if p.is_absolute() else PROJECT_ROOT / p
