"""Figures for the regression report (used by tune.py and run_test_set.py)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"          # categorical slots 1 and 2
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelcolor=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_comparison(results: pd.DataFrame, path: Path) -> None:
    results = results[results["Representation"] == "original"]
    results = results.assign(Config=results["Config"].replace({"reference": "baseline"}))
    models = list(results["Model"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    width = 0.38
    x = np.arange(len(models))
    panels = [("CV_metric_mean", "5-fold CV MAE (lower is better)", True),
              ("Val_R2", "Validation R² (higher is better)", False)]
    for ax, (column, title, with_err) in zip(axes, panels):
        for offset, config, color in ((-width / 2, "baseline", BLUE), (width / 2, "tuned", ORANGE)):
            values, errors = [], []
            for model in models:
                row = results[(results["Model"] == model) & (results["Config"] == config)]
                values.append(row[column].iloc[0] if not row.empty else np.nan)
                errors.append(row["CV_metric_std"].iloc[0] if (with_err and not row.empty) else 0)
            bars = ax.bar(x + offset, values, width - 0.04, color=color, label=config,
                          yerr=errors if with_err else None, ecolor=INK_2, capsize=3)
            for bar, value in zip(bars, values):
                if np.isfinite(value):
                    ax.annotate(f"{value:.2f}" if with_err else f"{value:.3f}",
                                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                                xytext=(0, 3), textcoords="offset points", ha="center",
                                fontsize=8, color=INK)
        ax.set_xticks(x, models, rotation=20, ha="right")
        ax.set_title(title, color=INK, fontsize=11, loc="left")
        _style(ax)
    axes[0].set_ylabel("MAE (ADR units)", color=INK_2)
    axes[1].set_ylim(0, 1)
    axes[0].legend(frameon=False, title=None)
    fig.suptitle("ADR regression: baseline vs tuned (LinearRegression = reference, no hyper-parameters)",
                 color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_predicted_vs_actual(name: str, y_true, y_pred, metrics: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 6))
    ax.scatter(y_true, y_pred, s=9, alpha=0.25, color=BLUE, edgecolors="none")
    lim = [0, max(np.max(y_true), np.max(y_pred)) * 1.03]
    ax.plot(lim, lim, color=INK_2, linestyle="--", linewidth=1.2, label="perfect prediction")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Actual ADR", color=INK_2)
    ax.set_ylabel("Predicted ADR", color=INK_2)
    ax.set_title(f"{name} (tuned) on the test split\nMAE {metrics['MAE']:.2f} | "
                 f"RMSE {metrics['RMSE']:.2f} | R² {metrics['R2']:.3f}",
                 color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, loc="upper left")
    _style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_residuals(name: str, y_true, y_pred, path: Path) -> None:
    residuals = np.asarray(y_true) - np.asarray(y_pred)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    axes[0].scatter(y_pred, residuals, s=9, alpha=0.25, color=BLUE, edgecolors="none")
    axes[0].axhline(0, color=INK_2, linestyle="--", linewidth=1.2)
    axes[0].set_xlabel("Predicted ADR", color=INK_2)
    axes[0].set_ylabel("Residual (actual - predicted)", color=INK_2)
    axes[0].set_title("Residuals vs predicted", color=INK, fontsize=11, loc="left")
    axes[1].hist(residuals, bins=80, color=BLUE, edgecolor="white", linewidth=0.5)
    axes[1].axvline(0, color=INK_2, linestyle="--", linewidth=1.2)
    axes[1].set_xlabel("Residual (actual - predicted)", color=INK_2)
    axes[1].set_ylabel("Bookings", color=INK_2)
    axes[1].set_title(f"Residual distribution (mean {residuals.mean():.2f}, "
                      f"median {np.median(residuals):.2f})", color=INK, fontsize=11, loc="left")
    for ax in axes:
        _style(ax)
    fig.suptitle(f"{name} (tuned) - test split residuals", color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_pca_variance(cumulative, n_keep: int, n_features: int, variance: float, path: Path) -> None:
    """Cumulative explained variance of PCA on the encoded training features."""
    fig, ax = plt.subplots(figsize=(8, 4.6))
    components = np.arange(1, len(cumulative) + 1)
    ax.plot(components, cumulative, color=BLUE, linewidth=2)
    ax.axhline(variance, color=INK_2, linestyle="--", linewidth=1)
    ax.axvline(n_keep, color=ORANGE, linestyle="--", linewidth=1.5)
    ax.annotate(f"{n_keep} components = {cumulative[n_keep - 1]:.1%} of variance",
                (n_keep, cumulative[n_keep - 1]), xytext=(10, -28), textcoords="offset points",
                color=INK, fontsize=9)
    ax.set_xlabel("Number of principal components", color=INK_2)
    ax.set_ylabel("Cumulative explained variance", color=INK_2)
    ax.set_ylim(0, 1.02)
    ax.set_title(f"PCA on the {n_features} encoded regression features (training split)",
                 color=INK, fontsize=11, loc="left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_pca_comparison(results: pd.DataFrame, path: Path) -> None:
    tuned = results[results["Config"] == "tuned"]
    models = list(tuned["Model"].unique())
    x, width = np.arange(len(models)), 0.38
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for offset, rep, color in ((-width / 2, "original", BLUE), (width / 2, "PCA", ORANGE)):
        sub = tuned[tuned["Representation"] == rep].set_index("Model").reindex(models)
        bars = ax.bar(x + offset, sub["CV_metric_mean"], width - 0.04, color=color,
                      yerr=sub["CV_metric_std"], ecolor=INK_2, capsize=3,
                      label="original features" if rep == "original" else "with PCA (95% variance)")
        for bar, value in zip(bars, sub["CV_metric_mean"]):
            ax.annotate(f"{value:.2f}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, color=INK)
    ax.set_xticks(x, models)
    ax.set_ylabel("5-fold CV MAE (lower is better)", color=INK_2)
    ax.set_title("Tuned models with and without PCA", color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)



def plot_importance(name: str, table: pd.DataFrame, path: Path, top: int = 20) -> None:
    head = table.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6.5))
    ax.barh(head["Feature"], head["Importance"], color=BLUE, height=0.7)
    ax.set_title(f"{name} (tuned): top {top} features\n{table['Kind'].iloc[0]}",
                 color=INK, fontsize=11, loc="left")
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
