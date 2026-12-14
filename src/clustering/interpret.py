"""Cluster interpretation and customer-segment profiling (Task C, Phase 5).

Joins the final deployed cluster assignments back onto the cleaned unscaled H2
booking rows (`Clustering original rows.csv`) to:
1. Summarize each cluster in real business units (days, nights, guests, %, €).
2. Inspect post-hoc outcomes (`ADR`, `IsCanceled`, `PreviousCancellations`)
   that were strictly excluded from the clustering inputs.
3. Assign data-driven segment names and actionable hotel recommendations.
4. Generate interpretation figures:
   - `outputs/clustering/cluster_profile_heatmap.png`
   - `outputs/clustering/cluster_adr_leadtime_boxplots.png`
   - `outputs/clustering/cluster_market_segment_bar.png`
"""

from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.clustering.config import load_clustering_config, resolve_project_path


def _top_value(series: pd.Series) -> str:
    mode = series.dropna().mode()
    return str(mode.iloc[0]) if not mode.empty else "Unknown"


def _assign_segment_identity(
    row: pd.Series,
    overall: Dict[str, float],
    used_names: set[str],
) -> Tuple[str, str, str]:
    """Derive a clear hotel segment name, summary, and recommendation from stats."""
    kids_pct = float(row["HasKidsPct"])
    guests = float(row["MeanGuests"])
    spec_req = float(row["MeanSpecialRequests"])
    wknd_pct = float(row["MeanWeekendSharePct"])
    med_lead = float(row["MedianLeadTime"])
    med_nights = float(row["MedianNights"])
    repeat_pct = float(row["RepeatedGuestPct"])
    cancel_pct = float(row["PostHocCancelRatePct"])
    med_adr = float(row["PostHocMedianADR"])

    # Score candidate archetypes based on standout characteristics
    if kids_pct >= 30.0 or guests >= 2.8:
        base_name = "Family & Large-Party Stays"
        trait = (
            f"largest party size ({guests:.2f} guests, {kids_pct:.1f}% with children/babies), "
            f"median {med_lead:.0f}-day lead time and {med_nights:.0f}-night stays"
        )
    elif spec_req >= max(1.5, overall["MeanSpecialRequests"] * 2.0):
        base_name = "High-Engagement Custom Planners"
        trait = (
            f"heavy special-request volume ({spec_req:.2f} requests/booking vs. "
            f"{overall['MeanSpecialRequests']:.2f} overall), median {med_lead:.0f}-day lead time"
        )
    elif wknd_pct >= 55.0:
        base_name = "Short-Notice Weekend Getaways"
        trait = (
            f"weekend-dominated trips ({wknd_pct:.1f}% weekend nights), "
            f"short {med_lead:.0f}-day lead time and {med_nights:.0f}-night stays"
        )
    elif med_lead <= max(20.0, overall["MedianLeadTime"] * 0.4) and wknd_pct <= 20.0:
        base_name = "Last-Minute Weekday & Business Stays"
        trait = (
            f"very short {med_lead:.0f}-day lead time, brief {med_nights:.0f}-night weekday stays "
            f"({100.0 - wknd_pct:.1f}% weekday nights), and highest repeat-guest rate ({repeat_pct:.1f}%)"
        )
    elif repeat_pct >= max(15.0, overall["RepeatedGuestPct"] * 3.0):
        base_name = "Loyal Repeat Guests"
        trait = f"high returning-guest share ({repeat_pct:.1f}%) and {med_lead:.0f}-day lead time"
    else:
        base_name = "Advance Standard Leisure Stays"
        trait = (
            f"longest planning horizon (median {med_lead:.0f} days, {med_nights:.0f} nights), "
            f"mostly couples/adults ({guests:.2f} guests, {kids_pct:.1f}% kids) with few requests ({spec_req:.2f})"
        )

    # Guarantee unique human-readable names even if k changes
    name = base_name
    suffix = 2
    while name in used_names:
        name = f"{base_name} #{suffix}"
        suffix += 1
    used_names.add(name)

    summary = (
        f"Represents {row['SharePct']:.1f}% of bookings ({int(row['Count']):,} stays): {trait}. "
        f"Post-hoc profiling (unseen during clustering) reveals a median ADR of EUR {med_adr:.2f} "
        f"and a {cancel_pct:.1f}% cancellation rate."
    )

    # Concrete hotel business recommendation based on post-hoc risk & value
    if cancel_pct >= overall["PostHocCancelRatePct"] + 5.0 and med_adr >= overall["PostHocMedianADR"] + 15.0:
        recommendation = (
            "High revenue + high cancellation risk: introduce tiered deposit or free-cancellation "
            "cutoffs 14-30 days pre-arrival, and offer family room-bundle perks for non-refundable rates."
        )
    elif cancel_pct >= overall["PostHocCancelRatePct"] + 4.0:
        recommendation = (
            "Elevated cancellation risk on long lead times: send automated pre-arrival reconfirmation "
            "reminders and incentivize early non-refundable upgrades to protect occupancy."
        )
    elif med_adr >= overall["PostHocMedianADR"] + 10.0 and cancel_pct < overall["PostHocCancelRatePct"]:
        recommendation = (
            "High-value, reliable planners: prioritize fulfilling special requests early and target "
            "with upsells (late checkout, airport transfers, dining packages)."
        )
    elif wknd_pct >= 55.0:
        recommendation = (
            "Short-notice weekend leisure demand: promote dynamic Friday-Sunday city-break packages "
            "and direct-booking discounts during shoulder months."
        )
    else:
        recommendation = (
            "Reliable short-lead weekday guests with strong repeat behavior: enroll in a corporate/"
            "loyalty fast-track program with streamlined check-in to convert OTA bookings to Direct."
        )

    return name, summary, recommendation


def plot_profile_heatmap(df: pd.DataFrame, cluster_names: Dict[int, str], output_path: Path) -> None:
    """Plot standardized cluster means across clustering inputs + post-hoc outcomes."""
    input_cols = [
        ("LeadTime", "LeadTime (days)"),
        ("TotalNights", "TotalNights"),
        ("WeekendShare", "WeekendShare"),
        ("TotalGuests", "TotalGuests"),
        ("HasKids", "HasKids"),
        ("TotalOfSpecialRequests", "SpecialRequests"),
        ("IsRepeatedGuest", "RepeatedGuest"),
        ("HasParking", "HasParking"),
    ]
    posthoc_cols = [
        ("ADR", "ADR* (post-hoc)"),
        ("IsCanceled", "CancelRate* (post-hoc)"),
    ]
    all_pairs = input_cols + posthoc_cols
    raw_cols = [c for c, _ in all_pairs]
    pretty_cols = [lbl for _, lbl in all_pairs]

    # Z-score standardize each metric across the full dataset, then average by cluster
    z_df = pd.DataFrame(index=df.index)
    for col in raw_cols:
        std = float(df[col].std())
        z_df[col] = (df[col] - float(df[col].mean())) / (std if std > 0 else 1.0)
    z_df["Cluster"] = df["Cluster"]

    heat = z_df.groupby("Cluster")[raw_cols].mean()
    heat.columns = pretty_cols
    heat.index = [f"C{c}: {cluster_names[int(c)]}" for c in heat.index]

    fig, ax = plt.subplots(figsize=(13.5, max(4.5, 1.0 * len(heat) + 1.5)))
    sns.heatmap(
        heat,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0.0,
        linewidths=0.6,
        cbar_kws={"label": "Standardized Mean (z-score vs. dataset mean)"},
        ax=ax,
    )
    # Visual separator between clustering inputs and post-hoc outcome columns
    ax.axvline(len(input_cols), color="#111111", linewidth=2.5, linestyle="--")
    ax.set_title(
        "Cluster Behavioural Profiles (Z-Scores)  |  *Right of dashed line: Post-Hoc Outcomes (Not Clustering Inputs)",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("")
    ax.set_ylabel("")
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_adr_leadtime_boxplots(df: pd.DataFrame, cluster_names: Dict[int, str], output_path: Path) -> None:
    """Plot LeadTime (input) and ADR (post-hoc outcome) distributions per cluster."""
    plot_df = df.copy()
    clusters_sorted = sorted(plot_df["Cluster"].unique())
    short_labels = [
        f"C{c}\n" + textwrap.fill(cluster_names[int(c)], width=13)
        for c in clusters_sorted
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8))

    lead_groups = [plot_df.loc[plot_df["Cluster"] == c, "LeadTime"].to_numpy() for c in clusters_sorted]
    bp1 = ax1.boxplot(lead_groups, tick_labels=short_labels, showfliers=False, patch_artist=True)
    for patch, color in zip(bp1["boxes"], sns.color_palette("Set2", len(clusters_sorted))):
        patch.set_facecolor(color)
    ax1.set_title("LeadTime Distribution by Cluster (Clustering Input)", fontsize=11.5, fontweight="bold")
    ax1.set_ylabel("LeadTime (days)")
    ax1.tick_params(axis="x", labelsize=8.5)
    ax1.grid(True, axis="y", linestyle=":", alpha=0.6)

    adr_groups = [plot_df.loc[plot_df["Cluster"] == c, "ADR"].to_numpy() for c in clusters_sorted]
    bp2 = ax2.boxplot(adr_groups, tick_labels=short_labels, showfliers=False, patch_artist=True)
    for patch, color in zip(bp2["boxes"], sns.color_palette("Set2", len(clusters_sorted))):
        patch.set_facecolor(color)
    ax2.set_title("ADR Distribution by Cluster (Post-Hoc Outcome, Not Input)", fontsize=11.5, fontweight="bold")
    ax2.set_ylabel("Average Daily Rate (EUR)")
    ax2.tick_params(axis="x", labelsize=8.5)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.6)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_market_segment_and_outcomes(
    df: pd.DataFrame,
    profiles_df: pd.DataFrame,
    cluster_names: Dict[int, str],
    output_path: Path,
) -> None:
    """Plot 100% stacked MarketSegment composition alongside Post-Hoc Cancel Rate & ADR."""
    clusters_sorted = sorted(df["Cluster"].unique())
    labels = [f"C{c}: {cluster_names[int(c)]}" for c in clusters_sorted]

    # Group rare market segments (<2%) into "Other" for clean visualization
    seg_counts = df["MarketSegment"].value_counts(normalize=True)
    major_segs = seg_counts[seg_counts >= 0.02].index.tolist()
    seg_clean = df["MarketSegment"].where(df["MarketSegment"].isin(major_segs), "Other")

    ct = pd.crosstab(df["Cluster"], seg_clean, normalize="index").loc[clusters_sorted] * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw={"width_ratios": [1.3, 1.0]})

    ct.plot(kind="bar", stacked=True, ax=ax1, colormap="tab10", width=0.68)
    ax1.set_xticklabels([f"C{c}" for c in clusters_sorted], rotation=0)
    ax1.set_ylabel("Share of Cluster Bookings (%)")
    ax1.set_xlabel("Cluster")
    ax1.set_title("MarketSegment Mix per Cluster", fontsize=11.5, fontweight="bold")
    ax1.legend(title="MarketSegment", bbox_to_anchor=(1.01, 1.0), loc="upper left", fontsize=8.5)
    ax1.grid(True, axis="y", linestyle=":", alpha=0.5)

    # Right panel: Post-Hoc Cancellation Rate (%) vs. Median ADR
    prof_ordered = profiles_df.set_index("Cluster").loc[clusters_sorted]
    x = np.arange(len(clusters_sorted))
    bars = ax2.bar(x, prof_ordered["PostHocCancelRatePct"], color="#E45756", alpha=0.82, width=0.52, label="Cancel Rate (%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"C{c}" for c in clusters_sorted])
    ax2.set_xlabel("Cluster")
    ax2.set_ylabel("Post-Hoc Cancellation Rate (%)", color="#E45756")
    ax2.tick_params(axis="y", labelcolor="#E45756")
    ax2.set_ylim(0, max(55.0, float(prof_ordered["PostHocCancelRatePct"].max()) * 1.25))
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)

    for bar in bars:
        h = bar.get_height()
        ax2.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5)

    ax2_twin = ax2.twinx()
    ax2_twin.plot(x, prof_ordered["PostHocMedianADR"], color="#2E86AB", marker="o", linewidth=2.2, label="Median ADR (EUR)")
    ax2_twin.set_ylabel("Post-Hoc Median ADR (EUR)", color="#2E86AB")
    ax2_twin.tick_params(axis="y", labelcolor="#2E86AB")
    ax2_twin.set_ylim(0, float(prof_ordered["PostHocMedianADR"].max()) * 1.25)

    ax2.set_title("Post-Hoc Outcomes by Cluster (Unseen During Clustering)", fontsize=11.5, fontweight="bold")
    l1, lab1 = ax2.get_legend_handles_labels()
    l2, lab2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(l1 + l2, lab1 + lab2, loc="upper right", fontsize=8.5)

    # Add a compact cluster legend across the bottom
    caption = "  |  ".join(labels)
    fig.text(0.5, -0.02, caption, ha="center", fontsize=8.5, color="#333333")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def interpret_clusters(config_path: Path | None = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Generate cluster profile table, segment descriptions, and interpretation figures."""
    cfg = load_clustering_config(config_path)
    data_dir = resolve_project_path(cfg["data_dir"])
    output_dir = resolve_project_path(cfg["output_dir"])

    orig_csv = data_dir / "Clustering original rows.csv"
    assign_csv = output_dir / "cluster_assignments.csv"

    if not orig_csv.exists():
        raise FileNotFoundError(
            f"Original cleaned rows not found at {orig_csv}. "
            "Run `python main.py cluster --prepare` first."
        )
    if not assign_csv.exists():
        raise FileNotFoundError(
            f"Cluster assignments not found at {assign_csv}. "
            "Run `python main.py cluster --algorithm all` first."
        )

    df = pd.read_csv(orig_csv)
    assign = pd.read_csv(assign_csv)
    if len(df) != len(assign):
        raise ValueError(
            f"Row count mismatch: original rows ({len(df)}) != assignments ({len(assign)})."
        )

    df["Cluster"] = assign["Cluster"].astype(int)

    overall = {
        "MedianLeadTime": float(df["LeadTime"].median()),
        "MeanSpecialRequests": float(df["TotalOfSpecialRequests"].mean()),
        "RepeatedGuestPct": float(df["IsRepeatedGuest"].mean() * 100.0),
        "PostHocMedianADR": float(df["ADR"].median()),
        "PostHocCancelRatePct": float(df["IsCanceled"].mean() * 100.0),
    }

    rows: List[Dict[str, Any]] = []
    for cluster_id, grp in df.groupby("Cluster"):
        rows.append(
            {
                "Cluster": int(cluster_id),
                "Count": int(len(grp)),
                "SharePct": round(float(len(grp) / len(df) * 100.0), 2),
                "MedianLeadTime": round(float(grp["LeadTime"].median()), 1),
                "MeanLeadTime": round(float(grp["LeadTime"].mean()), 1),
                "MedianNights": round(float(grp["TotalNights"].median()), 1),
                "MeanWeekendSharePct": round(float(grp["WeekendShare"].mean() * 100.0), 1),
                "MeanGuests": round(float(grp["TotalGuests"].mean()), 2),
                "HasKidsPct": round(float(grp["HasKids"].mean() * 100.0), 1),
                "MeanSpecialRequests": round(float(grp["TotalOfSpecialRequests"].mean()), 2),
                "RepeatedGuestPct": round(float(grp["IsRepeatedGuest"].mean() * 100.0), 1),
                "HasParkingPct": round(float(grp["HasParking"].mean() * 100.0), 1),
                "TopMarketSegment": _top_value(grp["MarketSegment"]),
                "TopCustomerType": _top_value(grp["CustomerType"]),
                "PeakArrivalMonth": _top_value(grp["ArrivalDateMonth"]),
                "PostHocMedianADR": round(float(grp["ADR"].median()), 2),
                "PostHocMeanADR": round(float(grp["ADR"].mean()), 2),
                "PostHocCancelRatePct": round(float(grp["IsCanceled"].mean() * 100.0), 1),
                "PostHocMeanPrevCancellations": round(float(grp["PreviousCancellations"].mean()), 3),
            }
        )

    profiles_df = pd.DataFrame(rows).sort_values("Cluster").reset_index(drop=True)

    used_names: set[str] = set()
    cluster_names: Dict[int, str] = {}
    descriptions: Dict[str, Any] = {
        "total_bookings": int(len(df)),
        "note": "Post-hoc columns (ADR, IsCanceled, PreviousCancellations) were never used as clustering inputs.",
        "segments": {},
    }

    names_col = []
    for _, row in profiles_df.iterrows():
        cid = int(row["Cluster"])
        name, summary, rec = _assign_segment_identity(row, overall, used_names)
        names_col.append(name)
        cluster_names[cid] = name
        descriptions["segments"][str(cid)] = {
            "cluster_id": cid,
            "name": name,
            "count": int(row["Count"]),
            "share_pct": float(row["SharePct"]),
            "summary": summary,
            "recommendation": rec,
            "key_metrics": {
                "median_lead_time_days": float(row["MedianLeadTime"]),
                "median_nights": float(row["MedianNights"]),
                "mean_weekend_share_pct": float(row["MeanWeekendSharePct"]),
                "mean_guests": float(row["MeanGuests"]),
                "has_kids_pct": float(row["HasKidsPct"]),
                "mean_special_requests": float(row["MeanSpecialRequests"]),
                "repeated_guest_pct": float(row["RepeatedGuestPct"]),
                "post_hoc_median_adr": float(row["PostHocMedianADR"]),
                "post_hoc_cancel_rate_pct": float(row["PostHocCancelRatePct"]),
            },
        }

    profiles_df.insert(1, "SegmentName", names_col)

    output_dir.mkdir(parents=True, exist_ok=True)
    profiles_df.to_csv(output_dir / "cluster_profiles.csv", index=False)
    (output_dir / "segment_descriptions.json").write_text(
        json.dumps(descriptions, indent=2), encoding="utf-8"
    )

    plot_profile_heatmap(df, cluster_names, output_dir / "cluster_profile_heatmap.png")
    plot_adr_leadtime_boxplots(df, cluster_names, output_dir / "cluster_adr_leadtime_boxplots.png")
    plot_market_segment_and_outcomes(df, profiles_df, cluster_names, output_dir / "cluster_market_segment_bar.png")

    print("=" * 72)
    print("CLUSTER SEGMENT PROFILES (Real Units + Post-Hoc Outcomes)")
    print("=" * 72)
    display_cols = [
        "Cluster",
        "SegmentName",
        "Count",
        "SharePct",
        "MedianLeadTime",
        "MedianNights",
        "MeanWeekendSharePct",
        "MeanGuests",
        "HasKidsPct",
        "MeanSpecialRequests",
        "PostHocMedianADR",
        "PostHocCancelRatePct",
    ]
    print(profiles_df[display_cols].to_string(index=False))
    print("\nSaved profiles to:", output_dir / "cluster_profiles.csv")
    print("Saved segment descriptions to:", output_dir / "segment_descriptions.json")
    return profiles_df, descriptions


def main() -> None:
    interpret_clusters()


if __name__ == "__main__":
    main()
