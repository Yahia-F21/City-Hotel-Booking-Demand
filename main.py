"""Main CLI entry point for CSE382 - City Hotel Booking Demand.

Examples (Task C - Clustering):
    python main.py cluster --prepare
    python main.py cluster --algorithm kmeans
    python main.py cluster --algorithm all
    python main.py cluster --view
    python main.py cluster --assign
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.clustering.config import load_clustering_config, resolve_project_path


def _prompt_with_default(prompt_text: str, default: Any, cast):
    raw = input(f"{prompt_text} [{default}]: ").strip()
    if raw == "":
        return default
    return cast(raw)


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

    # Support non-interactive flag mode if any booking flag was supplied
    provided_flags = any(
        getattr(args, field) is not None
        for field in (
            "lead_time",
            "weekday_nights",
            "weekend_nights",
            "adults",
            "children",
            "babies",
            "special_requests",
            "repeated_guest",
            "parking",
            "market_segment",
            "customer_type",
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="CSE382 End-to-End Machine Learning CLI (City Hotel H2)",
    )
    subparsers = parser.add_subparsers(dest="command")

    # Task C: Clustering subcommand
    cluster_parser = subparsers.add_parser(
        "cluster",
        help="Run, inspect, or use Task C unsupervised clustering models.",
    )
    cluster_parser.add_argument(
        "--prepare",
        action="store_true",
        help="Rebuild clustering datasets, PCA scree plot, and saved preprocessor artifact.",
    )
    cluster_parser.add_argument(
        "--algorithm",
        choices=["all", "kmeans", "agglomerative", "gmm", "dbscan"],
        default=None,
        help="Run baseline + tuning for one algorithm or all four algorithms.",
    )
    cluster_parser.add_argument(
        "--interpret",
        action="store_true",
        help="Generate segment profile table, descriptions, and interpretation figures.",
    )
    cluster_parser.add_argument(
        "--view",
        action="store_true",
        help="Display saved clustering comparison, best configs, and segment profiles (no retraining).",
    )
    cluster_parser.add_argument(
        "--assign",
        action="store_true",
        help="Assign a new booking to a segment using saved artifacts (interactive or via flags).",
    )
    # Optional non-interactive booking flags for --assign
    cluster_parser.add_argument("--lead-time", type=float, default=None)
    cluster_parser.add_argument("--weekday-nights", type=int, default=None)
    cluster_parser.add_argument("--weekend-nights", type=int, default=None)
    cluster_parser.add_argument("--adults", type=int, default=None)
    cluster_parser.add_argument("--children", type=int, default=None)
    cluster_parser.add_argument("--babies", type=int, default=None)
    cluster_parser.add_argument("--special-requests", type=int, default=None)
    cluster_parser.add_argument("--repeated-guest", type=int, default=None)
    cluster_parser.add_argument("--parking", type=int, default=None)
    cluster_parser.add_argument("--market-segment", type=str, default=None)
    cluster_parser.add_argument("--customer-type", type=str, default=None)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "cluster":
        handle_cluster_command(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
