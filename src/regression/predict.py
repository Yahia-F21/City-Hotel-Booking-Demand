"""Predict the ADR of a new booking with the saved regression pipeline.

Nothing is trained here: the pipeline (preprocessor + model) saved by
``python src/regression/train.py`` is loaded from ``artifacts/`` and applied.

Usage (from the project root)::

    python src/regression/predict.py --input src/regression/sample_booking.json
    python src/regression/predict.py --interactive

From other code (e.g. the team app)::

    from src.regression.predict import predict_adr
    predict_adr({"LeadTime": 30, "ArrivalDateYear": 2017, ...})
"""

from __future__ import annotations

import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path

import joblib

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:  # allow "python src/regression/predict.py"
    sys.path.insert(0, str(PROJECT_ROOT))

from src.regression.features import RAW_FIELDS, booking_to_features  # noqa: E402

ARTIFACT_PATH = PROJECT_ROOT / "artifacts" / "regression_best.joblib"
META_PATH = PROJECT_ROOT / "artifacts" / "regression_meta.json"
SAMPLE_PATH = Path(__file__).resolve().parent / "sample_booking.json"


@lru_cache(maxsize=1)
def load_artifact():
    """Load the saved pipeline and its metadata once."""
    if not ARTIFACT_PATH.exists() or not META_PATH.exists():
        raise FileNotFoundError(
            "No saved regression model found in artifacts/. Create it first with:\n"
            "    python main.py train --task regression --fast"
        )
    pipeline = joblib.load(ARTIFACT_PATH)
    with open(META_PATH, encoding="utf-8") as handle:
        meta = json.load(handle)
    return pipeline, meta


def predict_adr(booking: dict) -> float:
    """Raw booking (source labels) -> predicted ADR."""
    pipeline, meta = load_artifact()
    features = booking_to_features(booking, meta["date_reference"])[meta["input_columns"]]
    return float(pipeline.predict(features)[0])


def _ask(sample: dict) -> dict:
    """Prompt for every field; pressing Enter keeps the sample value."""
    print("Enter the booking (press Enter to keep the value in brackets):")
    booking = {}
    for field in RAW_FIELDS:
        answer = input(f"  {field} [{sample.get(field, '')}]: ").strip()
        booking[field] = answer if answer else sample.get(field)
    return booking


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict ADR for one booking")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--input", type=Path, help="JSON file with one booking (source labels)")
    group.add_argument("--interactive", action="store_true", help="type the booking field by field")
    args = parser.parse_args()

    with open(SAMPLE_PATH, encoding="utf-8") as handle:
        sample = json.load(handle)
    if args.interactive:
        booking = _ask(sample)
    else:
        with open(args.input or SAMPLE_PATH, encoding="utf-8") as handle:
            booking = json.load(handle)

    try:
        adr = predict_adr(booking)
    except (ValueError, FileNotFoundError) as error:
        sys.exit(f"Error: {error}")

    _, meta = load_artifact()
    test = meta["metrics"]["test"]
    print(f"\nPredicted ADR: {adr:.2f} per night")
    print(f"Model: {meta['model_name']} ({meta['config']}), trained {meta['trained_at_utc']}")
    print(f"Typical error on unseen bookings (test set): MAE {test['MAE']:.2f}, R2 {test['R2']:.3f}")


if __name__ == "__main__":
    main()
