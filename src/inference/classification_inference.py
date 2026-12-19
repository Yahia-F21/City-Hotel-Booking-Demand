"""Artifact-only inference utilities for Task B (IsCanceled Classification).

Loads the saved fitted classification preprocessor (`artifacts/classification_preprocessor.joblib`)
and tuned classifier (`artifacts/classification_best.joblib`) without retraining,
satisfying CSE382 Section 5 & Section 13.

How a raw booking becomes a prediction (no retraining):
    1. booking_to_classification_frame() fills missing fields from SAMPLE_BOOKING,
       cleans the values and builds the engineered features (log lead time,
       month sin/cos, total nights, total guests, price estimate, ...).
    2. The saved preprocessor (scaling + one-hot encoding, fitted on the
       training rows only) turns that row into model-ready numbers.
    3. The columns are put in the same order the classifier was trained on.
    4. The saved classifier gives a cancellation probability, which is compared
       with the tuned decision threshold to give the final label.

# --fast only rebuilds the saved preprocessor (artifacts/classification_preprocessor.joblib).
# Without --fast, the classifier is trained first (src/classification/train.py).
"""

from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.classification.data import (
    BASE_NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    RANDOM_STATE,
    TARGET,
    TEST_SIZE,
    VALIDATION_SIZE,
    _clean_and_engineer,
    _make_preprocessor,
)

MODEL_ARTIFACT_PATH = PROJECT_ROOT / "artifacts" / "classification_best.joblib"
PREPROCESSOR_ARTIFACT_PATH = PROJECT_ROOT / "artifacts" / "classification_preprocessor.joblib"
HANDOFF_PATH = PROJECT_ROOT / "outputs" / "classification_member1_handoff.json"

MONTHS = [
    # Month names in order; a name's position gives its month number (1-12).
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]

SAMPLE_BOOKING: Dict[str, Any] = {
    # Default value for every raw field; anything the caller leaves out is filled from here.
    "LeadTime": 45,
    "ArrivalDateYear": 2017,
    "ArrivalDateMonth": "August",
    "StaysInWeekendNights": 1,
    "StaysInWeekNights": 2,
    "Adults": 2,
    "Children": 1,
    "Babies": 0,
    "Meal": "BB",
    "Country": "PRT",
    "MarketSegment": "Online TA",
    "DistributionChannel": "TA/TO",
    "IsRepeatedGuest": 0,
    "PreviousCancellations": 0,
    "PreviousBookingsNotCanceled": 0,
    "ReservedRoomType": "A",
    "DepositType": "No Deposit",
    "Agent": "9",
    "Company": "NULL",
    "CustomerType": "Transient",
    "ADR": 125.0,
    "RequiredCarParkingSpaces": 0,
    "TotalOfSpecialRequests": 1,
}


def build_and_save_classification_preprocessor(include_country: bool = True) -> Path:
    """Fit the classification ColumnTransformer on training rows only and save it."""
    data = _clean_and_engineer()
    numeric_features = BASE_NUMERIC_FEATURES + ["ADR", "EstTotalPrice"]
    categorical_features = list(CATEGORICAL_FEATURES)
    if not include_country:
        categorical_features.remove("Country")

    X = data[numeric_features + categorical_features]
    y = data[TARGET].astype(int)

    X_train, _, _, _ = train_test_split(
        X,
        y,
        test_size=VALIDATION_SIZE + TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    preprocessor = _make_preprocessor(numeric_features, categorical_features)
    preprocessor.fit(X_train)

    payload = {
        "preprocessor": preprocessor,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "include_country": include_country,
        "encoded_columns": list(preprocessor.get_feature_names_out()),
        "random_state": RANDOM_STATE,
    }
    PREPROCESSOR_ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, PREPROCESSOR_ARTIFACT_PATH)
    return PREPROCESSOR_ARTIFACT_PATH


def booking_to_classification_frame(booking: Dict[str, Any]) -> pd.DataFrame:
    """Convert one raw H2 booking dictionary into the pre-encoding feature row."""
    b = dict(SAMPLE_BOOKING)
    b.update({k: v for k, v in booking.items() if v is not None and str(v).strip() != ""})

    lead = max(0.0, float(b["LeadTime"]))
    # Clean the raw numbers: no negatives, at least 1 night and at least 1 guest.
    year = int(b["ArrivalDateYear"])
    month_str = str(b["ArrivalDateMonth"]).strip().capitalize()
    if month_str not in MONTHS:
        raise ValueError(f"ArrivalDateMonth must be one of {MONTHS}, got {month_str!r}")
    month_num = MONTHS.index(month_str) + 1

    wknd = max(0, int(b["StaysInWeekendNights"]))
    wk = max(0, int(b["StaysInWeekNights"]))
    total_nights = max(1, wknd + wk)
    adults = max(0, int(b["Adults"]))
    children = max(0, int(b.get("Children", 0)))
    babies = max(0, int(b.get("Babies", 0)))
    total_guests = max(1, adults + children + babies)

    prev_cancel = max(0, int(b["PreviousCancellations"]))
    prev_not_cancel = max(0, int(b["PreviousBookingsNotCanceled"]))
    adr = max(0.0, float(b["ADR"]))

    agent_raw = str(b.get("Agent", "NULL")).strip()
    # Agent and Company: empty or "NULL" values become 0 in the HasAgent / HasCompany flags.
    has_agent = int(agent_raw.upper() not in ("", "NULL", "NONE", "NAN"))
    agent_val = agent_raw if has_agent else "none"

    comp_raw = str(b.get("Company", "NULL")).strip()
    has_company = int(comp_raw.upper() not in ("", "NULL", "NONE", "NAN"))

    row = {
        # Engineered features, built the same way as in training (log, sin/cos month, totals).
        "LeadTime": float(np.log1p(lead)),
        "ArrivalDateYear": year,
        "MonthSin": float(np.sin(2 * np.pi * month_num / 12)),
        "MonthCos": float(np.cos(2 * np.pi * month_num / 12)),
        "StaysInWeekendNights": wknd,
        "StaysInWeekNights": wk,
        "TotalNights": total_nights,
        "TotalGuests": total_guests,
        "HasKids": int((children + babies) > 0),
        "IsRepeatedGuest": int(b["IsRepeatedGuest"]),
        "PreviousCancellations": float(np.log1p(prev_cancel)),
        "PreviousBookingsNotCanceled": float(np.log1p(prev_not_cancel)),
        "HasPrevCancellation": int(prev_cancel > 0),
        "RequiredCarParkingSpaces": max(0, int(b["RequiredCarParkingSpaces"])),
        "TotalOfSpecialRequests": max(0, int(b["TotalOfSpecialRequests"])),
        "HasAgent": has_agent,
        "HasCompany": has_company,
        "ADR": adr,
        "EstTotalPrice": adr * total_nights,
        "Meal": str(b["Meal"]).strip(),
        "MarketSegment": str(b["MarketSegment"]).strip(),
        "DistributionChannel": str(b["DistributionChannel"]).strip(),
        "DepositType": str(b["DepositType"]).strip(),
        "CustomerType": str(b["CustomerType"]).strip(),
        "ReservedRoomType": str(b["ReservedRoomType"]).strip(),
        "Country": str(b.get("Country", "unknown")).strip() or "unknown",
        "Agent": agent_val,
    }
    return pd.DataFrame([row])


@lru_cache(maxsize=1)
# Cached: the model files are read from disk once, then reused for every prediction.
def load_classification_artifacts() -> Dict[str, Any]:
    """Load saved classifier and preprocessor artifacts without retraining."""
    if not MODEL_ARTIFACT_PATH.exists():
        raise FileNotFoundError(
            f"Saved classifier not found at {MODEL_ARTIFACT_PATH}. "
            "Run `python src/classification/train.py` first."
        )
    if not PREPROCESSOR_ARTIFACT_PATH.exists():
        raise FileNotFoundError(
            f"Saved classification preprocessor not found at {PREPROCESSOR_ARTIFACT_PATH}. "
            "Run `python main.py train --task classification --preprocessor-only` first."
        )

    model_bundle = joblib.load(MODEL_ARTIFACT_PATH)
    prep_bundle = joblib.load(PREPROCESSOR_ARTIFACT_PATH)
    handoff = (
        json.loads(HANDOFF_PATH.read_text(encoding="utf-8"))
        if HANDOFF_PATH.exists()
        else {}
    )
    return {
        "model_bundle": model_bundle,
        "prep_bundle": prep_bundle,
        "handoff": handoff,
    }


def predict_cancellation(booking: Dict[str, Any]) -> Dict[str, Any]:
    """Predict IsCanceled probability and binary decision for one raw booking."""
    artifacts = load_classification_artifacts()
    model_bundle = artifacts["model_bundle"]
    prep_bundle = artifacts["prep_bundle"]

    raw_df = booking_to_classification_frame(booking)
    input_cols = prep_bundle["numeric_features"] + prep_bundle["categorical_features"]
    encoded_arr = prep_bundle["preprocessor"].transform(raw_df[input_cols])
    encoded_df = pd.DataFrame(encoded_arr, columns=prep_bundle["encoded_columns"])

    # Align exact column order expected by the trained classifier
    expected_cols = list(model_bundle["feature_columns"])
    for col in expected_cols:
        if col not in encoded_df.columns:
            encoded_df[col] = 0.0
    encoded_df = encoded_df[expected_cols]

    model = model_bundle["model"]
    threshold = float(model_bundle["threshold"])
    prob = float(model.predict_proba(encoded_df)[0, 1])
    pred = int(prob >= threshold)

    return {
        "predicted_class": pred,
        "predicted_label": "Canceled" if pred == 1 else "Not Canceled",
        "cancel_probability": round(prob, 4),
        "decision_threshold": round(threshold, 4),
        "model_name": model_bundle.get("model_name", type(model).__name__),
        "configuration": model_bundle.get("configuration", "tuned"),
    }


if __name__ == "__main__":
    out = build_and_save_classification_preprocessor(include_country=True)
    print(f"Saved classification preprocessor artifact: {out}")
    res = predict_cancellation(SAMPLE_BOOKING)
    print("Sample prediction:", res)
