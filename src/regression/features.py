"""Turn a raw booking (H2 source labels) into the 22 regression input columns.

This repeats, for ONE new booking, the row-wise steps that
``src/preprocessing/preprocessing_regression.py`` applies to the dataset:

    raw field(s)                                   -> model input column
    ---------------------------------------------------------------------
    ArrivalDateYear + ArrivalDateMonth + DayOfMonth -> date  (days since the
                                                      reference date + 1)
    StaysInWeekendNights + StaysInWeekNights        -> TotalNights
    Adults + Children + Babies                      -> TotalGuests
    Children + Babies > 0                           -> HasKids
    Agent is not NULL                               -> HasAgent  (Agent NULL -> "none")
    PreviousCancellations > 0                       -> HasPrevCancellation
    LeadTime, PreviousCancellations,
    PreviousBookingsNotCanceled                     -> log1p(value)

Scaling and one-hot encoding are NOT done here: they are inside the saved
pipeline (fitted on the training split), so the model applies them itself.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]

# Raw fields a user must give (source labels from the project description).
RAW_FIELDS = {
    "LeadTime": int, "ArrivalDateYear": int, "ArrivalDateMonth": str, "ArrivalDateDayOfMonth": int,
    "StaysInWeekendNights": int, "StaysInWeekNights": int,
    "Adults": int, "Children": int, "Babies": int,
    "Meal": str, "Country": str, "MarketSegment": str, "DistributionChannel": str,
    "IsRepeatedGuest": int, "PreviousCancellations": int, "PreviousBookingsNotCanceled": int,
    "ReservedRoomType": str, "DepositType": str, "Agent": str, "CustomerType": str,
    "RequiredCarParkingSpaces": int, "TotalOfSpecialRequests": int,
}
OPTIONAL_FIELDS = {"Children": 0, "Country": "unknown", "Agent": "NULL"}  # missing -> same fill as preprocessing


def _clean(booking: dict) -> dict:
    """Check the fields, apply the same fills as preprocessing, convert types."""
    clean = {}
    for field, kind in RAW_FIELDS.items():
        value = booking.get(field)
        if value is None or (isinstance(value, str) and not value.strip()):
            if field not in OPTIONAL_FIELDS:
                raise ValueError(f"Missing required field: {field}")
            value = OPTIONAL_FIELDS[field]
        if kind is str:
            value = str(value).strip()
        else:
            try:
                value = int(value)
            except (TypeError, ValueError):
                raise ValueError(f"{field} must be a whole number, got {value!r}") from None
            if value < 0:
                raise ValueError(f"{field} cannot be negative")
        clean[field] = value

    month = clean["ArrivalDateMonth"].capitalize()
    if month not in MONTHS:
        raise ValueError(f"ArrivalDateMonth must be one of {MONTHS}")
    clean["ArrivalDateMonth"] = month
    if clean["StaysInWeekendNights"] + clean["StaysInWeekNights"] == 0:
        raise ValueError("The booking must have at least one night")
    if clean["Adults"] + clean["Children"] + clean["Babies"] == 0:
        raise ValueError("The booking must have at least one guest")
    if clean["IsRepeatedGuest"] not in (0, 1):
        raise ValueError("IsRepeatedGuest must be 0 or 1")
    return clean


def booking_to_features(booking: dict, date_reference: str) -> pd.DataFrame:
    """One raw booking -> a one-row DataFrame with the 22 model input columns."""
    b = _clean(booking)
    arrival = date(b["ArrivalDateYear"], MONTHS.index(b["ArrivalDateMonth"]) + 1,
                   b["ArrivalDateDayOfMonth"])
    has_agent = b["Agent"].upper() != "NULL"

    row = {
        "LeadTime": np.log1p(b["LeadTime"]),
        "date": (arrival - date.fromisoformat(date_reference)).days + 1,
        "StaysInWeekendNights": b["StaysInWeekendNights"],
        "StaysInWeekNights": b["StaysInWeekNights"],
        "TotalNights": b["StaysInWeekendNights"] + b["StaysInWeekNights"],
        "TotalGuests": float(b["Adults"] + b["Children"] + b["Babies"]),
        "HasKids": int(b["Children"] + b["Babies"] > 0),
        "IsRepeatedGuest": b["IsRepeatedGuest"],
        "PreviousCancellations": np.log1p(b["PreviousCancellations"]),
        "PreviousBookingsNotCanceled": np.log1p(b["PreviousBookingsNotCanceled"]),
        "HasPrevCancellation": int(b["PreviousCancellations"] > 0),
        "RequiredCarParkingSpaces": b["RequiredCarParkingSpaces"],
        "TotalOfSpecialRequests": b["TotalOfSpecialRequests"],
        "HasAgent": int(has_agent),
        "Meal": b["Meal"],
        "MarketSegment": b["MarketSegment"],
        "DistributionChannel": b["DistributionChannel"],
        "DepositType": b["DepositType"],
        "CustomerType": b["CustomerType"],
        "ReservedRoomType": b["ReservedRoomType"],
        "Country": b["Country"],
        "Agent": b["Agent"] if has_agent else "none",
    }
    return pd.DataFrame([row])
