"""Every feature added for the ADR regression, in one place.

The same function, ``add_features``, is used for:

* the whole dataset (called by ``src/preprocessing/preprocessing_regression.py``), and
* one new booking typed by a user (``booking_to_features``, used by predict.py / the app),

so a feature can never be computed differently for training and for prediction.

    new / changed column     how it is made
    ----------------------------------------------------------------------
    date                     arrival date -> days since the first arrival date + 1
    TotalNights              StaysInWeekendNights + StaysInWeekNights
    TotalGuests              Adults + Children + Babies
    HasKids                  1 if Children + Babies > 0
    HasAgent                 1 if the booking came through an agent
    HasPrevCancellation      1 if PreviousCancellations > 0
    Agent                    missing agent -> its own category "none"
    LeadTime,
    PreviousCancellations,
    PreviousBookingsNotCanceled   log1p(value)  (tames the long right tails)

Scaling and one-hot encoding are NOT done here: they live inside the model
pipeline (see ``make_preprocessor`` in preprocessing_regression.py).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]

LOG_COLUMNS = ["LeadTime", "PreviousCancellations", "PreviousBookingsNotCanceled"]

# The 22 model input columns (14 numeric + 8 categorical).
NUMERIC_FEATURES = ["LeadTime", "date",
                    "StaysInWeekendNights", "StaysInWeekNights",
                    "TotalNights", "TotalGuests", "HasKids", "IsRepeatedGuest",
                    "PreviousCancellations", "PreviousBookingsNotCanceled",
                    "HasPrevCancellation", "RequiredCarParkingSpaces",
                    "TotalOfSpecialRequests", "HasAgent"]

CATEGORICAL_FEATURES = ["Meal", "MarketSegment", "DistributionChannel", "DepositType",
                        "CustomerType", "ReservedRoomType", "Country", "Agent"]


# ---------------------------------------------------------------------------
# Feature engineering (dataset or single booking)
# ---------------------------------------------------------------------------
def arrival_dates(df: pd.DataFrame) -> pd.Series:
    """ArrivalDateYear + ArrivalDateMonth + ArrivalDateDayOfMonth -> one datetime."""
    return pd.to_datetime(
        df["ArrivalDateYear"].astype(str)
        + "-" + df["ArrivalDateMonth"]
        + "-" + df["ArrivalDateDayOfMonth"].astype(str),
        format="%Y-%B-%d",
    )


def add_features(df: pd.DataFrame, date_reference) -> pd.DataFrame:
    """Return a copy of ``df`` with all the added regression features.

    ``df`` must already be cleaned (text stripped, Agent "NULL" -> NaN,
    Children / Country filled). ``date_reference`` is the arrival date that
    gets ``date == 1`` (the first arrival date of the dataset).
    """
    df = df.copy()

    df["date"] = (arrival_dates(df) - pd.Timestamp(date_reference)).dt.days + 1
    df["TotalNights"] = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    df["TotalGuests"] = df["Adults"] + df["Children"] + df["Babies"]
    df["HasKids"] = ((df["Children"] + df["Babies"]) > 0).astype(int)
    df["HasAgent"] = df["Agent"].notna().astype(int)
    df["HasPrevCancellation"] = (df["PreviousCancellations"] > 0).astype(int)

    # missing agent becomes its own category (must come AFTER HasAgent is computed)
    df["Agent"] = df["Agent"].astype(object).fillna("none").astype(str)

    # tame the long right tails (booking-time counts only)
    for c in LOG_COLUMNS:
        df[c] = np.log1p(df[c])

    return df


# ---------------------------------------------------------------------------
# One new booking (used by predict.py and the web app)
# ---------------------------------------------------------------------------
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


def _clean_booking(booking: dict) -> dict:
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
    if clean["Agent"].upper() == "NULL":
        clean["Agent"] = np.nan  # same as the cleaning step of preprocessing
    return clean


def booking_to_features(booking: dict, date_reference: str) -> pd.DataFrame:
    """One raw booking -> a one-row DataFrame with the 22 model input columns."""
    raw = pd.DataFrame([_clean_booking(booking)])
    return add_features(raw, date_reference)[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
