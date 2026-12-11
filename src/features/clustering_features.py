"""Reusable scikit-learn transformers for Task C (Clustering).

Keeping custom transformers in an importable module (`src.features`) guarantees
that saved `joblib` preprocessing pipelines can always be unpickled cleanly
from `main.py`, CLI tools, or tests without `__main__` import errors.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder


REQUIRED_RAW_COLUMNS = (
    "LeadTime",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "Babies",
    "IsRepeatedGuest",
    "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests",
    "MarketSegment",
    "CustomerType",
)


class ClusteringFeatureBuilder(BaseEstimator, TransformerMixin):
    """Derive leakage-free booking-behaviour features from raw H2 booking rows.

    All engineered features are known at booking creation time:
    - LeadTimeLog: log1p(LeadTime) to tame the long right tail
    - TotalNights: StaysInWeekendNights + StaysInWeekNights
    - TotalNightsLog: log1p(TotalNights) to tame long-stay outliers
    - WeekendShare: StaysInWeekendNights / max(TotalNights, 1)
    - TotalGuests: Adults + Children + Babies
    - HasKids: 1 if (Children + Babies) > 0 else 0
    - HasParking: 1 if RequiredCarParkingSpaces > 0 else 0
    """

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        missing = [c for c in REQUIRED_RAW_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required booking columns for clustering: {missing}")

        for cat_col in ("MarketSegment", "CustomerType"):
            df[cat_col] = df[cat_col].fillna("Undefined").astype(str).str.strip()

        children = pd.to_numeric(df["Children"], errors="coerce").fillna(0.0)
        adults = pd.to_numeric(df["Adults"], errors="coerce").fillna(1.0)
        babies = pd.to_numeric(df["Babies"], errors="coerce").fillna(0.0)
        wknd = pd.to_numeric(df["StaysInWeekendNights"], errors="coerce").fillna(0.0)
        wk = pd.to_numeric(df["StaysInWeekNights"], errors="coerce").fillna(0.0)
        lead = pd.to_numeric(df["LeadTime"], errors="coerce").fillna(0.0).clip(lower=0.0)
        repeat = pd.to_numeric(df["IsRepeatedGuest"], errors="coerce").fillna(0.0)
        parking = pd.to_numeric(df["RequiredCarParkingSpaces"], errors="coerce").fillna(0.0)
        requests = pd.to_numeric(df["TotalOfSpecialRequests"], errors="coerce").fillna(0.0)

        total_nights = (wknd + wk).clip(lower=1.0)
        out = pd.DataFrame(index=df.index)
        out["LeadTimeLog"] = np.log1p(lead)
        out["TotalNightsLog"] = np.log1p(total_nights)
        out["WeekendShare"] = wknd / total_nights
        out["TotalGuests"] = adults + children + babies
        out["TotalOfSpecialRequests"] = requests
        out["HasKids"] = ((children + babies) > 0).astype(float)
        out["IsRepeatedGuest"] = (repeat > 0).astype(float)
        out["HasParking"] = (parking > 0).astype(float)
        out["MarketSegment"] = df["MarketSegment"]
        out["CustomerType"] = df["CustomerType"]
        return out


class BlockWeightedOneHotEncoder(BaseEstimator, TransformerMixin):
    """One-hot encode a single categorical column and scale by 1 / sqrt(L).

    Why: in Euclidean distance (K-Means, Ward, DBSCAN), an unscaled one-hot
    variable with L levels contributes differently than a single standardized
    numeric feature. Scaling each one-hot block by 1 / sqrt(L) gives each
    categorical attribute a balanced, well-behaved contribution to distance.
    """

    def __init__(self, min_frequency: float = 0.01):
        self.min_frequency = min_frequency

    def fit(self, X, y=None):
        self.encoder_ = OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            min_frequency=self.min_frequency,
            sparse_output=False,
        )
        self.encoder_.fit(X)
        n_cols = len(self.encoder_.get_feature_names_out())
        self.scale_ = 1.0 / np.sqrt(max(n_cols, 1))
        return self

    def transform(self, X) -> np.ndarray:
        encoded = self.encoder_.transform(X)
        return encoded * self.scale_

    def get_feature_names_out(self, input_features=None):
        return self.encoder_.get_feature_names_out(input_features)
