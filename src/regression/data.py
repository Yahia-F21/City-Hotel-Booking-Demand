"""Step 1 of the regression flow: get the data.

Everything comes from the shared preprocessing script
``src/preprocessing/preprocessing_regression.py``. This file never opens
H2.csv itself; it imports that script and reuses, unchanged:

* its cleaning (duplicates, ADR outlier, zero guests / zero nights, ADR > 0),
* its booking-time feature engineering (TotalNights, TotalGuests, ``date`` ...),
* its 70 / 15 / 15 train / validation / test split (random_state = 42),
* its ``make_preprocessor`` (StandardScaler + OneHotEncoder).

We take the split *before* encoding (21 readable columns) so that the scaler
and encoder can live inside our model pipeline. That way they are re-fitted
on the training folds inside cross-validation and saved together with the
model, which lets the app predict from a raw booking.
"""

from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:  # allow "python src/regression/train.py"
    sys.path.insert(0, str(PROJECT_ROOT))

PREPROCESSING_MODULE = "src.preprocessing.preprocessing_regression"
TARGET = "ADR"

# Columns that must never reach the regression model (see the leakage audit).
LEAKAGE_COLUMNS = (
    "ADR", "IsCanceled", "ReservationStatus", "ReservationStatusDate",
    "AssignedRoomType", "BookingChanges", "DaysInWaitingList", "Company",
    "EstTotalPrice", "RequiredCarParkingSpaces",
)


@dataclass
class RegressionData:
    """The three splits plus what is needed to rebuild the preprocessing."""

    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    numeric_features: list[str]
    categorical_features: list[str]
    date_reference: str  # arrival date that has date == 1 (needed for raw bookings)
    _prep_module: object

    @property
    def feature_columns(self) -> list[str]:
        return self.numeric_features + self.categorical_features

    def make_preprocessor(self) -> ColumnTransformer:
        """A fresh, unfitted scaler + one-hot encoder from preprocessing_regression.py."""
        return self._prep_module.make_preprocessor(self.numeric_features, self.categorical_features)


def load_regression_data() -> RegressionData:
    """Import preprocessing_regression.py and return its (unencoded) split."""
    prep = importlib.import_module(PREPROCESSING_MODULE)

    data = RegressionData(
        X_train=prep.X_tr, y_train=prep.y_reg_tr,
        X_val=prep.X_va, y_val=prep.y_reg_va,
        X_test=prep.X_te, y_test=prep.y_reg_te,
        numeric_features=list(prep.BASE_NUM),
        categorical_features=list(prep.CAT_COLS),
        date_reference=str(prep.arrival_dt.min().date()),
        _prep_module=prep,
    )
    _check(data)
    return data


def _check(data: RegressionData) -> None:
    """Fail loudly if the split is not what the regression task expects."""
    columns = data.feature_columns
    leaked = sorted(set(LEAKAGE_COLUMNS) & set(columns))
    if leaked:
        raise ValueError(f"Leakage columns reached the regression features: {leaked}")

    for name, X, y in (("train", data.X_train, data.y_train),
                       ("validation", data.X_val, data.y_val),
                       ("test", data.X_test, data.y_test)):
        if list(X.columns) != columns:
            raise ValueError(f"{name}: columns differ from the expected feature list")
        if len(X) == 0 or len(X) != len(y):
            raise ValueError(f"{name}: {len(X)} feature rows vs {len(y)} target rows")
        if X.isna().any().any() or y.isna().any():
            raise ValueError(f"{name}: missing values found")
        if (y <= 0).any():
            raise ValueError(f"{name}: ADR must be > 0 (complimentary stays are excluded)")

    overlap = set(data.X_train.index) & (set(data.X_val.index) | set(data.X_test.index))
    if overlap:
        raise ValueError(f"{len(overlap)} rows appear in train and in validation/test")


if __name__ == "__main__":
    d = load_regression_data()
    print(f"train {d.X_train.shape} | validation {d.X_val.shape} | test {d.X_test.shape}")
    print(f"numeric ({len(d.numeric_features)}): {d.numeric_features}")
    print(f"categorical ({len(d.categorical_features)}): {d.categorical_features}")
    print(f"date reference (date == 1): {d.date_reference}")
    encoded = d.make_preprocessor().fit(d.X_train).get_feature_names_out()
    print(f"encoded features after the preprocessor (fitted on train): {len(encoded)}")
