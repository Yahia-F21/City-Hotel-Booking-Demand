"""Classification-local temporary data split and preprocessing helper."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_CSV = PROJECT_ROOT / "src" / "data" / "H2.csv"
RANDOM_STATE = 42
VALIDATION_SIZE = 0.15
TEST_SIZE = 0.15
TARGET = "IsCanceled"

BASE_NUMERIC_FEATURES = [
    "LeadTime",
    "ArrivalDateYear",
    "MonthSin",
    "MonthCos",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "TotalNights",
    "TotalGuests",
    "HasKids",
    "IsRepeatedGuest",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
    "HasPrevCancellation",
    "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests",
    "HasAgent",
    "HasCompany",
]

CATEGORICAL_FEATURES = [
    "Meal",
    "MarketSegment",
    "DistributionChannel",
    "DepositType",
    "CustomerType",
    "ReservedRoomType",
    "Country",
    "Agent",
]


@dataclass(frozen=True)
class ClassificationSplit:
    """Prepared classification data for train, validation, and test."""

    X_train: pd.DataFrame
    y_train: pd.Series
    X_validation: pd.DataFrame
    y_validation: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series


def _clean_and_engineer() -> pd.DataFrame:
    """Load and prepare the raw classification source data."""
    if not INPUT_CSV.is_file():
        raise FileNotFoundError(f"Classification source CSV not found: {INPUT_CSV}")

    data = pd.read_csv(INPUT_CSV)

    for column in data.columns:
        if not pd.api.types.is_numeric_dtype(data[column]):
            data[column] = data[column].str.strip()

    data["Company"] = data["Company"].replace("NULL", np.nan)
    data["Agent"] = data["Agent"].replace("NULL", np.nan)
    data["Children"] = data["Children"].fillna(0)
    data["Country"] = data["Country"].fillna("unknown")

    data = data.drop_duplicates()
    data = data[data["ADR"] < 1000]
    data = data[(data["Adults"] + data["Children"] + data["Babies"]) > 0]
    data = data[
        (data["StaysInWeekendNights"] + data["StaysInWeekNights"]) > 0
    ]
    data = data.copy().reset_index(drop=True)

    data["TotalNights"] = (
        data["StaysInWeekendNights"] + data["StaysInWeekNights"]
    )
    data["TotalGuests"] = data["Adults"] + data["Children"] + data["Babies"]
    data["HasKids"] = ((data["Children"] + data["Babies"]) > 0).astype(int)
    data["EstTotalPrice"] = data["ADR"] * data["TotalNights"]
    data["HasAgent"] = data["Agent"].notna().astype(int)
    data["HasCompany"] = data["Company"].notna().astype(int)
    data["HasPrevCancellation"] = (data["PreviousCancellations"] > 0).astype(int)
    data["Agent"] = data["Agent"].fillna("none").astype(str)

    month_names = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ]
    month_number = data["ArrivalDateMonth"].map(
        {month: index + 1 for index, month in enumerate(month_names)}
    )
    data["MonthSin"] = np.sin(2 * np.pi * month_number / 12)
    data["MonthCos"] = np.cos(2 * np.pi * month_number / 12)

    for column in [
        "LeadTime",
        "PreviousCancellations",
        "PreviousBookingsNotCanceled",
    ]:
        data[column] = np.log1p(data[column])

    return data


def _make_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
) -> ColumnTransformer:
    """Build the classification scaler and encoder."""
    return ColumnTransformer(
        [
            ("numeric", StandardScaler(), numeric_features),
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=0.01,
                    drop="if_binary",
                    sparse_output=False,
                ),
                categorical_features,
            ),
        ],
        verbose_feature_names_out=False,
    )


def _prepare(
    preprocessor: ColumnTransformer,
    X_train: pd.DataFrame,
    X_validation: pd.DataFrame,
    X_test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit preprocessing on training rows and transform all three partitions."""
    train_array = preprocessor.fit_transform(X_train)
    validation_array = preprocessor.transform(X_validation)
    test_array = preprocessor.transform(X_test)
    columns = list(preprocessor.get_feature_names_out())

    return (
        pd.DataFrame(train_array, columns=columns, index=X_train.index),
        pd.DataFrame(validation_array, columns=columns, index=X_validation.index),
        pd.DataFrame(test_array, columns=columns, index=X_test.index),
    )


def get_split(include_country: bool = True) -> ClassificationSplit:
    """Return the fixed 70/15/15 classification split.

    This is a classification-local temporary helper. It deliberately mirrors
    the existing classification preprocessing, but is not the shared
    Member 2 pipeline.
    """
    data = _clean_and_engineer()
    numeric_features = BASE_NUMERIC_FEATURES + ["ADR", "EstTotalPrice"]
    categorical_features = CATEGORICAL_FEATURES.copy()

    if not include_country:
        categorical_features.remove("Country")

    feature_columns = numeric_features + categorical_features
    X = data[feature_columns]
    y = data[TARGET].astype(int)

    X_train, X_remaining, y_train, y_remaining = train_test_split(
        X,
        y,
        test_size=VALIDATION_SIZE + TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    X_validation, X_test, y_validation, y_test = train_test_split(
        X_remaining,
        y_remaining,
        test_size=TEST_SIZE / (VALIDATION_SIZE + TEST_SIZE),
        stratify=y_remaining,
        random_state=RANDOM_STATE,
    )

    preprocessor = _make_preprocessor(numeric_features, categorical_features)
    X_train, X_validation, X_test = _prepare(
        preprocessor,
        X_train,
        X_validation,
        X_test,
    )

    return ClassificationSplit(
        X_train=X_train,
        y_train=y_train,
        X_validation=X_validation,
        y_validation=y_validation,
        X_test=X_test,
        y_test=y_test,
    )
