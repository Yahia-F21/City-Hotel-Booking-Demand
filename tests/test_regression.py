"""Automatic checks for the regression (ADR) part.

Run from the project root (built-in unittest, no extra install needed):

    python -m unittest tests.test_regression -v

(``pytest tests/test_regression.py`` works too if pytest is installed.)

The data is loaded ONCE for the whole file (importing
preprocessing_regression.py takes ~30-40 s). Tests that need the saved model
are skipped if ``python src/regression/train.py`` has not been run yet.
"""

from __future__ import annotations

import json
import sys
import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.regression.data import LEAKAGE_COLUMNS, load_regression_data  # noqa: E402
from src.regression.features import MONTHS, booking_to_features  # noqa: E402
from src.regression import predict  # noqa: E402

SAMPLE_PATH = PROJECT_ROOT / "src" / "regression" / "sample_booking.json"
RESULTS_PATH = PROJECT_ROOT / "outputs" / "regression_results.csv"
HAS_ARTIFACT = predict.ARTIFACT_PATH.exists() and predict.META_PATH.exists()

DATA = None


def setUpModule():
    global DATA
    DATA = load_regression_data()


def _sample_booking() -> dict:
    with open(SAMPLE_PATH, encoding="utf-8") as handle:
        return json.load(handle)


def _row_to_booking(row: pd.Series, reference: date) -> dict:
    """Rebuild a raw booking from one preprocessed row (inverse of features.py)."""
    arrival = reference + timedelta(days=int(row["date"]) - 1)
    guests = int(round(row["TotalGuests"]))
    children = 1 if row["HasKids"] else 0
    return {
        "LeadTime": int(round(np.expm1(row["LeadTime"]))),
        "ArrivalDateYear": arrival.year,
        "ArrivalDateMonth": MONTHS[arrival.month - 1],
        "ArrivalDateDayOfMonth": arrival.day,
        "StaysInWeekendNights": int(row["StaysInWeekendNights"]),
        "StaysInWeekNights": int(row["StaysInWeekNights"]),
        "Adults": guests - children,
        "Children": children,
        "Babies": 0,
        "Meal": row["Meal"],
        "Country": row["Country"],
        "MarketSegment": row["MarketSegment"],
        "DistributionChannel": row["DistributionChannel"],
        "IsRepeatedGuest": int(row["IsRepeatedGuest"]),
        "PreviousCancellations": int(round(np.expm1(row["PreviousCancellations"]))),
        "PreviousBookingsNotCanceled": int(round(np.expm1(row["PreviousBookingsNotCanceled"]))),
        "ReservedRoomType": row["ReservedRoomType"],
        "DepositType": row["DepositType"],
        "Agent": "NULL" if row["Agent"] == "none" else row["Agent"],
        "CustomerType": row["CustomerType"],
        "RequiredCarParkingSpaces": int(row["RequiredCarParkingSpaces"]),
        "TotalOfSpecialRequests": int(row["TotalOfSpecialRequests"]),
    }


class TestData(unittest.TestCase):
    """Step 1: the data taken from preprocessing_regression.py."""

    def test_split_sizes_70_15_15(self):
        n_train, n_val, n_test = len(DATA.X_train), len(DATA.X_val), len(DATA.X_test)
        total = n_train + n_val + n_test
        self.assertAlmostEqual(n_train / total, 0.70, places=2)
        self.assertAlmostEqual(n_val / total, 0.15, places=2)
        self.assertAlmostEqual(n_test / total, 0.15, places=2)

    def test_22_input_columns(self):
        self.assertEqual(len(DATA.numeric_features), 14)
        self.assertEqual(len(DATA.categorical_features), 8)
        self.assertEqual(list(DATA.X_train.columns), DATA.feature_columns)

    def test_no_leakage_columns(self):
        self.assertFalse(set(LEAKAGE_COLUMNS) & set(DATA.X_train.columns))

    def test_splits_do_not_overlap(self):
        train, val, test = (set(DATA.X_train.index), set(DATA.X_val.index), set(DATA.X_test.index))
        self.assertFalse(train & val)
        self.assertFalse(train & test)
        self.assertFalse(val & test)

    def test_target_is_positive_and_complete(self):
        for y in (DATA.y_train, DATA.y_val, DATA.y_test):
            self.assertFalse(y.isna().any())
            self.assertTrue((y > 0).all())

    def test_preprocessor_fits_on_train_only(self):
        encoded = DATA.make_preprocessor().fit(DATA.X_train).transform(DATA.X_val)
        self.assertEqual(encoded.shape[0], len(DATA.X_val))
        self.assertFalse(np.isnan(encoded).any())


class TestResults(unittest.TestCase):
    """Steps 2-3: the comparison table written by train.py."""

    @classmethod
    def setUpClass(cls):
        if not RESULTS_PATH.exists():
            raise unittest.SkipTest("Run python src/regression/train.py first")
        cls.results = pd.read_csv(RESULTS_PATH)

    def test_at_least_3_baseline_and_3_tuned_models(self):
        original = self.results[self.results["Representation"] == "original"]
        self.assertGreaterEqual((original["Config"] == "baseline").sum(), 3)
        self.assertGreaterEqual((original["Config"] == "tuned").sum(), 3)

    def test_tuned_rows_used_a_search_method(self):
        tuned = self.results[(self.results["Config"] == "tuned")
                             & (self.results["Representation"] == "original")]
        methods = set(tuned["SearchMethod"].dropna())
        self.assertTrue(methods <= {"GridSearchCV", "RandomizedSearchCV"})
        self.assertIn("GridSearchCV", methods)
        self.assertIn("RandomizedSearchCV", methods)

    def test_exactly_one_selected_model_with_lowest_cv_mae(self):
        original = self.results[self.results["Representation"] == "original"]
        selected = original[original["Selected"].astype(str).str.lower().isin(["true", "1", "yes"])]
        self.assertEqual(len(selected), 1)
        best_cv = original["CV_metric_mean"].min()
        self.assertLessEqual(selected["CV_metric_mean"].iloc[0] - best_cv, 0.01 + 1e-9)


@unittest.skipUnless(HAS_ARTIFACT, "Run python src/regression/train.py first")
class TestSavedModel(unittest.TestCase):
    """Step 3-4: the saved pipeline in artifacts/."""

    def test_reload_reproduces_test_mae(self):
        pipeline, meta = predict.load_artifact()
        pred = pipeline.predict(DATA.X_test[meta["input_columns"]])
        mae = float(np.mean(np.abs(DATA.y_test.to_numpy() - pred)))
        self.assertAlmostEqual(mae, meta["metrics"]["test"]["MAE"], places=3)

    def test_meta_matches_data(self):
        _, meta = predict.load_artifact()
        self.assertEqual(meta["input_columns"], DATA.feature_columns)
        self.assertEqual(meta["date_reference"], DATA.date_reference)


@unittest.skipUnless(HAS_ARTIFACT, "Run python src/regression/train.py first")
class TestPredict(unittest.TestCase):
    """Step 4: predicting the ADR of a raw booking."""

    def test_sample_booking_gives_positive_price(self):
        price = predict.predict_adr(_sample_booking())
        self.assertIsInstance(price, float)
        self.assertGreater(price, 0)

    def test_invalid_bookings_are_rejected(self):
        cases = {
            "missing field": {"ArrivalDateYear": None},
            "zero nights": {"StaysInWeekendNights": 0, "StaysInWeekNights": 0},
            "zero guests": {"Adults": 0, "Children": 0, "Babies": 0},
            "bad month": {"ArrivalDateMonth": "Smarch"},
            "negative number": {"LeadTime": -5},
            "not a number": {"Adults": "two"},
        }
        for name, change in cases.items():
            with self.subTest(name):
                booking = {**_sample_booking(), **change}
                with self.assertRaises(ValueError):
                    predict.predict_adr(booking)

    def test_optional_fields_get_preprocessing_defaults(self):
        booking = _sample_booking()
        for field in ("Children", "Country", "Agent"):
            booking.pop(field)
        row = booking_to_features(booking, DATA.date_reference).iloc[0]
        self.assertEqual(row["Country"], "unknown")
        self.assertEqual(row["Agent"], "none")
        self.assertEqual(row["HasAgent"], 0)

    def test_round_trip_matches_preprocessing(self):
        """Validation rows -> raw bookings -> features.py must give the same rows and prices."""
        pipeline, meta = predict.load_artifact()
        reference = date.fromisoformat(DATA.date_reference)
        X = DATA.X_val[meta["input_columns"]]
        rebuilt = pd.concat(
            [booking_to_features(_row_to_booking(row, reference), DATA.date_reference)
             for _, row in X.iterrows()],
            ignore_index=True,
        )[meta["input_columns"]]

        for col in DATA.numeric_features:
            np.testing.assert_allclose(rebuilt[col].to_numpy(dtype=float),
                                       X[col].to_numpy(dtype=float), atol=1e-9, err_msg=col)
        for col in DATA.categorical_features:
            self.assertTrue((rebuilt[col].astype(str).to_numpy()
                             == X[col].astype(str).to_numpy()).all(), col)
        np.testing.assert_allclose(pipeline.predict(rebuilt), pipeline.predict(X), atol=1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
