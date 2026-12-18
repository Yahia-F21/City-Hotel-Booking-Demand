"""Automated tests for the CSE382 FastAPI Real-Time GUI backend (`src/web/server.py`)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

from fastapi import HTTPException

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.web.server import (
    OUTPUTS_DIR,
    WEB_DIR,
    BookingRequest,
    _warm_all_artifacts,
    get_health,
    get_overview,
    realtime_predict,
)


class TestWebAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _warm_all_artifacts()

    def test_health_reports_all_five_artifacts_loaded(self) -> None:
        res = get_health()
        self.assertEqual(res["status"], "ok")
        self.assertEqual(len(res["artifacts"]), 5)
        for item in res["artifacts"]:
            self.assertTrue(item["loaded"], f"Missing artifact: {item['file']}")
            self.assertGreater(item["size_mb"], 0.0)

    def test_realtime_predict_all_presets(self) -> None:
        presets = {
            "family": BookingRequest(
                LeadTime=75, ArrivalDateYear=2017, ArrivalDateMonth="August", ArrivalDateDayOfMonth=12,
                StaysInWeekNights=2, StaysInWeekendNights=1, Adults=2, Children=2, Babies=0,
                ReservedRoomType="D", MarketSegment="Online TA", TotalOfSpecialRequests=1,
            ),
            "business": BookingRequest(
                LeadTime=3, ArrivalDateYear=2017, ArrivalDateMonth="October", ArrivalDateDayOfMonth=18,
                StaysInWeekNights=2, StaysInWeekendNights=0, Adults=1, Children=0, Babies=0,
                Country="DEU", MarketSegment="Corporate", DistributionChannel="Corporate",
                Agent="NULL", IsRepeatedGuest=1, PreviousBookingsNotCanceled=5, TotalOfSpecialRequests=0,
            ),
            "group_risk": BookingRequest(
                LeadTime=195, ArrivalDateYear=2017, ArrivalDateMonth="June", ArrivalDateDayOfMonth=20,
                StaysInWeekNights=3, StaysInWeekendNights=1, Adults=2, Children=0, Babies=0,
                Country="PRT", MarketSegment="Groups", CustomerType="Transient-Party",
                DepositType="Non Refund", Agent="1", PreviousCancellations=1, TotalOfSpecialRequests=0,
            ),
            "planner": BookingRequest(
                LeadTime=68, ArrivalDateYear=2017, ArrivalDateMonth="May", ArrivalDateDayOfMonth=14,
                StaysInWeekNights=2, StaysInWeekendNights=1, Adults=2, Children=0, Babies=0,
                Country="FRA", MarketSegment="Online TA", ReservedRoomType="D",
                RequiredCarParkingSpaces=1, TotalOfSpecialRequests=3,
            ),
            "weekend": BookingRequest(
                LeadTime=10, ArrivalDateYear=2017, ArrivalDateMonth="November", ArrivalDateDayOfMonth=11,
                StaysInWeekNights=0, StaysInWeekendNights=2, Adults=2, Children=0, Babies=0,
                Meal="SC", Country="GBR", MarketSegment="Direct", DistributionChannel="Direct",
                Agent="14", TotalOfSpecialRequests=0,
            ),
        }

        outputs = {}
        for name, req in presets.items():
            out = realtime_predict(req)
            outputs[name] = out
            self.assertGreater(out["regression"]["predicted_adr"], 0.0)
            self.assertGreaterEqual(out["classification"]["cancel_probability"], 0.0)
            self.assertLessEqual(out["classification"]["cancel_probability"], 1.0)
            self.assertIn(out["clustering"]["cluster_id"], {0, 1, 2, 3, 4})
            self.assertTrue(out["clustering"]["segment_name"])

        # Domain sanity checks across contrasting presets
        self.assertEqual(outputs["family"]["clustering"]["cluster_id"], 0)
        self.assertEqual(outputs["planner"]["clustering"]["cluster_id"], 1)
        self.assertEqual(outputs["group_risk"]["classification"]["predicted_class"], 1)
        self.assertGreater(
            outputs["group_risk"]["classification"]["cancel_probability"],
            outputs["business"]["classification"]["cancel_probability"],
        )

    def test_custom_adr_override_and_february_day_clamping(self) -> None:
        req = BookingRequest(
            ArrivalDateMonth="February",
            ArrivalDateDayOfMonth=31,
            UseCustomADR=True,
            CustomADR=240.0,
        )
        out = realtime_predict(req)
        self.assertEqual(out["classification"]["adr_source"], "custom")
        self.assertAlmostEqual(out["classification"]["adr_used"], 240.0, places=2)

    def test_zero_nights_or_zero_guests_raises_400(self) -> None:
        with self.assertRaises(HTTPException) as ctx1:
            realtime_predict(BookingRequest(StaysInWeekNights=0, StaysInWeekendNights=0))
        self.assertEqual(ctx1.exception.status_code, 400)

        with self.assertRaises(HTTPException) as ctx2:
            realtime_predict(BookingRequest(Adults=0, Children=0, Babies=0))
        self.assertEqual(ctx2.exception.status_code, 400)

    def test_overview_tables_and_figures_exist(self) -> None:
        ov = get_overview()
        self.assertEqual(ov["eda"]["raw_rows"], 79330)
        self.assertGreaterEqual(len(ov["eda"]["eda_plots"]), 7)
        self.assertGreaterEqual(len(ov["regression"]["results"]), 9)
        self.assertGreaterEqual(len(ov["classification"]["results"]), 7)
        self.assertGreaterEqual(len(ov["pca_lda"]["classification_pca_lda"]), 6)
        self.assertGreaterEqual(len(ov["clustering"]["comparison"]), 6)
        self.assertNotIn("DBSCAN", ov["clustering"]["best_configs"].get("algorithms", {}))

        # Verify Section 11 & 12 search spaces + best configs + fit times are exposed
        self.assertIn("XGBoost", ov["regression"]["search_spaces"].get("models", {}))
        self.assertIn("space", ov["regression"]["lgbm_search_space"])
        self.assertGreaterEqual(len(ov["regression"]["lgbm_history"]), 1)
        self.assertIn("random_forest", ov["classification"]["search_spaces"].get("models", {}))
        self.assertIn("K-Means", ov["clustering"]["best_configs"].get("algorithms", {}))
        self.assertFalse(ov["clustering"]["best_configs"]["evaluation_protocol"]["target_labels_used_in_tuning"])

        all_fig_urls = list(ov["eda"]["eda_plots"])
        for sec in ("regression", "classification", "pca_lda", "clustering"):
            for fig in ov[sec]["figures"]:
                all_fig_urls.append(fig["url"])
        self.assertGreaterEqual(len(all_fig_urls), 25)
        for url in all_fig_urls:
            rel = url.removeprefix("/outputs/")
            self.assertTrue((OUTPUTS_DIR / rel).exists(), f"Missing plot: {url}")

    def test_index_html_exists_and_self_contained(self) -> None:
        html_path = WEB_DIR / "index.html"
        self.assertTrue(html_path.exists())
        text = html_path.read_text(encoding="utf-8")
        self.assertIn("/api/predict", text)
        self.assertIn("/api/overview", text)
        self.assertIn("/api/health", text)
        self.assertIn("regTuningWrap", text)
        self.assertIn("clsTuningWrap", text)
        self.assertIn("clusterTuningWrap", text)
        # Verify zero external CDN dependencies
        self.assertNotIn("https://cdn", text)
        self.assertNotIn("https://unpkg", text)


if __name__ == "__main__":
    unittest.main()
