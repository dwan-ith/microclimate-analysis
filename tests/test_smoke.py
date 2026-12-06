# SPDX-License-Identifier: Apache-2.0
"""Smoke tests for the Bengaluru Microclimate ML project.

Run from the repository root:

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

import feature_engineering as fe  # noqa: E402


class TestFeatureEngineering(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data_path = ROOT / "data" / "bangalore_real_daily.csv"
        if not cls.data_path.exists():
            cls.data_path = ROOT / "data" / "bangalore_microclimate_daily.csv"

    def test_dataset_exists(self):
        self.assertTrue(self.data_path.exists(), "No dataset found in data/")

    def test_feature_table_contract(self):
        raw = pd.read_csv(self.data_path, nrows=5000, parse_dates=["date"])
        feat = fe.build_feature_table(raw)
        self.assertGreater(len(feat), 0)
        for col in fe.get_feature_columns():
            self.assertIn(col, feat.columns, f"Missing engineered feature: {col}")

    def test_feature_labels_cover_all_features(self):
        labels = fe.get_feature_labels()
        for col in fe.get_feature_columns():
            self.assertIn(col, labels, f"No display label for {col}")


class TestDataManifest(unittest.TestCase):
    def test_manifest_matches_dataset(self):
        manifest_path = ROOT / "data" / "data_manifest.json"
        self.assertTrue(manifest_path.exists(), "data_manifest.json missing")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest.get("source"), "real")
        dataset = ROOT / "data" / manifest["dataset_file"]
        self.assertTrue(dataset.exists(), "Manifest dataset file missing")
        self.assertIn("sha256", manifest)

    def test_dataset_quality(self):
        df = pd.read_csv(ROOT / "data" / "bangalore_real_daily.csv", parse_dates=["date"])
        self.assertGreater(len(df), 10000)
        self.assertEqual(df["station_id"].nunique(), 18)
        self.assertFalse(df.duplicated().any(), "Duplicate rows found")
        for col in ["uhi_intensity_c", "temp_mean_c", "ndvi", "built_up_pct"]:
            self.assertEqual(int(df[col].isna().sum()), 0, f"Nulls found in {col}")
        self.assertGreaterEqual(int(df["date"].dt.year.min()), 2015)


class TestFlaskApp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import app as app_module
        cls.app = app_module.app
        cls.app.testing = True
        cls.client = cls.app.test_client()

    def _json(self, resp):
        return json.loads(resp.data.decode("utf-8"))

    def test_health(self):
        resp = self.client.get("/api/health")
        self.assertIn(resp.status_code, (200, 503))
        self.assertIn("status", self._json(resp))

    def test_overview(self):
        resp = self.client.get("/api/overview")
        self.assertEqual(resp.status_code, 200)
        data = self._json(resp)
        self.assertIn("summary", data)
        self.assertEqual(data["summary"]["n_stations"], 18)

    def test_models(self):
        resp = self.client.get("/api/models")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("meta", self._json(resp))

    def test_heatmap(self):
        resp = self.client.get("/api/heatmap?month=0&year=0")
        self.assertEqual(resp.status_code, 200)
        self.assertGreater(len(self._json(resp)["points"]), 0)

    def test_timeseries(self):
        resp = self.client.get("/api/timeseries/1")
        self.assertEqual(resp.status_code, 200)
        self.assertGreater(len(self._json(resp)["monthly"]), 0)

    def test_shap(self):
        resp = self.client.get("/api/shap")
        self.assertEqual(resp.status_code, 200)
        data = self._json(resp)
        self.assertIn("importance", data)
        self.assertIsInstance(data.get("dependence"), list)

    def test_scenarios(self):
        resp = self.client.get("/api/scenarios")
        self.assertEqual(resp.status_code, 200)
        self.assertGreater(len(self._json(resp)["scenarios"]), 0)

    def test_future_projection(self):
        resp = self.client.get("/api/future_projection")
        self.assertEqual(resp.status_code, 200)
        data = self._json(resp)
        self.assertIn("baseline_uhi", data)
        self.assertGreater(data["baseline_uhi"], 0)

    def test_predict(self):
        payload = {
            "ndvi": 0.3, "built_up_pct": 60, "water_proximity_km": 2.0,
            "pop_density_per_km2": 12000, "temp_lag1": 26.0,
            "humidity_pct": 65.0, "wind_speed_kmh": 12.0,
            "solar_rad_wm2": 5500.0, "month": 6, "year": 2024,
        }
        resp = self.client.post("/api/predict", json=payload)
        self.assertEqual(resp.status_code, 200, resp.data)
        self.assertIsInstance(self._json(resp)["prediction"], float)


if __name__ == "__main__":
    unittest.main()
