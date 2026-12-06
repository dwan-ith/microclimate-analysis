# SPDX-License-Identifier: Apache-2.0
"""
app.py
======
Flask web server — Bengaluru Microclimate ML Dashboard
Exposes rich REST API consumed by the SPA frontend.

Start: python app.py
Open:  http://localhost:5000
"""
from __future__ import annotations
import sys

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import base64
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

from feature_engineering import (
    POP_REF,
    SOLAR_REF,
    build_feature_table,
    get_feature_columns,
    get_feature_labels,
)

warnings.filterwarnings("ignore")

ROOT     = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MDL_DIR  = ROOT / "models"
TMPL_DIR = ROOT / "templates"

app = Flask(__name__, template_folder=str(TMPL_DIR))

# Cache the (large) raw CSV between requests; invalidate when the file changes.
_RAW_CACHE: dict = {}

# ─────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────

def _img_b64(path: Path) -> str | None:
    if path.exists():
        return base64.b64encode(path.read_bytes()).decode()
    return None

def _load_meta() -> dict:
    p = MDL_DIR / "metadata.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

def _load_manifest() -> dict:
    p = DATA_DIR / "data_manifest.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

def _active_data_path() -> Path | None:
    # Prefer the real dataset, fall back to the synthetic one.
    for name in ["bangalore_real_daily.csv", "bangalore_microclimate_daily.csv"]:
        p = DATA_DIR / name
        if p.exists():
            return p
    return None

def _data_source_label() -> str:
    p = _active_data_path()
    if p is None:
        return "No dataset"
    manifest = _load_manifest()
    if p.name == "bangalore_real_daily.csv":
        if manifest.get("dataset_file") == p.name and manifest.get("source") == "real":
            return "Real (Open-Meteo + NASA POWER; UHI derived)"
        return "Real weather (UHI derived)"
    return "Synthetic (research-calibrated)"

def _load_raw() -> pd.DataFrame | None:
    p = _active_data_path()
    if p is None:
        return None
    key = (str(p), p.stat().st_mtime_ns)
    if _RAW_CACHE.get("key") != key:
        _RAW_CACHE["df"] = pd.read_csv(p, parse_dates=["date"])
        _RAW_CACHE["key"] = key
        _RAW_CACHE["path"] = p
    return _RAW_CACHE["df"]

def _load_results() -> list[dict]:
    p = MDL_DIR / "model_results.csv"
    return pd.read_csv(p).to_dict("records") if p.exists() else []

def _is_trained() -> bool:
    return (MDL_DIR / "best_model.joblib").exists()

def _load_model():
    p = MDL_DIR / "best_model.joblib"
    return joblib.load(p) if p.exists() else None

# ─────────────────────────────────────────────────────────────
# Pages
# ─────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")

# ─────────────────────────────────────────────────────────────
# API — Status & Meta
# ─────────────────────────────────────────────────────────────

@app.route("/api/status")
def api_status():
    raw = _load_raw()
    p = _active_data_path()
    return jsonify({
        "trained":     _is_trained(),
        "has_data":    raw is not None,
        "meta":        _load_meta(),
        "data_source": _data_source_label(),
        "data_file":   p.name if p else None,
        "data_range":  ([str(raw["date"].min().date()), str(raw["date"].max().date())]
                        if raw is not None else None),
        "manifest":    _load_manifest(),
    })

@app.route("/api/health")
def api_health():
    raw = _load_raw()
    ok = raw is not None and _is_trained()
    return jsonify({
        "status": "ok" if ok else "degraded",
        "trained": _is_trained(),
        "has_data": raw is not None,
    }), (200 if ok else 503)

# ─────────────────────────────────────────────────────────────
# API — Overview (hero stats + yearly/monthly/category trends)
# ─────────────────────────────────────────────────────────────

@app.route("/api/overview")
def api_overview():
    raw  = _load_raw()
    meta = _load_meta()
    if raw is None:
        return jsonify({"error": "Dataset not found."}), 404

    yearly  = raw.groupby("year")["uhi_intensity_c"].mean().reset_index()
    cat     = raw.groupby("category")["uhi_intensity_c"].mean().sort_values(ascending=False).reset_index()
    monthly = raw.groupby("month")["uhi_intensity_c"].mean().reset_index()
    month_names = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    monthly["month_name"] = monthly["month"].apply(lambda m: month_names[m-1])

    # Also compute temp trend per year
    temp_trend = raw.groupby("year")["temp_mean_c"].mean().reset_index()

    stations = (raw.groupby(["station_id","name","category","latitude","longitude"], as_index=False)
                   .agg(
                       mean_uhi=("uhi_intensity_c","mean"),
                       max_uhi=("uhi_intensity_c","max"),
                       min_uhi=("uhi_intensity_c","min"),
                       mean_temp=("temp_mean_c","mean"),
                       mean_rainfall=("rainfall_mm","mean"),
                       ndvi=("ndvi","first"),
                       built_up_pct=("built_up_pct","first"),
                       water_proximity_km=("water_proximity_km","first"),
                       elevation_m=("elevation_m","first"),
                       pop_density_per_km2=("pop_density_per_km2","first"),
                   ))
    for col in ["mean_uhi","max_uhi","min_uhi","mean_temp","mean_rainfall"]:
        stations[col] = stations[col].round(3)

    return jsonify({
        "yearly_uhi":   yearly.rename(columns={"uhi_intensity_c":"uhi"}).to_dict("records"),
        "category_uhi": cat.rename(columns={"uhi_intensity_c":"uhi"}).to_dict("records"),
        "monthly_uhi":  monthly.rename(columns={"uhi_intensity_c":"uhi"}).to_dict("records"),
        "temp_trend":   temp_trend.rename(columns={"temp_mean_c":"temp"}).to_dict("records"),
        "stations":     stations.to_dict("records"),
        "summary": {
            "n_stations":  int(raw["station_id"].nunique()),
            "date_range":  f"{raw['date'].min().date()} to {raw['date'].max().date()}",
            "years":       int(raw["year"].nunique()),
            "total_rows":  int(len(raw)),
            "mean_uhi":    round(float(raw["uhi_intensity_c"].mean()), 3),
            "max_uhi":     round(float(raw["uhi_intensity_c"].max()), 3),
            "min_uhi":     round(float(raw["uhi_intensity_c"].min()), 3),
            "hottest_station": str(stations.loc[stations["mean_uhi"].idxmax(), "name"]),
            "coolest_station": str(stations.loc[stations["mean_uhi"].idxmin(), "name"]),
        },
        "data_source": _data_source_label(),
        "meta": meta,
    })

# ─────────────────────────────────────────────────────────────
# API — Heatmap data (lat/lon/uhi per month, per year)
# ─────────────────────────────────────────────────────────────

@app.route("/api/heatmap")
def api_heatmap():
    raw = _load_raw()
    if raw is None:
        return jsonify({"error": "Dataset not found."}), 404

    month = int(request.args.get("month", 0))   # 0 = all months
    year  = int(request.args.get("year",  0))   # 0 = all years

    df = raw.copy()
    if month > 0:
        df = df[df["month"] == month]
    if year > 0:
        df = df[df["year"] == year]

    agg = (df.groupby(["station_id","name","category","latitude","longitude",
                        "ndvi","built_up_pct","water_proximity_km","elevation_m",
                        "pop_density_per_km2"], as_index=False)
             .agg(
                 uhi=("uhi_intensity_c","mean"),
                 temp=("temp_mean_c","mean"),
                 rainfall=("rainfall_mm","mean"),
             ))
    agg["uhi"]      = agg["uhi"].round(3)
    agg["temp"]     = agg["temp"].round(2)
    agg["rainfall"] = agg["rainfall"].round(2)

    return jsonify({"points": agg.to_dict("records")})

# ─────────────────────────────────────────────────────────────
# API — Per-station full time series
# ─────────────────────────────────────────────────────────────

@app.route("/api/timeseries/<int:station_id>")
def api_timeseries(station_id: int):
    raw = _load_raw()
    if raw is None:
        return jsonify({"error": "Dataset not found."}), 404

    df = raw[raw["station_id"] == station_id].copy()
    if df.empty:
        return jsonify({"error": f"Station {station_id} not found"}), 404

    # Monthly aggregation for performance
    df["ym"] = df["date"].dt.to_period("M").astype(str)
    monthly = df.groupby("ym").agg(
        uhi=("uhi_intensity_c","mean"),
        temp=("temp_mean_c","mean"),
        rainfall=("rainfall_mm","sum"),
    ).reset_index()

    info = {
        "station_id":   station_id,
        "name":         df["name"].iloc[0],
        "category":     df["category"].iloc[0],
        "ndvi":         float(df["ndvi"].iloc[0]),
        "built_up_pct": float(df["built_up_pct"].iloc[0]),
        "latitude":     float(df["latitude"].iloc[0]),
        "longitude":    float(df["longitude"].iloc[0]),
    }

    return jsonify({
        "info":    info,
        "monthly": monthly.round(3).to_dict("records"),
    })

# ─────────────────────────────────────────────────────────────
# API — Yearly UHI per station (animated map data)
# ─────────────────────────────────────────────────────────────

@app.route("/api/yearly_station")
def api_yearly_station():
    raw = _load_raw()
    if raw is None:
        return jsonify({"error": "Dataset not found."}), 404

    agg = (raw.groupby(["year","station_id","name","category","latitude","longitude",
                          "ndvi","built_up_pct"], as_index=False)
              .agg(
                  uhi=("uhi_intensity_c","mean"),
                  temp=("temp_mean_c","mean"),
                  rainfall=("rainfall_mm","mean"),
              ))
    agg["uhi"]  = agg["uhi"].round(3)
    agg["temp"] = agg["temp"].round(2)

    # Group by year for easy JS consumption
    result = {}
    for year, grp in agg.groupby("year"):
        result[int(year)] = grp.drop(columns=["year"]).to_dict("records")

    return jsonify({"by_year": result, "years": sorted(result.keys())})

# ─────────────────────────────────────────────────────────────
# API — Models comparison
# ─────────────────────────────────────────────────────────────

@app.route("/api/models")
def api_models():
    return jsonify({"results": _load_results(), "meta": _load_meta()})

# ─────────────────────────────────────────────────────────────
# API — SHAP explainability
# ─────────────────────────────────────────────────────────────

@app.route("/api/shap")
def api_shap():
    imp_path = MDL_DIR / "shap_feature_importance.csv"
    if not imp_path.exists():
        return jsonify({"error": "SHAP data not found."}), 404
    imp = pd.read_csv(imp_path)
    labels = get_feature_labels()

    dependence = []
    for p in sorted(MDL_DIR.glob("shap_dependence_*.png")):
        feat = p.stem.replace("shap_dependence_", "")
        dependence.append({
            "feature": feat,
            "label":   labels.get(feat, feat),
            "b64":     _img_b64(p),
        })

    return jsonify({
        "importance":    imp.to_dict("records"),
        "beeswarm_b64":  _img_b64(MDL_DIR / "shap_beeswarm.png"),
        "bar_b64":       _img_b64(MDL_DIR / "shap_bar.png"),
        "dependence":    dependence,
        # Legacy keys retained for older frontends.
        "dep_built_b64": _img_b64(MDL_DIR / "shap_dependence_built_up_pct.png"),
        "dep_ndvi_b64":  _img_b64(MDL_DIR / "shap_dependence_ndvi.png"),
    })

# ─────────────────────────────────────────────────────────────
# API — Scenario analysis
# ─────────────────────────────────────────────────────────────

@app.route("/api/scenarios")
def api_scenarios():
    p = MDL_DIR / "scenario_analysis.csv"
    if not p.exists():
        return jsonify({"error": "Scenario data not found."}), 404
    return jsonify({"scenarios": pd.read_csv(p).round(4).to_dict("records")})

# ─────────────────────────────────────────────────────────────
# API — Test predictions (actual vs predicted)
# ─────────────────────────────────────────────────────────────

@app.route("/api/predictions")
def api_predictions():
    p = MDL_DIR / "test_predictions.csv"
    if not p.exists():
        return jsonify({"error": "Predictions not found."}), 404
    df = pd.read_csv(p, parse_dates=["date"])
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")

    # Per-station accuracy summary
    acc = df.groupby(["station_id","name","category"]).apply(
        lambda g: pd.Series({
            "mae":  round(float(np.mean(np.abs(g["prediction"] - g["uhi_intensity_c"]))), 4),
            "rmse": round(float(np.sqrt(np.mean((g["prediction"] - g["uhi_intensity_c"])**2))), 4),
            "n":    len(g),
        })
    ).reset_index()

    return jsonify({
        "predictions": df.to_dict("records"),
        "station_accuracy": acc.to_dict("records"),
    })

# ─────────────────────────────────────────────────────────────
# API — Live prediction (POST)
# ─────────────────────────────────────────────────────────────

@app.route("/api/predict", methods=["POST"])
def api_predict():
    """
    POST JSON body with feature values, returns predicted UHI.
    Key fields: ndvi, built_up_pct, water_proximity_km, elevation_m,
    pop_density_per_km2, month, year, temp_lag1, humidity_pct,
    wind_speed_kmh, solar_rad_wm2, rain_roll7, uhi_lag1.

    Note: temp_roll3/temp_roll7 are approximated with temp_lag1 for a
    single-day what-if request; the historical pipeline uses true rolling
    means. This is documented in the simulator.
    """
    model = _load_model()
    meta  = _load_meta()
    if model is None:
        return jsonify({"error": "Model not trained yet."}), 503

    data = request.json or {}
    try:
        import math
        month      = int(data.get("month", 6))
        year       = int(data.get("year", 2024))
        ndvi       = float(data.get("ndvi", 0.30))
        built      = float(data.get("built_up_pct", 50))
        water      = float(data.get("water_proximity_km", 2.0))
        elev       = float(data.get("elevation_m", 900))
        pop        = float(data.get("pop_density_per_km2", 10000))
        temp_lag1  = float(data.get("temp_lag1", 25.0))
        rain_roll7 = float(data.get("rain_roll7", 10.0))
        uhi_lag1   = float(data.get("uhi_lag1", 1.0))
        humidity   = float(data.get("humidity_pct", 60.0))
        wind       = float(data.get("wind_speed_kmh", 15.0))
        solar      = float(data.get("solar_rad_wm2", 5500.0))

        # Temporal encodings
        doy = (pd.Timestamp(year=year, month=month, day=15)).day_of_year
        doy_sin = math.sin(2 * math.pi * doy / 365.25)
        doy_cos = math.cos(2 * math.pi * doy / 365.25)
        is_monsoon   = 1 if month in [6,7,8,9] else 0
        years_since  = year - 2015

        # Interaction features (must match feature_engineering.py)
        built_x_low_ndvi      = built * (1 - ndvi)
        green_water_index     = ndvi - water / 10.0
        urbanization_pressure = (
            0.5 * (built / 100.0)
            + 0.3 * min(max(pop / POP_REF, 0.0), 1.0)
            + 0.2 * (1 - ndvi)
        )
        heat_index = (
            temp_lag1
            + 0.33 * (humidity / 100.0 * 6.105
                      * math.exp(17.27 * temp_lag1 / (237.7 + temp_lag1)))
            - 4.0
        )
        solar_urban_heat = (
            min(max(solar / SOLAR_REF, 0.0), 1.0) * (built / 100.0)
        )

        feature_cols = meta.get("feature_columns") or get_feature_columns()

        feat_dict = {
            "ndvi": ndvi, "built_up_pct": built, "water_proximity_km": water,
            "elevation_m": elev, "pop_density_per_km2": pop,
            "doy_sin": doy_sin, "doy_cos": doy_cos, "is_monsoon": is_monsoon,
            "years_since_2015": years_since, "month": month,
            "temp_lag1": temp_lag1, "temp_roll3": temp_lag1, "temp_roll7": temp_lag1,
            "rain_roll7": rain_roll7, "uhi_lag1": uhi_lag1,
            "built_x_low_ndvi": built_x_low_ndvi,
            "green_water_index": green_water_index,
            "urbanization_pressure": urbanization_pressure,
            "humidity_pct": humidity,
            "wind_speed_kmh": wind,
            "solar_rad_wm2": solar,
            "et0_mm": float(data.get("et0_mm", 4.0)),
            "humidity_roll3": humidity,
            "wind_roll3": wind,
            "heat_index": heat_index,
            "solar_urban_heat": solar_urban_heat,
        }

        X = pd.DataFrame([{k: feat_dict.get(k, 0) for k in feature_cols}])
        pred = float(model.predict(X)[0])

        return jsonify({
            "prediction": round(pred, 3),
            "interpretation": (
                "Very High UHI" if pred > 5 else
                "High UHI" if pred > 3 else
                "Moderate UHI" if pred > 1 else
                "Low UHI" if pred > 0 else "Cooler than rural"
            ),
            "inputs": feat_dict,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400

# ─────────────────────────────────────────────────────────────
# API — EDA images
# ─────────────────────────────────────────────────────────────

@app.route("/api/eda_images")
def api_eda_images():
    return jsonify({
        "yearly":    _img_b64(MDL_DIR / "yearly_uhi_trend.png"),
        "category":  _img_b64(MDL_DIR / "category_uhi_bar.png"),
        "seasonal":  _img_b64(MDL_DIR / "monthly_uhi_seasonality.png"),
        "ndvi_uhi":  _img_b64(MDL_DIR / "ndvi_vs_uhi.png"),
        "humidity":  _img_b64(MDL_DIR / "uhi_vs_humidity.png"),
    })

# ─────────────────────────────────────────────────────────────
# API — Correlation matrix per station pair
# ─────────────────────────────────────────────────────────────

@app.route("/api/correlation")
def api_correlation():
    raw = _load_raw()
    if raw is None:
        return jsonify({"error": "Dataset not found."}), 404

    cols = ["uhi_intensity_c","temp_mean_c","rainfall_mm","ndvi","built_up_pct",
            "water_proximity_km","elevation_m","pop_density_per_km2"]
    available = [c for c in cols if c in raw.columns]
    corr = raw[available].corr().round(3)
    return jsonify({
        "labels": available,
        "matrix": corr.values.tolist(),
    })

# ─────────────────────────────────────────────────────────────
# API — Future projection scenarios
# ─────────────────────────────────────────────────────────────

@app.route("/api/future_projection")
def api_future_projection():
    """
    Projects UHI intensity for the 11 years after the latest data year under
    three illustrative trajectories (see docs.md §10.5):
    - BAU (business as usual): +0.03 °C/yr
    - Green City: -0.05 °C/yr
    - Dense City: +0.08 °C/yr
    The baseline is the model's mean prediction for the latest complete year.
    """
    raw   = _load_raw()
    model = _load_model()
    meta  = _load_meta()
    if raw is None or model is None:
        return jsonify({"error": "Model or data not found."}), 404

    feature_cols = meta.get("feature_columns") or get_feature_columns()
    data_years   = sorted(int(y) for y in raw["year"].unique())
    baseline_year = 2024 if 2024 in data_years else data_years[-1]

    # Use the latest complete year as the baseline and average over all stations.
    baseline = raw[raw["year"] == baseline_year].copy()
    baseline_feat = build_feature_table(baseline)
    if baseline_feat.empty:
        return jsonify({"error": "No baseline rows available."}), 404
    baseline_feat = baseline_feat[
        [c for c in feature_cols if c in baseline_feat.columns]
    ].copy()
    for c in feature_cols:
        if c not in baseline_feat.columns:
            baseline_feat[c] = 0

    base_uhi = float(np.mean(model.predict(baseline_feat[feature_cols])))

    results = {"bau": [], "green": [], "dense": []}
    years   = list(range(baseline_year + 1, baseline_year + 12))

    for year in years:
        delta = year - baseline_year
        results["bau"].append({
            "year": year,
            "uhi": round(base_uhi + 0.03 * delta, 3),
        })
        results["green"].append({
            "year": year,
            "uhi": round(base_uhi - 0.05 * delta, 3),
        })
        results["dense"].append({
            "year": year,
            "uhi": round(base_uhi + 0.08 * delta, 3),
        })

    return jsonify({
        "projections": results,
        "baseline_year": baseline_year,
        "baseline_uhi": round(base_uhi, 3),
    })


if __name__ == "__main__":
    print("=" * 55)
    print("  Bengaluru Microclimate ML Dashboard")
    print("  http://localhost:5000")
    print("=" * 55)
    if not _is_trained():
        print("  [WARN] Model not trained yet. Run: python train_model.py")
    app.run(debug=False, port=5000, use_reloader=False)
