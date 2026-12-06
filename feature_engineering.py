# SPDX-License-Identifier: Apache-2.0
"""
feature_engineering.py
=======================
Turns the raw daily microclimate table into an ML-ready feature matrix.

Feature groups
--------------
1. Static land-cover / geography features (per station):
   ndvi, built_up_pct, water_proximity_km, elevation_m, pop_density_per_km2
2. Temporal features:
   month, day_of_year (cyclically encoded), year, is_monsoon
3. Real meteorological features (from APIs):
   humidity_pct, dew_point_c, wind_speed_kmh, solar_rad_wm2, et0_mm
4. Lag / momentum features (per station time series):
   previous day temp, 3-day and 7-day rolling means, 7-day rolling rainfall
   humidity 3-day rolling, wind 3-day rolling
5. Interaction features (the "why" features for XAI):
   built_x_low_ndvi, green_water_index, urbanization_pressure,
   heat_index (temp × humidity), solar_urban_heat (solar × built_up)
"""
from __future__ import annotations
import numpy as np
import pandas as pd

MONSOON_MONTHS = {6, 7, 8, 9}

# Fixed reference scales (instead of dataset maxima) so that training-time and
# live-prediction feature values are computed identically. 22,000 /km² is the
# densest station in the network; 8,000 Wh/m²/day is a clear-sky tropical
# daily insolation reference (1 MJ/m² = 277.78 Wh/m²).
POP_REF   = 22_000.0
SOLAR_REF = 8_000.0

STATIC_FEATURES = [
    "ndvi", "built_up_pct", "water_proximity_km", "elevation_m", "pop_density_per_km2",
]
TEMPORAL_FEATURES = ["doy_sin", "doy_cos", "is_monsoon", "years_since_2015", "month"]

# Real met features — gracefully absent if NASA POWER fetch failed
MET_FEATURES = ["humidity_pct", "wind_speed_kmh", "solar_rad_wm2", "et0_mm"]

LAG_FEATURES = [
    "temp_lag1", "temp_roll3", "temp_roll7", "rain_roll7", "uhi_lag1",
    "humidity_roll3", "wind_roll3",
]
INTERACTION_FEATURES = [
    "built_x_low_ndvi", "green_water_index", "urbanization_pressure",
    "heat_index", "solar_urban_heat",
]

ALL_FEATURES = (
    STATIC_FEATURES
    + TEMPORAL_FEATURES
    + MET_FEATURES
    + LAG_FEATURES
    + INTERACTION_FEATURES
)

FEATURE_LABELS = {
    "ndvi":                   "NDVI (Vegetation Index)",
    "built_up_pct":           "Built-up Area %",
    "water_proximity_km":     "Water Proximity (km)",
    "elevation_m":            "Elevation (m)",
    "pop_density_per_km2":    "Population Density",
    "doy_sin":                "Day-of-Year Sin",
    "doy_cos":                "Day-of-Year Cos",
    "is_monsoon":             "Monsoon Season Flag",
    "years_since_2015":       "Years Since 2015",
    "month":                  "Month",
    "humidity_pct":           "Relative Humidity (%)",
    "wind_speed_kmh":         "Wind Speed (km/h)",
    "solar_rad_wm2":          "Solar Radiation (Wh/m²/day)",
    "et0_mm":                 "Evapotranspiration (mm)",
    "temp_lag1":              "Prev-Day Temperature",
    "temp_roll3":             "3-Day Rolling Avg Temp",
    "temp_roll7":             "7-Day Rolling Avg Temp",
    "rain_roll7":             "7-Day Rolling Rainfall",
    "uhi_lag1":               "Prev-Day UHI Intensity",
    "humidity_roll3":         "3-Day Rolling Humidity",
    "wind_roll3":             "3-Day Rolling Wind Speed",
    "built_x_low_ndvi":       "Built-up × Low-NDVI (Concrete Jungle)",
    "green_water_index":      "Green-Water Cooling Index",
    "urbanization_pressure":  "Urbanization Pressure Index",
    "heat_index":             "Heat Index (Temp × Humidity)",
    "solar_urban_heat":       "Solar × Urban Heat Amplifier",
}


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["doy_sin"]          = np.sin(2 * np.pi * df["day_of_year"] / 365.25)
    df["doy_cos"]          = np.cos(2 * np.pi * df["day_of_year"] / 365.25)
    df["is_monsoon"]       = df["month"].isin(MONSOON_MONTHS).astype(int)
    df["years_since_2015"] = df["year"] - 2015
    return df


def add_met_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensures real meteorological columns exist. If missing (old synthetic
    dataset), fills with NaN — the model uses SimpleImputer to handle these.
    If wind_speed_2m_ms is present (from NASA POWER), convert to km/h.
    Accepts either ``humidity_pct`` (fetcher output) or the legacy
    ``relative_humidity_pct`` column (generated dataset).
    """
    df = df.copy()

    if "humidity_pct" not in df.columns and "relative_humidity_pct" in df.columns:
        df["humidity_pct"] = df["relative_humidity_pct"]

    # Prefer Open-Meteo's wind_speed_kmh; fallback to NASA's ws2m (m/s → km/h)
    if "wind_speed_kmh" not in df.columns:
        if "wind_speed_2m_ms" in df.columns:
            df["wind_speed_kmh"] = (df["wind_speed_2m_ms"] * 3.6).round(2)
        else:
            df["wind_speed_kmh"] = np.nan

    for col in ["humidity_pct", "solar_rad_wm2", "et0_mm"]:
        if col not in df.columns:
            df[col] = np.nan

    return df


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["station_id", "date"]).copy()
    grp = df.groupby("station_id", sort=False)

    df["temp_lag1"]     = grp["temp_mean_c"].shift(1)
    df["temp_roll3"]    = grp["temp_mean_c"].transform(lambda s: s.shift(1).rolling(3).mean())
    df["temp_roll7"]    = grp["temp_mean_c"].transform(lambda s: s.shift(1).rolling(7).mean())
    df["rain_roll7"]    = grp["rainfall_mm"].transform(lambda s: s.shift(1).rolling(7).sum())
    df["uhi_lag1"]      = grp["uhi_intensity_c"].shift(1)

    if "humidity_pct" in df.columns:
        df["humidity_roll3"] = grp["humidity_pct"].transform(
            lambda s: s.shift(1).rolling(3).mean()
        )
    else:
        df["humidity_roll3"] = np.nan

    if "wind_speed_kmh" in df.columns:
        df["wind_roll3"] = grp["wind_speed_kmh"].transform(
            lambda s: s.shift(1).rolling(3).mean()
        )
    else:
        df["wind_roll3"] = np.nan

    return df.dropna(subset=["temp_lag1"]).reset_index(drop=True)


def add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # "concrete jungle" index
    df["built_x_low_ndvi"]      = df["built_up_pct"] * (1 - df["ndvi"])
    # cooling potential from green + blue infrastructure
    df["green_water_index"]      = df["ndvi"] - df["water_proximity_km"] / 10.0
    # combined urbanization pressure proxy (fixed reference scale)
    df["urbanization_pressure"]  = (
        0.5 * df["built_up_pct"] / 100.0
        + 0.3 * (df["pop_density_per_km2"] / POP_REF).clip(0, 1)
        + 0.2 * (1 - df["ndvi"])
    )
    # heat index: simplified Steadman approximation proxy
    if "humidity_pct" in df.columns:
        df["heat_index"] = (
            df["temp_mean_c"] + 0.33 * (df["humidity_pct"].fillna(60) / 100.0 * 6.105
            * np.exp(17.27 * df["temp_mean_c"] / (237.7 + df["temp_mean_c"]))) - 4.0
        )
    else:
        df["heat_index"] = df["temp_mean_c"] * 1.05  # simple proxy

    # solar radiation amplified by urban surfaces
    if "solar_rad_wm2" in df.columns and df["solar_rad_wm2"].notna().any():
        solar = df["solar_rad_wm2"].fillna(df["solar_rad_wm2"].median())
        df["solar_urban_heat"] = (
            (solar / SOLAR_REF).clip(0, 1) * (df["built_up_pct"] / 100.0)
        )
    else:
        df["solar_urban_heat"] = df["built_up_pct"] / 100.0

    return df


def build_feature_table(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = add_temporal_features(df)
    df = add_met_features(df)
    df = add_interaction_features(df)
    df = add_lag_features(df)
    return df


def get_feature_columns() -> list[str]:
    return list(ALL_FEATURES)


def get_feature_labels() -> dict:
    return dict(FEATURE_LABELS)


if __name__ == "__main__":
    from pathlib import Path
    DATA_DIR = Path(__file__).resolve().parent / "data"
    # Prefer real data; fall back to the synthetic dataset if it exists;
    # otherwise generate the synthetic fallback on demand.
    for fname in ["bangalore_real_daily.csv", "bangalore_microclimate_daily.csv"]:
        fp = DATA_DIR / fname
        if fp.exists():
            raw = pd.read_csv(fp, parse_dates=["date"])
            print(f"Loaded: {fname} — {len(raw):,} rows")
            break
    else:
        import generate_dataset
        raw = generate_dataset.generate()
        raw.to_csv(DATA_DIR / "bangalore_microclimate_daily.csv", index=False)
        print(f"Generated synthetic fallback — {len(raw):,} rows")

    feat = build_feature_table(raw)
    feat.to_csv(DATA_DIR / "bangalore_features.csv", index=False)
    print(f"Feature table: {feat.shape[0]:,} rows x {feat.shape[1]} cols")
    print("Feature columns used by models:", ALL_FEATURES)
