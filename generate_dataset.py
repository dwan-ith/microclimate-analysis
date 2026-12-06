# SPDX-License-Identifier: Apache-2.0
"""
generate_dataset.py
====================
Generates a research-calibrated SYNTHETIC 12-year (2015-2026) daily
microclimate dataset for 18 locations across Bangalore. This is an explicit
offline fallback only; the committed primary dataset is the real
``data/bangalore_real_daily.csv`` produced by ``fetch_real_data.py``.
"""

import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(42)

DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(exist_ok=True)

START_DATE = "2015-01-01"
END_DATE = "2026-12-31"

MONTH_MEAN_TEMP = {
    1: 21.5, 2: 23.5, 3: 26.0, 4: 27.5, 5: 27.0, 6: 24.5,
    7: 23.5, 8: 23.3, 9: 23.8, 10: 23.5, 11: 21.5, 12: 20.0,
}
MONTH_DIURNAL_RANGE = {
    1: 13.0, 2: 13.5, 3: 13.0, 4: 11.5, 5: 10.0, 6: 7.0,
    7: 6.0,  8: 6.0,  9: 6.5,  10: 8.0, 11: 10.5, 12: 12.5,
}
MONTH_MEAN_RH = {
    1: 60, 2: 55, 3: 50, 4: 55, 5: 60, 6: 75,
    7: 80, 8: 80, 9: 78, 10: 75, 11: 70, 12: 65,
}
MONTH_RAINFALL = {
    1: 2,  2: 5,  3: 5,   4: 40,  5: 110, 6: 90,
    7: 100, 8: 130, 9: 180, 10: 170, 11: 60,  12: 15,
}
MONTH_UHI_MULTIPLIER = {
    1: 1.25, 2: 1.2, 3: 1.1, 4: 1.0,  5: 0.95, 6: 0.75,
    7: 0.7,  8: 0.7, 9: 0.8, 10: 0.9, 11: 1.05, 12: 1.2,
}

BASE_WARMING_TREND_PER_YEAR = 0.020
UHI_INTENSIFICATION_PER_YEAR = 0.0013


def build_station_table():
    """Load station metadata (embedded so the app is self-contained)."""
    rows = [
        (1,  "Bannerghatta Forest Edge",  "Rural Reference",             12.7990, 77.5773, 0.65, 8,  3.5, 890, 400),
        (2,  "Lalbagh Botanical Garden",  "Urban Green",                 12.9507, 77.5848, 0.55, 15, 0.3, 920, 8000),
        (3,  "Cubbon Park",               "Urban Green",                 12.9763, 77.5929, 0.50, 20, 1.0, 910, 9000),
        (4,  "MG Road CBD",               "Urban Core",                  12.9758, 77.6045, 0.08, 92, 4.0, 900, 22000),
        (5,  "Malleshwaram",              "Mature Residential",          13.0035, 77.5709, 0.30, 65, 2.5, 920, 18000),
        (6,  "Jayanagar",                 "Mature Residential",          12.9250, 77.5938, 0.28, 68, 1.8, 870, 17000),
        (7,  "Indiranagar",               "Dense Residential-Commercial",12.9719, 77.6412, 0.18, 78, 3.0, 900, 19000),
        (8,  "Koramangala",               "Dense Commercial",            12.9352, 77.6245, 0.15, 82, 1.2, 880, 20000),
        (9,  "Whitefield",                "IT Corridor",                 12.9698, 77.7500, 0.20, 75, 2.0, 900, 12000),
        (10, "Electronic City",           "IT Corridor",                 12.8452, 77.6602, 0.22, 72, 5.0, 870, 10000),
        (11, "Sarjapur Road",             "IT Corridor Rapid Growth",    12.9010, 77.6874, 0.18, 70, 1.5, 890, 11000),
        (12, "Bellandur",                 "Lake-Adjacent Urban",         12.9304, 77.6784, 0.20, 68, 0.4, 880, 14000),
        (13, "Hebbal",                    "Lake-Adjacent Urban",         13.0358, 77.5970, 0.32, 58, 0.5, 920, 13000),
        (14, "Yelahanka",                 "Suburban Airport Vicinity",   13.1005, 77.5963, 0.35, 50, 2.2, 920, 9000),
        (15, "Banashankari",              "Residential",                 12.9250, 77.5468, 0.32, 60, 2.0, 850, 15000),
        (16, "RR Nagar",                  "Developing Suburban",         12.9230, 77.5230, 0.30, 55, 3.0, 860, 12000),
        (17, "JP Nagar",                  "Residential",                 12.9077, 77.5906, 0.30, 62, 1.5, 860, 16000),
        (18, "Devanahalli Periurban",     "Peri-Urban Growth Corridor",  13.2475, 77.6826, 0.45, 30, 4.0, 900, 2000),
    ]
    cols = ["station_id","name","category","latitude","longitude",
            "ndvi","built_up_pct","water_proximity_km","elevation_m","pop_density_per_km2"]
    return pd.DataFrame(rows, columns=cols)


def uhi_offset(built_up_pct, ndvi, water_proximity_km, elevation_m):
    built_term = 4.5 * (built_up_pct / 100.0)
    veg_term   = -4.0 * ndvi
    water_term = -1.8 / (1.0 + water_proximity_km)
    elev_term  = -0.003 * (elevation_m - 900.0)
    return built_term + veg_term + water_term + elev_term


def generate():
    stations = build_station_table()
    dates = pd.date_range(START_DATE, END_DATE, freq="D")

    df_dates = pd.DataFrame({"date": dates})
    df_dates["year"]             = df_dates["date"].dt.year
    df_dates["month"]            = df_dates["date"].dt.month
    df_dates["day_of_year"]      = df_dates["date"].dt.dayofyear
    df_dates["years_since_start"]= (df_dates["date"] - pd.Timestamp(START_DATE)).dt.days / 365.25

    df = df_dates.merge(stations, how="cross")

    base_mean     = df["month"].map(MONTH_MEAN_TEMP)
    diurnal_range = df["month"].map(MONTH_DIURNAL_RANGE)
    base_rh       = df["month"].map(MONTH_MEAN_RH)
    base_rain     = df["month"].map(MONTH_RAINFALL)
    uhi_mult      = df["month"].map(MONTH_UHI_MULTIPLIER)

    annual_phase    = 2 * np.pi * (df["day_of_year"] - 30) / 365.25
    seasonal_refine = 1.2 * np.sin(annual_phase)

    trend  = (BASE_WARMING_TREND_PER_YEAR + UHI_INTENSIFICATION_PER_YEAR * df["built_up_pct"]) * df["years_since_start"]
    offset = uhi_offset(df["built_up_pct"], df["ndvi"], df["water_proximity_km"], df["elevation_m"]) * uhi_mult

    daily_noise = RNG.normal(0, 0.9, size=len(df))
    temp_mean   = base_mean + seasonal_refine + trend + offset + daily_noise
    temp_min    = temp_mean - diurnal_range / 2 + offset * (1.3 - 1.0) * uhi_mult
    temp_max    = temp_mean + diurnal_range / 2 + offset * (0.7 - 1.0) * uhi_mult

    rh = (base_rh - 18*(df["built_up_pct"]/100.0) + 22*df["ndvi"]
          + 6/(1+df["water_proximity_km"]) + RNG.normal(0, 4, size=len(df))).clip(15, 100)

    rain_local_factor = 1.0 + 0.15*(df["ndvi"] - df["ndvi"].mean())
    rain_scale = (base_rain / 30.0 / 1.4).clip(lower=0.01)
    daily_rain = RNG.gamma(1.4, rain_scale) * rain_local_factor
    is_dry     = RNG.random(len(df)) < ((1 - base_rain / base_rain.max()) * 0.55)
    daily_rain = np.where(is_dry, 0.0, daily_rain)

    df["temp_mean_c"]           = temp_mean.round(2)
    df["temp_min_c"]            = temp_min.round(2)
    df["temp_max_c"]            = temp_max.round(2)
    df["relative_humidity_pct"] = rh.round(1)
    df["rainfall_mm"]           = daily_rain.round(2)

    ref = df[df["station_id"] == 1][["date","temp_mean_c"]].rename(columns={"temp_mean_c":"ref_temp_mean_c"})
    df  = df.merge(ref, on="date", how="left")
    df["uhi_intensity_c"] = (df["temp_mean_c"] - df["ref_temp_mean_c"]).round(2)
    df = df.drop(columns=["years_since_start","ref_temp_mean_c"])

    cols = ["date","station_id","name","category","latitude","longitude",
            "ndvi","built_up_pct","water_proximity_km","elevation_m","pop_density_per_km2",
            "year","month","day_of_year",
            "temp_mean_c","temp_min_c","temp_max_c",
            "relative_humidity_pct","rainfall_mm","uhi_intensity_c"]
    return df[cols].sort_values(["station_id","date"]).reset_index(drop=True)


if __name__ == "__main__":
    print("Generating dataset...")
    df = generate()
    out = DATA_DIR / "bangalore_microclimate_daily.csv"
    df.to_csv(out, index=False)
    print(f"  Wrote {len(df):,} rows | {df['station_id'].nunique()} stations | "
          f"{df['date'].min().date()} → {df['date'].max().date()}")
    print("\nMean UHI intensity by station category:")
    print(df.groupby("category")["uhi_intensity_c"].mean().sort_values(ascending=False))
