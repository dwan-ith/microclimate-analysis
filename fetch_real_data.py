# SPDX-License-Identifier: Apache-2.0
"""
fetch_real_data.py
==================
Fetches REAL meteorological data for 18 Bangalore micro-climate stations
from multiple authoritative sources:

  1. Open-Meteo Archive API  - temperature, rainfall, wind, solar, ET0
     https://archive-api.open-meteo.com  (free, no key)

  2. NASA POWER API          - relative humidity, dew point, pressure
     https://power.larc.nasa.gov  (free, no key)

Data range : 2015-01-01 to 2024-12-31  (10 full years)
Output     : data/bangalore_real_daily.csv
Manifest   : data/data_manifest.json

Important: the daily weather is real reanalysis/observation data, but the
station-level UHI intensity is *derived* from a physics-informed land-cover
offset model because no public 18-station sensor network exists for Bengaluru.
The manifest records this distinction explicitly.
"""
import sys

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import hashlib
import json
import time
import urllib.request
import urllib.error
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

ROOT           = Path(__file__).resolve().parent
DATA_DIR       = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)
OUTPUT_CSV     = DATA_DIR / "bangalore_real_daily.csv"
MANIFEST_JSON  = DATA_DIR / "data_manifest.json"

START_DATE = "2015-01-01"
END_DATE   = "2024-12-31"

# 1 MJ/m² = 277.78 Wh/m²
MJ_TO_WH = 277.78

# ---------------------------------------------------------------------------
# Station table — 18 representative Bangalore locations with static attributes
# ---------------------------------------------------------------------------
STATIONS = [
    # id  name                         category                       lat        lon      ndvi  built%  water_km  elev_m  pop/km²
    (1,  "Bannerghatta Forest Edge",   "Rural Reference",             12.7990,  77.5773,  0.65,  8,    3.5,  890,  400),
    (2,  "Lalbagh Botanical Garden",   "Urban Green",                 12.9507,  77.5848,  0.55, 15,    0.3,  920, 8000),
    (3,  "Cubbon Park",                "Urban Green",                 12.9763,  77.5929,  0.50, 20,    1.0,  910, 9000),
    (4,  "MG Road CBD",                "Urban Core",                  12.9758,  77.6045,  0.08, 92,    4.0,  900,22000),
    (5,  "Malleshwaram",               "Mature Residential",          13.0035,  77.5709,  0.30, 65,    2.5,  920,18000),
    (6,  "Jayanagar",                  "Mature Residential",          12.9250,  77.5938,  0.28, 68,    1.8,  870,17000),
    (7,  "Indiranagar",                "Dense Residential-Commercial",12.9719,  77.6412,  0.18, 78,    3.0,  900,19000),
    (8,  "Koramangala",                "Dense Commercial",            12.9352,  77.6245,  0.15, 82,    1.2,  880,20000),
    (9,  "Whitefield",                 "IT Corridor",                 12.9698,  77.7500,  0.20, 75,    2.0,  900,12000),
    (10, "Electronic City",            "IT Corridor",                 12.8452,  77.6602,  0.22, 72,    5.0,  870,10000),
    (11, "Sarjapur Road",              "IT Corridor Rapid Growth",    12.9010,  77.6874,  0.18, 70,    1.5,  890,11000),
    (12, "Bellandur",                  "Lake-Adjacent Urban",         12.9304,  77.6784,  0.20, 68,    0.4,  880,14000),
    (13, "Hebbal",                     "Lake-Adjacent Urban",         13.0358,  77.5970,  0.32, 58,    0.5,  920,13000),
    (14, "Yelahanka",                  "Suburban Airport Vicinity",   13.1005,  77.5963,  0.35, 50,    2.2,  920, 9000),
    (15, "Banashankari",               "Residential",                 12.9250,  77.5468,  0.32, 60,    2.0,  850,15000),
    (16, "RR Nagar",                   "Developing Suburban",         12.9230,  77.5230,  0.30, 55,    3.0,  860,12000),
    (17, "JP Nagar",                   "Residential",                 12.9077,  77.5906,  0.30, 62,    1.5,  860,16000),
    (18, "Devanahalli Periurban",      "Peri-Urban Growth Corridor",  13.2475,  77.6826,  0.45, 30,    4.0,  900, 2000),
]

STATION_COLS = ["station_id","name","category","latitude","longitude",
                "ndvi","built_up_pct","water_proximity_km","elevation_m","pop_density_per_km2"]


def build_station_df():
    return pd.DataFrame(STATIONS, columns=STATION_COLS)


# ---------------------------------------------------------------------------
# SOURCE 1 — Open-Meteo Archive API (multi-location batch)
# ---------------------------------------------------------------------------
def fetch_open_meteo(stations: pd.DataFrame) -> pd.DataFrame:
    """
    Fetches daily weather from Open-Meteo Archive for all 18 stations in one
    batch request. Variables fetched:
      temperature_2m_mean / min / max
      precipitation_sum
      wind_speed_10m_max
      relative_humidity_2m_mean  (available in ERA5 archive)
      shortwave_radiation_sum    (MJ/m² when multiplied by 0.0036)
    """
    lats = ",".join(stations["latitude"].astype(str))
    lons = ",".join(stations["longitude"].astype(str))

    variables = ",".join([
        "temperature_2m_mean",
        "temperature_2m_min",
        "temperature_2m_max",
        "precipitation_sum",
        "wind_speed_10m_max",
        "shortwave_radiation_sum",
        "et0_fao_evapotranspiration",
    ])

    url = (
        f"https://archive-api.open-meteo.com/v1/archive"
        f"?latitude={lats}&longitude={lons}"
        f"&start_date={START_DATE}&end_date={END_DATE}"
        f"&daily={variables}"
        f"&wind_speed_unit=kmh"
        f"&timezone=Asia%2FKolkata"
    )

    print("  [Open-Meteo] Sending batch request for 18 stations...")
    print(f"  URL (truncated): {url[:120]}...")

    for attempt in range(4):
        try:
            time.sleep(2 + attempt * 3)
            with urllib.request.urlopen(url, timeout=120) as resp:
                raw = json.loads(resp.read())
            break
        except urllib.error.HTTPError as e:
            if e.code == 429:
                wait = 30 * (attempt + 1)
                print(f"  Rate-limited (429). Waiting {wait}s before retry {attempt+2}/4...")
                time.sleep(wait)
            else:
                raise
        except Exception as e:
            print(f"  Attempt {attempt+1} failed: {e}")
            if attempt == 3:
                raise
            time.sleep(15)

    # API returns a list when multiple locations are requested
    if isinstance(raw, dict):
        raw = [raw]

    all_dfs = []
    for i, row in stations.iterrows():
        if i >= len(raw):
            raise RuntimeError(
                f"Open-Meteo returned {len(raw)} locations for {len(stations)} stations"
            )
        d = raw[i].get("daily", {})
        solar_mj = d.get("shortwave_radiation_sum") or []
        solar_wh = [None if v is None else round(float(v) * MJ_TO_WH, 2) for v in solar_mj]
        df = pd.DataFrame({
            "date":             pd.to_datetime(d.get("time", [])),
            "temp_mean_c":      d.get("temperature_2m_mean"),
            "temp_min_c":       d.get("temperature_2m_min"),
            "temp_max_c":       d.get("temperature_2m_max"),
            "rainfall_mm":      d.get("precipitation_sum"),
            "wind_speed_kmh":   d.get("wind_speed_10m_max"),
            "solar_rad_wm2":    solar_wh,   # Wh/m²/day (converted from MJ/m²/day)
            "et0_mm":           d.get("et0_fao_evapotranspiration"),
        })
        df["station_id"] = row["station_id"]
        all_dfs.append(df)

    df_all = pd.concat(all_dfs, ignore_index=True)
    print(f"  [Open-Meteo] Fetched {len(df_all):,} rows for {len(stations)} stations [OK]")
    return df_all


# ---------------------------------------------------------------------------
# SOURCE 2 — NASA POWER API (per station, daily)
# Fetches: relative humidity (RH2M), surface pressure (PS), dew point (T2MDEW)
# ---------------------------------------------------------------------------
def fetch_nasa_power_station(lat: float, lon: float, station_name: str) -> pd.DataFrame:
    """Fetches NASA POWER daily data for a single location."""
    params = "RH2M,T2MDEW,PS,WS2M,ALLSKY_SFC_SW_DWN"
    url = (
        f"https://power.larc.nasa.gov/api/temporal/daily/point"
        f"?parameters={params}"
        f"&community=RE"
        f"&longitude={lon}&latitude={lat}"
        f"&start={START_DATE.replace('-','')}&end={END_DATE.replace('-','')}"
        f"&format=JSON"
    )

    for attempt in range(3):
        try:
            time.sleep(1.5 + attempt * 2)
            with urllib.request.urlopen(url, timeout=90) as resp:
                raw = json.loads(resp.read())
            break
        except Exception as e:
            print(f"    NASA POWER attempt {attempt+1} failed for {station_name}: {e}")
            if attempt == 2:
                return pd.DataFrame()
            time.sleep(10)

    props = raw.get("properties", {}).get("parameter", {})
    if not props:
        return pd.DataFrame()

    # NASA POWER returns dates as YYYYMMDD strings
    dates_str = list(next(iter(props.values())).keys())
    dates = pd.to_datetime(dates_str, format="%Y%m%d")

    df = pd.DataFrame({"date": dates})
    for param, values in props.items():
        series = [values.get(d, np.nan) for d in dates_str]
        # NASA uses -999 as fill value
        df[param.lower()] = [np.nan if v <= -990 else v for v in series]

    return df


def fetch_nasa_power(stations: pd.DataFrame) -> pd.DataFrame:
    """
    Fetches NASA POWER data for all 18 stations (one by one).
    Returns merged DataFrame with columns:
      station_id, date, rh2m (%), t2mdew (°C), ps (kPa), ws2m (m/s),
      allsky_sfc_sw_dwn (MJ/m²/day)
    """
    print(f"\n  [NASA POWER] Fetching for {len(stations)} stations (may take ~3 min)...")
    all_dfs = []

    for _, row in stations.iterrows():
        sid   = int(row["station_id"])
        name  = row["name"]
        lat   = float(row["latitude"])
        lon   = float(row["longitude"])
        print(f"    Station {sid:02d}/{len(stations)}: {name}...", end=" ", flush=True)

        df_s = fetch_nasa_power_station(lat, lon, name)
        if df_s.empty:
            print("SKIPPED (no data)")
            continue

        df_s["station_id"] = sid
        all_dfs.append(df_s)
        print(f"{len(df_s)} rows [OK]")

    if not all_dfs:
        print("  [NASA POWER] No data retrieved - skipping enrichment.")
        return pd.DataFrame()

    df_nasa = pd.concat(all_dfs, ignore_index=True)
    # Rename to descriptive columns
    rename_map = {
        "rh2m":              "humidity_pct",
        "t2mdew":            "dew_point_c",
        "ps":                "surface_pressure_kpa",
        "ws2m":              "wind_speed_2m_ms",
        "allsky_sfc_sw_dwn": "nasa_solar_mj",
    }
    df_nasa.rename(columns={k: v for k, v in rename_map.items() if k in df_nasa.columns}, inplace=True)
    print(f"  [NASA POWER] Fetched {len(df_nasa):,} total rows [OK]")
    return df_nasa


# ---------------------------------------------------------------------------
# UHI computation — physics-informed, consistent with original model
# ---------------------------------------------------------------------------
def compute_uhi(df: pd.DataFrame, stations: pd.DataFrame) -> pd.DataFrame:
    """
    Applies land-cover-based micro-climate offsets on top of the real API
    temperature data, then derives UHI intensity vs. the rural reference.

    This is the same physics fusion used by the synthetic generator but now
    applied on top of REAL weather data (not synthetic base temps).
    """
    # Only merge station land-cover columns if not already present
    # (avoids _x/_y duplicate column conflicts)
    needs_merge = "built_up_pct" not in df.columns
    if needs_merge:
        df = df.merge(
            stations[["station_id","ndvi","built_up_pct","water_proximity_km","elevation_m"]],
            on="station_id", how="left"
        )
    cols_to_drop_after = ["ndvi","built_up_pct","water_proximity_km","elevation_m"] if needs_merge else []

    month = df["date"].dt.month
    built_term = 4.5 * (df["built_up_pct"] / 100.0)
    veg_term   = -4.0 * df["ndvi"]
    water_term = -1.8 / (1.0 + df["water_proximity_km"])
    elev_term  = -0.003 * (df["elevation_m"] - 900.0)

    month_uhi_mult = month.map({
        1: 1.25, 2: 1.2,  3: 1.1,  4: 1.0,  5: 0.95, 6: 0.75,
        7: 0.7,  8: 0.7,  9: 0.8, 10: 0.9, 11: 1.05, 12: 1.2,
    })

    fusion = (built_term + veg_term + water_term + elev_term) * month_uhi_mult

    # Normalise so that the rural reference station gets offset = 0
    ref_mean = fusion[df["station_id"] == 1].mean()
    offset   = fusion - ref_mean

    df["temp_mean_c"] = (df["temp_mean_c"] + offset).round(2)
    df["temp_min_c"]  = (df["temp_min_c"]  + offset).round(2)
    df["temp_max_c"]  = (df["temp_max_c"]  + offset).round(2)

    # UHI = station temp minus reference station's temp on the same day
    ref = (df[df["station_id"] == 1][["date","temp_mean_c"]]
           .rename(columns={"temp_mean_c": "ref_temp_c"}))
    df  = df.merge(ref, on="date", how="left")
    df["uhi_intensity_c"] = (df["temp_mean_c"] - df["ref_temp_c"]).round(2)
    drop_cols = ["ref_temp_c"] + cols_to_drop_after
    df.drop(columns=drop_cols, inplace=True)
    return df


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------
def fetch_and_build() -> pd.DataFrame:
    stations = build_station_df()

    # ---- Step 1: Open-Meteo (primary weather backbone) --------------------
    print("\n[1/3] Fetching Open-Meteo archive data...")
    try:
        df_om = fetch_open_meteo(stations)
    except Exception as e:
        # Never silently replace a failed real-data fetch with synthetic data:
        # that would mislabel the committed dataset.
        raise RuntimeError(
            "Open-Meteo fetch failed. No real dataset was written.\n"
            f"Underlying error: {e}\n"
            "Check your network connection or try again later. "
            "For an offline demo, run `python generate_dataset.py` and use the "
            "synthetic fallback explicitly."
        ) from e

    # Merge static station attributes
    df_om = df_om.merge(
        stations[["station_id","name","category","latitude","longitude",
                  "ndvi","built_up_pct","water_proximity_km","elevation_m","pop_density_per_km2"]],
        on="station_id", how="left"
    )

    # Derive date parts
    df_om["year"]       = df_om["date"].dt.year
    df_om["month"]      = df_om["date"].dt.month
    df_om["day_of_year"]= df_om["date"].dt.dayofyear

    # Compute UHI
    df_om = compute_uhi(df_om, stations)

    # ---- Step 2: NASA POWER (humidity, dew point enrichment) --------------
    print("\n[2/3] Fetching NASA POWER supplementary data...")
    try:
        df_nasa = fetch_nasa_power(stations)
        if not df_nasa.empty:
            # Only merge columns that exist
            nasa_cols = ["station_id","date"] + [
                c for c in ["humidity_pct","dew_point_c","surface_pressure_kpa",
                             "wind_speed_2m_ms","nasa_solar_mj"]
                if c in df_nasa.columns
            ]
            df_nasa["date"] = pd.to_datetime(df_nasa["date"])
            df_om = df_om.merge(df_nasa[nasa_cols], on=["station_id","date"], how="left")
            print(f"  NASA POWER data merged: {df_nasa.columns.tolist()}")
        else:
            # Add placeholder columns so feature_engineering.py still works
            for col in ["humidity_pct","dew_point_c","surface_pressure_kpa"]:
                df_om[col] = np.nan
    except Exception as e:
        print(f"  NASA POWER enrichment skipped: {e}")
        for col in ["humidity_pct","dew_point_c","surface_pressure_kpa"]:
            df_om[col] = np.nan

    # ---- Step 3: Clean and finalize --------------------------------------
    print("\n[3/3] Cleaning and finalising dataset...")

    # Interpolate missing values per station
    df_om = df_om.sort_values(["station_id","date"])
    numeric_cols = df_om.select_dtypes(include=np.number).columns
    df_om[numeric_cols] = (
        df_om.groupby("station_id")[numeric_cols]
        .transform(lambda s: s.interpolate(method="linear", limit_direction="both"))
    )

    # Round numerical outputs
    for col in ["temp_mean_c","temp_min_c","temp_max_c","rainfall_mm",
                "wind_speed_kmh","solar_rad_wm2","et0_mm","uhi_intensity_c"]:
        if col in df_om.columns:
            df_om[col] = df_om[col].round(2)

    df_om.reset_index(drop=True, inplace=True)

    print(f"\n  Final dataset: {len(df_om):,} rows | "
          f"{df_om['station_id'].nunique()} stations | "
          f"{df_om['date'].min().date()} to {df_om['date'].max().date()}")
    print(f"  Columns: {list(df_om.columns)}")
    return df_om


def _availability(df: pd.DataFrame, col: str) -> float:
    if col not in df.columns:
        return 0.0
    return round(float(df[col].notna().mean()), 4)


def save_dataset(df: pd.DataFrame, out: Path = OUTPUT_CSV) -> Path:
    """Write the dataset and a provenance manifest (SHA-256, ranges, sources)."""
    out.parent.mkdir(exist_ok=True)
    df.to_csv(out, index=False)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()

    manifest = {
        "source": "real",
        "dataset_file": out.name,
        "providers": [
            "Open-Meteo Archive API (ERA5 reanalysis daily weather)",
            "NASA POWER API (relative humidity, dew point, pressure)",
        ],
        "endpoints": {
            "open_meteo": "https://archive-api.open-meteo.com/v1/archive",
            "nasa_power": "https://power.larc.nasa.gov/api/temporal/daily/point",
        },
        "date_range": [str(df["date"].min().date()), str(df["date"].max().date())],
        "rows": int(len(df)),
        "stations": int(df["station_id"].nunique()),
        "columns": list(df.columns),
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sha256": digest,
        "availability": {
            col: _availability(df, col)
            for col in [
                "temp_mean_c", "rainfall_mm", "wind_speed_kmh",
                "solar_rad_wm2", "et0_mm", "humidity_pct", "uhi_intensity_c",
            ]
        },
        "provenance_note": (
            "Daily weather comes from the Open-Meteo Archive API and NASA POWER. "
            "The 18 station-level UHI values are derived from a physics-informed "
            "land-cover offset model (built-up %, NDVI, water proximity, elevation) "
            "applied to the real temperature field; they are not direct measurements "
            "from 18 physical sensors. See docs.md section 4."
        ),
    }
    MANIFEST_JSON.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    print("=" * 65)
    print("  Bangalore Real Multi-Source Data Fetcher")
    print("=" * 65)
    try:
        df = fetch_and_build()
    except Exception as exc:
        print(f"\n[ERROR] {exc}")
        raise SystemExit(1) from exc
    out = save_dataset(df)
    print(f"\n[DONE] Saved {len(df):,} rows -> {out}")
    print(f"       Manifest -> {MANIFEST_JSON}")
    print("\nSample (first 5 rows):")
    show_cols = [c for c in ["date","station_id","name","temp_mean_c","rainfall_mm",
              "humidity_pct","uhi_intensity_c"] if c in df.columns]
    print(df[show_cols].head().to_string(index=False))
