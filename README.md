# Bengaluru Urban Heat Island — Microclimate ML

An end-to-end machine-learning project that quantifies, predicts, explains, and
simulates Urban Heat Island (UHI) intensity across 18 locations in Bengaluru,
India. It ships a trained model, a Flask + Chart.js dashboard, explainability
artifacts, and a documented real-data pipeline.

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

> **Important — what is “real” here.** The daily weather (temperature, rainfall,
> humidity, wind, solar radiation, ET0) comes from the **Open-Meteo Archive**
> (ERA5 reanalysis) and **NASA POWER** APIs. The 18 station-level UHI values are
> **derived** from a documented, physics-informed land-cover offset model applied
> to that real temperature field. They are *not* direct readings from 18 physical
> sensors. Full provenance, endpoints and checksums are in
> [`data/data_manifest.json`](data/data_manifest.json) and [`docs.md`](docs.md).

## Highlights

- **65,754 daily records** across **18 stations**, **2015-01-01 → 2024-12-31**.
- **26 engineered features** spanning land cover, seasonality, meteorology, lags,
  and physical interactions.
- Strict **temporal split** (train 2015–2021, validation 2022–2023, test 2024)
  to prevent leakage.
- Five candidate models compared: Dummy, Ridge, HistGradientBoosting, XGBoost,
  LightGBM (randomized hyper-parameter search).
- **SHAP** global/local explanations and **counterfactual** greening/densification
  scenarios.
- Interactive dashboard: map, time series, model comparison, explainability,
  live simulator, forecasts, and EDA gallery.

## Dataset

| Property | Value |
|---|---|
| File | [`data/bangalore_real_daily.csv`](data/bangalore_real_daily.csv) |
| Rows | 65,754 |
| Stations | 18 |
| Period | 2015-01-01 to 2024-12-31 |
| Columns | 27 |
| Missing values | 0 (per-station linear interpolation) |
| Weather sources | Open-Meteo Archive (ERA5), NASA POWER |
| UHI target | Derived land-cover offset model (see `docs.md` §4) |

A research-calibrated **synthetic fallback** (`data/bangalore_microclimate_daily.csv`)
is included for fully offline runs. It is clearly named and never silently
substituted for the real dataset.

### Key variables

`temp_mean_c`, `temp_min_c`, `temp_max_c`, `rainfall_mm`, `humidity_pct`,
`wind_speed_kmh`, `solar_rad_wm2`, `et0_mm`, plus static station attributes
(`ndvi`, `built_up_pct`, `water_proximity_km`, `elevation_m`,
`pop_density_per_km2`) and the target `uhi_intensity_c`.

## Model performance

Metrics on the held-out **2024** test set:

| Model | Test MAE (°C) | Test RMSE (°C) | Test R² |
|---|---|---|---|
| **XGBoost** ★ | **0.1271** | **0.1729** | **0.9906** |
| HistGradientBoosting | 0.1287 | 0.1756 | 0.9903 |
| LightGBM | 0.1319 | 0.1844 | 0.9893 |
| Ridge | 0.1365 | 0.1890 | 0.9888 |
| Dummy (mean) | 1.4180 | 1.7830 | −0.0005 |

The full comparison (train/validation/test) is written to
[`models/model_results.csv`](models/model_results.csv); exact training metadata
lives in [`models/metadata.json`](models/metadata.json).

> **Why is R² so high?** The target is *derived*: because the same ERA5 base
> temperature is used for every station, UHI reduces to the station land-cover
> offset (a smooth function of NDVI, built-up %, month) plus rounding. The
> `uhi_lag1` persistence feature then explains most of the remaining variance.
> The ~0.99 R² therefore reflects the deterministic structure of the derived
> target, not the predictability of a real 18-sensor UHI network. This is
> discussed in `docs.md` §6.6 and §13.

### Scenario takeaways

Averaged across all 18 stations, a **+0.10 NDVI greening** step changes predicted
UHI by **−0.148 °C** and a **+10% built-up densification** step changes it by
**+0.050 °C**. At the hottest station (MG Road CBD) the corresponding changes are
**−0.226 °C** (greening) and **0.000 °C** (densification — it is already 92%
built-up) from a baseline of **5.81 °C**. Devanahalli Periurban shows the largest
greening benefit (−0.76 °C). Station-level results are in
[`models/scenario_analysis.csv`](models/scenario_analysis.csv).

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train on the committed real dataset (no network needed)
python train_model.py

# 3. Launch the dashboard
python app.py
# open http://localhost:5000
```

On Windows you can run `run.bat`, which installs, trains, and serves in one step.

To refresh the dataset from the live APIs before training:

```bash
python train_model.py --fetch-real
```

To regenerate only the dataset:

```bash
python fetch_real_data.py
```

Run the smoke tests:

```bash
python -m unittest discover -s tests -v
```

## Dashboard

The single-page app (`templates/index.html`) has eight sections:

1. **Overview** — headline statistics, yearly UHI/temperature trends, category
   and seasonal charts, station directory.
2. **Map** — Leaflet map with UHI-coloured station markers, month/year filters,
   and an animated timeline.
3. **Time Series** — multi-station trends for UHI, temperature, and rainfall.
4. **Models** — comparison table and RMSE chart.
5. **Explainability** — SHAP importance bars, beeswarm, and dynamic dependence
   plots for the top drivers.
6. **Simulator** — live UHI prediction from sliders, model-derived intervention
   summary, and station sensitivity.
7. **Forecast** — illustrative 2025–2035 BAU / Green / Dense trajectories.
8. **EDA** — static analysis plots generated during training.

API endpoints include `/api/status`, `/api/health`, `/api/overview`,
`/api/heatmap`, `/api/timeseries/<id>`, `/api/yearly_station`, `/api/models`,
`/api/shap`, `/api/scenarios`, `/api/predictions`, `/api/predict` (POST),
`/api/correlation`, `/api/eda_images`, and `/api/future_projection`.

## Project structure

```
.
├── app.py                     # Flask server + REST API
├── train_model.py             # training, SHAP, scenarios, EDA, metadata
├── feature_engineering.py     # 26 feature definitions and transforms
├── fetch_real_data.py         # Open-Meteo + NASA POWER fetcher + manifest
├── generate_dataset.py        # explicit synthetic fallback generator
├── requirements.txt
├── run.bat                    # install → train → serve (Windows)
├── README.md
├── docs.md                    # full technical documentation
├── LICENSE                    # Apache-2.0
├── NOTICE                     # data-source attribution
├── .gitignore
├── data/
│   ├── bangalore_real_daily.csv        # primary real dataset
│   ├── bangalore_microclimate_daily.csv# synthetic offline fallback
│   └── data_manifest.json              # provenance + SHA-256
├── models/                    # trained model + metrics + SHAP + EDA artifacts
├── tests/
│   └── test_smoke.py
└── templates/
    └── index.html             # dashboard SPA
```

## Reproducibility

- Training is deterministic where possible (`random_state=42`); randomized
  searches and parallel fits can produce small run-to-run differences.
- The dataset SHA-256 is recorded in `data/data_manifest.json`.
- `models/metadata.json` records the feature list, split rows, metrics, and
  timestamp of the training run.

## Limitations

- UHI is a **derived** target, not a direct multi-sensor measurement.
- Land-cover attributes (NDVI, built-up %, population density) are static; they
  do not vary year to year.
- ERA5 provides ~25 km gridded weather, so intra-city variation comes from the
  offset model.
- Forecast trajectories are **illustrative** and not fitted to future land-use
  data.

See [`docs.md`](docs.md) §13 for a fuller discussion.

## License and attribution

Source code and original analysis are licensed under the **Apache License 2.0**
(see [`LICENSE`](LICENSE)). Third-party data remains subject to its own terms:

- **Open-Meteo** — CC BY 4.0.
- **NASA POWER** — free to use with acknowledgement.

See [`NOTICE`](NOTICE) for details.
