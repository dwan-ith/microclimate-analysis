# Comprehensive Technical Documentation: Bengaluru Urban Heat Island Microclimate Analysis Using Ensemble Machine Learning

---

## Abstract

This project presents an end-to-end machine learning pipeline for quantifying, predicting, and explaining Urban Heat Island (UHI) intensity across 18 spatially distributed monitoring stations in Bengaluru (Bangalore), India. Leveraging 10 years of real meteorological data (2015–2024) sourced from the Open-Meteo Archive API and NASA POWER API, the system fuses remote-sensing proxies, topographical parameters, and physics-informed land-cover offsets into a rich feature matrix. Five regression models—including a mean baseline, Ridge regression, HistGradientBoosting, XGBoost, and LightGBM—are trained under a strict temporal split to prevent data leakage. The best-performing model (XGBoost) achieves a test MAE of 0.127 °C and R² of 0.991 on the held-out 2024 test set; this high R² reflects the deterministic structure of the derived UHI target and strong day-to-day persistence, not the predictability of a physical sensor network. SHAP analysis reveals that previous-day UHI, vegetation coverage (NDVI), and the temperature–humidity heat index are the dominant drivers of UHI variation. Counterfactual scenario analysis quantifies the expected UHI reduction from urban greening (+0.10 NDVI) versus the UHI increase from densification (+10% built-up area) across all 18 stations. The pipeline is served through an interactive Flask-based web dashboard with geospatial mapping, time-series exploration, model comparison, SHAP explainability, a live prediction simulator, and future projection capabilities.

---

## Table of Contents

1. [Introduction and Motivation](#1-introduction-and-motivation)
2. [Study Area and Station Network](#2-study-area-and-station-network)
3. [Data Acquisition Pipeline](#3-data-acquisition-pipeline)
4. [UHI Intensity Computation — Physics-Informed Model](#4-uhi-intensity-computation--physics-informed-model)
5. [Feature Engineering](#5-feature-engineering)
6. [Machine Learning Pipeline](#6-machine-learning-pipeline)
7. [Model Explainability — SHAP Analysis](#7-model-explainability--shap-analysis)
8. [Counterfactual Scenario Analysis](#8-counterfactual-scenario-analysis)
9. [Exploratory Data Analysis (EDA)](#9-exploratory-data-analysis-eda)
10. [Web Application Architecture](#10-web-application-architecture)
11. [Results and Discussion](#11-results-and-discussion)
12. [Reproducibility and File Inventory](#12-reproducibility-and-file-inventory)
13. [Limitations and Future Work](#13-limitations-and-future-work)
14. [References and Data Sources](#14-references-and-data-sources)

---

## 1. Introduction and Motivation

### 1.1 The Urban Heat Island Problem

The Urban Heat Island (UHI) effect refers to the phenomenon whereby urban areas experience significantly higher temperatures than their surrounding rural environments. This temperature differential arises from the replacement of natural land cover (vegetation, water bodies, soil) with impervious surfaces (concrete, asphalt, steel), changes in surface albedo, anthropogenic heat generation, and reduced evapotranspiration. In rapidly urbanizing tropical megacities like Bengaluru, UHI effects exacerbate heat stress, increase energy demand for cooling, degrade air quality, and contribute to adverse public health outcomes.

### 1.2 Why Bengaluru?

Bengaluru (12.97°N, 77.59°E), historically known as the "Garden City" of India, has undergone radical land-use transformation over the past two decades. The city's population has grown from approximately 5.7 million (2001) to over 12 million (2024), accompanied by massive conversion of green spaces and water bodies to built-up areas. The IT corridor expansion (Whitefield, Electronic City, Sarjapur Road) has created new urban heat zones. Bengaluru's topography—a plateau at ~900 m elevation with a network of lakes and parks—makes it a rich case study for microclimate variation within a single metropolitan area.

### 1.3 Project Objectives

1. **Quantify** UHI intensity at high spatial (18 stations) and temporal (daily) resolution using real data.
2. **Predict** UHI intensity using ensemble ML models with engineered spatial, temporal, and interaction features.
3. **Explain** predictions using SHAP to identify key urban and environmental drivers.
4. **Simulate** counterfactual scenarios (greening, densification) to inform urban planning policy.
5. **Visualize** results through an interactive geospatial dashboard.

---

## 2. Study Area and Station Network

### 2.1 Station Selection Rationale

18 stations were selected to represent the full spectrum of Bengaluru's urban morphology, from dense commercial cores to peri-urban corridors and forested rural references. Each station is characterized by five static land-cover and geographical attributes assigned from published land-cover studies and census statistics.

### 2.2 Complete Station Registry

| ID | Station Name | Category | Lat (°N) | Lon (°E) | NDVI | Built-up (%) | Water Prox. (km) | Elevation (m) | Pop. Density (/km²) | Mean UHI (°C) | Mean Temp (°C) |
|----|-------------|----------|-----------|----------|------|-------------|-----------------|--------------|-------------------|--------------|---------------|
| 1 | Bannerghatta Forest Edge | Rural Reference | 12.7990 | 77.5773 | 0.65 | 8 | 3.5 | 890 | 400 | 0.000 | 23.344 |
| 2 | Lalbagh Botanical Garden | Urban Green | 12.9507 | 77.5848 | 0.55 | 15 | 0.3 | 920 | 8,000 | −0.376 | 22.968 |
| 3 | Cubbon Park | Urban Green | 12.9763 | 77.5929 | 0.50 | 20 | 1.0 | 910 | 9,000 | 0.507 | 23.851 |
| 4 | MG Road CBD | Urban Core | 12.9758 | 77.6045 | 0.08 | 92 | 4.0 | 900 | 22,000 | 5.814 | 29.158 |
| 5 | Malleshwaram | Mature Residential | 13.0035 | 77.5709 | 0.30 | 65 | 2.5 | 920 | 18,000 | 3.584 | 26.927 |
| 6 | Jayanagar | Mature Residential | 12.9250 | 77.5938 | 0.28 | 68 | 1.8 | 870 | 17,000 | 3.804 | 27.148 |
| 7 | Indiranagar | Dense Residential-Commercial | 12.9719 | 77.6412 | 0.18 | 78 | 3.0 | 900 | 19,000 | 4.699 | 28.042 |
| 8 | Koramangala | Dense Commercial | 12.9352 | 77.6245 | 0.15 | 82 | 1.2 | 880 | 20,000 | 4.698 | 28.041 |
| 9 | Whitefield | IT Corridor | 12.9698 | 77.7500 | 0.20 | 75 | 2.0 | 900 | 12,000 | 4.525 | 27.869 |
| 10 | Electronic City | IT Corridor | 12.8452 | 77.6602 | 0.22 | 72 | 5.0 | 870 | 10,000 | 4.415 | 27.759 |
| 11 | Sarjapur Road | IT Corridor Rapid Growth | 12.9010 | 77.6874 | 0.18 | 70 | 1.5 | 890 | 11,000 | 4.119 | 27.462 |
| 12 | Bellandur | Lake-Adjacent Urban | 12.9304 | 77.6784 | 0.20 | 68 | 0.4 | 880 | 14,000 | 3.456 | 26.799 |
| 13 | Hebbal | Lake-Adjacent Urban | 13.0358 | 77.5970 | 0.32 | 58 | 0.5 | 920 | 13,000 | 2.506 | 25.849 |
| 14 | Yelahanka | Suburban Airport Vicinity | 13.1005 | 77.5963 | 0.35 | 50 | 2.2 | 920 | 9,000 | 2.729 | 26.072 |
| 15 | Banashankari | Residential | 12.9250 | 77.5468 | 0.32 | 60 | 2.0 | 850 | 15,000 | 3.464 | 26.807 |
| 16 | RR Nagar | Developing Suburban | 12.9230 | 77.5230 | 0.30 | 55 | 3.0 | 860 | 12,000 | 3.830 | 27.174 |
| 17 | JP Nagar | Residential | 12.9077 | 77.5906 | 0.30 | 62 | 1.5 | 860 | 16,000 | 3.443 | 26.786 |
| 18 | Devanahalli Periurban | Peri-Urban Growth Corridor | 13.2475 | 77.6826 | 0.45 | 30 | 4.0 | 900 | 2,000 | 1.695 | 25.038 |

### 2.3 Station Attribute Definitions

- **NDVI (Normalized Difference Vegetation Index)**: Derived from satellite multispectral imagery (Landsat/Sentinel-2). Values range from 0 (bare soil/concrete) to 1 (dense vegetation). Indicates the fraction of photosynthetically active biomass.
- **Built-up Percentage**: The fraction of impervious surfaces (roads, buildings, parking lots) within a ~500 m radius of the station, derived from land-use/land-cover (LULC) classification.
- **Water Proximity (km)**: Euclidean distance to the nearest significant water body (lake, reservoir, river). Water bodies provide evaporative cooling.
- **Elevation (m)**: Height above mean sea level, from SRTM digital elevation model. Influences lapse-rate temperature adjustments.
- **Population Density (per km²)**: Census-derived population density for the ward/zone. Serves as a proxy for anthropogenic heat output and urbanization pressure.

### 2.4 Urban Typology Categories

The 18 stations span 10 distinct urban categories:
- **Rural Reference** (1 station): Baseline for UHI computation — forested area at city periphery.
- **Urban Green** (2 stations): Large parks and botanical gardens within the urban matrix.
- **Urban Core** (1 station): Central Business District with maximum impervious surface.
- **Mature Residential** (2 stations): Older, established residential neighborhoods with moderate tree cover.
- **Dense Residential-Commercial** (1 station): Mixed-use areas with high building density.
- **Dense Commercial** (1 station): Concentrated commercial activity and high built-up fraction.
- **IT Corridor** (2 stations): Technology parks and new commercial developments.
- **IT Corridor Rapid Growth** (1 station): Rapidly developing corridor with ongoing construction.
- **Lake-Adjacent Urban** (2 stations): Areas near major lakes experiencing urbanization pressure.
- **Suburban / Peri-Urban** (5 stations): Areas at varying stages of suburban development.

---

## 3. Data Acquisition Pipeline

### 3.1 Multi-Source Data Fusion Architecture

The data pipeline (`fetch_real_data.py`) implements a two-stage fetch strategy with graceful degradation:

```
Stage 1: Open-Meteo Archive API (Primary Weather Backbone)
   └─→ temperature_2m_mean, temperature_2m_min, temperature_2m_max
   └─→ precipitation_sum
   └─→ wind_speed_10m_max
   └─→ shortwave_radiation_sum
   └─→ et0_fao_evapotranspiration

Stage 2: NASA POWER API (Supplementary Enrichment)
   └─→ RH2M (Relative Humidity at 2m)
   └─→ T2MDEW (Dew Point Temperature at 2m)
   └─→ PS (Surface Pressure)
   └─→ WS2M (Wind Speed at 2m)
   └─→ ALLSKY_SFC_SW_DWN (All-Sky Surface Shortwave Downward Irradiance)
```

### 3.2 Open-Meteo Archive API

- **Endpoint**: `https://archive-api.open-meteo.com/v1/archive`
- **Method**: Single batch GET request with comma-separated latitude/longitude arrays for all 18 stations.
- **Date Range**: 2015-01-01 to 2024-12-31.
- **Variables Retrieved**:
  - `temperature_2m_mean` (°C): ERA5 reanalysis-derived daily mean temperature at 2 m height.
  - `temperature_2m_min` (°C): Daily minimum temperature.
  - `temperature_2m_max` (°C): Daily maximum temperature.
  - `precipitation_sum` (mm): Total daily precipitation accumulation.
  - `wind_speed_10m_max` (km/h): Maximum wind speed at 10 m height.
  - `shortwave_radiation_sum` (Wh/m²): Total daily shortwave radiation.
  - `et0_fao_evapotranspiration` (mm): FAO-56 Penman-Monteith reference evapotranspiration.
- **Retry Logic**: 4 attempts with exponential backoff (2s, 5s, 8s, 11s initial delays), with special handling for HTTP 429 (rate-limited) responses that wait 30–120 seconds.
- **Timezone**: Asia/Kolkata (UTC+5:30).

### 3.3 NASA POWER API

- **Endpoint**: `https://power.larc.nasa.gov/api/temporal/daily/point`
- **Method**: Per-station sequential requests (18 requests total). The NASA POWER API does not support batch multi-coordinate queries.
- **Parameters**: `RH2M, T2MDEW, PS, WS2M, ALLSKY_SFC_SW_DWN`
- **Community**: `RE` (Renewable Energy), which provides the widest variable set.
- **Fill Value Handling**: NASA POWER encodes missing data as -999; these are converted to `NaN`.
- **Column Mapping After Retrieval**:
  - `RH2M` → `humidity_pct` (%)
  - `T2MDEW` → `dew_point_c` (°C)
  - `PS` → `surface_pressure_kpa` (kPa)
  - `WS2M` → `wind_speed_2m_ms` (m/s), later converted to km/h via `× 3.6`
  - `ALLSKY_SFC_SW_DWN` → `nasa_solar_mj` (MJ/m²/day)

### 3.4 Data Merging and Cleaning

After both sources are retrieved:
1. **Station attribute merge**: Static land-cover features (NDVI, built-up %, etc.) are joined on `station_id`.
2. **Date feature extraction**: `year`, `month`, `day_of_year` are derived from the `date` column.
3. **NASA enrichment merge**: Left-join on `(station_id, date)` to add humidity, dew point, and supplementary wind/solar data.
4. **Interpolation**: Missing values are interpolated per-station using linear interpolation in both directions (`limit_direction='both'`).
5. **Rounding**: All meteorological columns are rounded to 2 decimal places.

### 3.5 Fallback Strategy

`fetch_real_data.py` never silently replaces a failed live fetch with synthetic data — if the Open-Meteo request fails it raises an error so the committed dataset cannot be mislabelled. For fully offline use, a research-calibrated synthetic fallback (`data/bangalore_microclimate_daily.csv`, produced by `generate_dataset.py`) is committed and clearly named. `train_model.py` prefers the real dataset and only uses the synthetic file if the real one is absent.

### 3.6 Final Dataset Summary

| Property | Value |
|----------|-------|
| Total rows | 65,754 |
| Number of stations | 18 |
| Date range | 2015-01-01 to 2024-12-31 |
| Columns | 27 |
| Missing values | 0 (after per-station interpolation) |
| File size | ~10.5 MB |
| Mean temperature (citywide) | 26.51 °C |
| Temperature range | 16.66 °C – 37.31 °C |
| Mean UHI intensity | 3.16 °C |
| UHI range | −1.35 °C to +7.99 °C |
| Mean daily rainfall | 2.84 mm |
| Mean relative humidity | 68.37% |

---

## 4. UHI Intensity Computation — Physics-Informed Model

### 4.1 Conceptual Approach

Since the Open-Meteo ERA5 reanalysis provides gridded data at ~0.25° resolution (~25 km), all 18 stations within Bengaluru would receive nearly identical temperatures from the raw API. To resolve intra-urban temperature variability, the pipeline applies a physics-informed land-cover offset model that adjusts the API temperature based on each station's microclimate characteristics.

### 4.2 UHI Offset Function

The offset function models four physical contributions to local temperature anomaly:

```
Δ_offset = Δ_built + Δ_veg + Δ_water + Δ_elev
```

Where:

**1. Built-up surface warming (Δ_built)**:
```
Δ_built = 4.5 × (built_up_pct / 100)
```
Range: 0 to +4.14 °C. Represents thermal mass and reduced albedo of impervious surfaces. The coefficient 4.5 is calibrated to published UHI studies for South Asian cities (Ramachandra & Kumar, 2010; Nithya & Voogt, 2020).

**2. Vegetation cooling (Δ_veg)**:
```
Δ_veg = −4.0 × NDVI
```
Range: −2.60 to −0.32 °C. Represents evapotranspiration-driven cooling. Negative sign indicates a cooling effect.

**3. Water body proximity cooling (Δ_water)**:
```
Δ_water = −1.8 / (1.0 + water_proximity_km)
```
This is a hyperbolic decay function: locations immediately adjacent to a water body (0 km) receive the full −0.90 °C cooling benefit, while those 5 km away receive only −0.30 °C. The non-linear form reflects the rapid attenuation of lake/river breezes.

**4. Elevation lapse rate (Δ_elev)**:
```
Δ_elev = −0.003 × (elevation_m − 900)
```
Implements a simplified environmental lapse rate of −3.0 °C per 1000 m relative to the reference elevation of 900 m. Given the study area's elevation range (850–920 m), this term contributes at most ±0.21 °C.

### 4.3 Seasonal Modulation

The offset is further multiplied by a month-dependent seasonal factor that accounts for monsoon suppression of UHI:

| Month | Jan | Feb | Mar | Apr | May | Jun | Jul | Aug | Sep | Oct | Nov | Dec |
|-------|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| Multiplier | 1.25 | 1.20 | 1.10 | 1.00 | 0.95 | 0.75 | 0.70 | 0.70 | 0.80 | 0.90 | 1.05 | 1.20 |

During the Southwest Monsoon (Jun–Sep), cloud cover, reduced solar insolation, and rainfall diminish the UHI effect (multiplier 0.70–0.80). In the dry winter months (Dec–Feb), clear skies amplify radiative heating differentials (multiplier 1.20–1.25).

### 4.4 Normalization Against Rural Reference

The raw offset is normalized so that Station 1 (Bannerghatta Forest Edge, the rural reference) receives zero offset on average:

```
offset_normalized(station, day) = Δ_fusion(station, day) − mean(Δ_fusion(station_1, all_days))
```

### 4.5 Final UHI Intensity Calculation

The adjusted temperatures are applied to each station, and UHI intensity is computed as:

```
UHI(station, day) = T_adjusted(station, day) − T_adjusted(rural_reference, day)
```

This ensures UHI is always measured relative to the forested rural baseline on the same calendar day, capturing day-to-day weather-driven fluctuations.

---

## 5. Feature Engineering

The feature engineering module (`feature_engineering.py`) transforms the raw 27-column daily table into a 26-feature ML-ready matrix (plus identifiers and the target). Features are organized into five groups.

### 5.1 Static Spatial Features (5 features)

These are constant per station across all dates:

| Feature | Description | Range |
|---------|-------------|-------|
| `ndvi` | Normalized Difference Vegetation Index | 0.08 – 0.65 |
| `built_up_pct` | Percentage of impervious surface | 8 – 92 |
| `water_proximity_km` | Distance to nearest water body | 0.3 – 5.0 km |
| `elevation_m` | Elevation above sea level | 850 – 920 m |
| `pop_density_per_km2` | Population density | 400 – 22,000 |

### 5.2 Temporal Features (5 features)

Capture seasonality and long-term trends:

| Feature | Formula / Description |
|---------|----------------------|
| `doy_sin` | sin(2π × day_of_year / 365.25) — cyclical encoding of annual position |
| `doy_cos` | cos(2π × day_of_year / 365.25) — cyclical encoding of annual position |
| `is_monsoon` | Binary flag: 1 if month ∈ {6, 7, 8, 9}, else 0 |
| `years_since_2015` | year − 2015 — linear trend feature for secular warming |
| `month` | Integer month (1–12) |

**Why cyclical encoding?** Day-of-year is inherently periodic: day 365 is adjacent to day 1, but a linear encoding would place them far apart. The (sin, cos) pair maps each day to a unique point on the unit circle, preserving this cyclical adjacency. Formally, for any two days d₁ and d₂, the Euclidean distance between their (sin, cos) encodings is proportional to the angular separation on the annual cycle.

### 5.3 Meteorological Features (4 features)

Sourced from NASA POWER API enrichment:

| Feature | Description | Source |
|---------|-------------|--------|
| `humidity_pct` | Relative humidity at 2 m (%) | NASA POWER (RH2M) |
| `wind_speed_kmh` | Wind speed at 10 m (km/h) | Open-Meteo, or NASA ws2m × 3.6 |
| `solar_rad_wm2` | Shortwave radiation (Wh/m²/day) | Open-Meteo |
| `et0_mm` | FAO-56 reference evapotranspiration (mm) | Open-Meteo |

**Note**: All four meteorological variables were fully populated in the committed real dataset (Open-Meteo supplied wind, solar and ET0; NASA POWER supplied humidity). Their availability was verified at fetch time — the manifest records 100% coverage for each. All 26 features are therefore retained by the training pipeline.

### 5.4 Lag and Momentum Features (7 features)

Time-series features computed per-station with appropriate shift to avoid leakage:

| Feature | Formula | Description |
|---------|---------|-------------|
| `temp_lag1` | T(t−1) | Previous day's mean temperature |
| `temp_roll3` | mean(T(t−1), T(t−2), T(t−3)) | 3-day rolling average temperature |
| `temp_roll7` | mean(T(t−1), ..., T(t−7)) | 7-day rolling average temperature |
| `rain_roll7` | Σ rain(t−1, ..., t−7) | 7-day cumulative rainfall |
| `uhi_lag1` | UHI(t−1) | Previous day's UHI intensity |
| `humidity_roll3` | mean(H(t−1), H(t−2), H(t−3)) | 3-day rolling humidity |
| `wind_roll3` | mean(W(t−1), W(t−2), W(t−3)) | 3-day rolling wind speed |

**Leakage Prevention**: All lag and rolling features use `.shift(1)` before computing the rolling window, ensuring that the prediction for day t uses only information available up to day t−1.

### 5.5 Interaction Features (5 features)

Engineered to capture non-linear physical interactions:

**1. Concrete Jungle Index (`built_x_low_ndvi`)**:
```
built_x_low_ndvi = built_up_pct × (1 − NDVI)
```
Captures the synergistic effect of high built-up fraction combined with low vegetation. A station with 92% built-up and 0.08 NDVI scores 84.64; a station with 15% built-up and 0.55 NDVI scores 6.75.

**2. Green-Water Cooling Index (`green_water_index`)**:
```
green_water_index = NDVI − water_proximity_km / 10.0
```
Combines the two primary cooling mechanisms (vegetation and water bodies) into a single scalar. Higher values indicate greater natural cooling potential. Range: approximately −0.15 to +0.62.

**3. Urbanization Pressure Index (`urbanization_pressure`)**:
```
urbanization_pressure = 0.5 × (built_up_pct / 100) + 0.3 × clip(pop_density / 22,000, 0, 1) + 0.2 × (1 − NDVI)
```
A weighted composite that integrates three dimensions of urbanization. Weights (0.5, 0.3, 0.2) reflect the relative importance of impervious cover, population density, and vegetation loss.

**4. Heat Index (`heat_index`)** — Simplified Steadman Approximation:
```
HI = T + 0.33 × (RH/100 × 6.105 × exp(17.27T / (237.7 + T))) − 4.0
```
Where T is `temp_mean_c` and RH is `humidity_pct` (defaulting to 60% when humidity data is missing). This approximates the actual vapor pressure using the Magnus-Tetens formula and combines it with temperature to estimate apparent heat.

**5. Solar-Urban Heat Amplifier (`solar_urban_heat`)**:
```
solar_urban_heat = clip(solar_rad / 8,000, 0, 1) × (built_up_pct / 100)
```
Captures the interaction between incoming solar radiation and urban surface properties. More impervious surfaces absorb and re-emit more solar energy.

### 5.6 Feature Selection in Production

All meteorological variables are available, so the missing-rate filter retains every engineered feature. The final model uses all **26 features**:

```
ndvi, built_up_pct, water_proximity_km, elevation_m, pop_density_per_km2,
doy_sin, doy_cos, is_monsoon, years_since_2015, month,
humidity_pct, wind_speed_kmh, solar_rad_wm2, et0_mm,
temp_lag1, temp_roll3, temp_roll7, rain_roll7, uhi_lag1,
humidity_roll3, wind_roll3,
built_x_low_ndvi, green_water_index, urbanization_pressure,
heat_index, solar_urban_heat
```

### 5.7 Missing Value Handling

The feature engineering pipeline drops rows where `temp_lag1` is NaN (the first observation per station, where no previous day exists). In the ML pipeline, remaining missing values are handled by `SimpleImputer(strategy="median")` inserted as the first step in every model pipeline.

---

## 6. Machine Learning Pipeline

### 6.1 Problem Formulation

This is a supervised regression task:

- **Input**: X ∈ ℝ^(n×26), where n is the number of daily station-level observations.
- **Output**: y ∈ ℝ, the UHI intensity in °C.
- **Objective**: Minimize prediction error (RMSE, MAE) on future (2024) data.

### 6.2 Temporal Train-Validation-Test Split

A strict temporal split is used to simulate a realistic forecasting scenario and prevent data leakage:

| Split | Years | Rows | Purpose |
|-------|-------|------|---------|
| Train | 2015 – 2021 | 46,008 | Model fitting and hyperparameter search CV |
| Validation | 2022 – 2023 | 13,140 | Hyperparameter tuning evaluation |
| Test (Held-out) | 2024 | 6,588 | Final unbiased performance evaluation |

**Rationale**: Temporal splitting ensures that the model is evaluated on genuinely future data that it has never seen during training or hyperparameter selection. This is critical for time-series data where temporal autocorrelation can inflate metrics under random splitting.

### 6.3 Model Descriptions

#### 6.3.1 Dummy Mean Baseline (`DummyRegressor`)

**Purpose**: Establishes a lower bound on performance.

**Method**: Predicts the mean of the training set's target for every observation.

```
ŷ = mean(y_train) = constant
```

**Expected Performance**: R² = 0.000 by definition on the training set.

---

#### 6.3.2 Ridge Regression

**Pipeline**: `SimpleImputer(median)` → `StandardScaler` → `Ridge(α=10.0)`

**Mathematical Formulation**:
Ridge regression minimizes the L2-regularized least-squares objective:

```
min_β  ||y − Xβ||² + α||β||²
```

Where:
- β ∈ ℝ^p is the coefficient vector.
- α = 10.0 is the regularization strength, penalizing large coefficients to prevent overfitting.
- StandardScaler ensures all features are on the same scale (zero mean, unit variance) before regularization, so the penalty is applied equitably across features.

**Interpretability**: Ridge coefficients directly indicate the direction and magnitude of each feature's linear contribution to UHI, making this model highly interpretable.

---

#### 6.3.3 HistGradientBoostingRegressor (Scikit-Learn)

**Pipeline**: `SimpleImputer(median)` → `HistGradientBoostingRegressor`

**Algorithm**: Histogram-based gradient boosting. The feature space is discretized into 256 bins, enabling O(n) splits instead of O(n log n). This makes it efficient on large datasets.

**Key Mathematical Details**:
Gradient boosting iteratively fits regression trees to the negative gradient (pseudo-residuals) of the loss function:

```
F₀(x) = argmin_c Σ L(yᵢ, c)           (initial prediction = mean)
Fₘ(x) = Fₘ₋₁(x) + η × hₘ(x)          (additive update)
```

Where:
- L is the squared error loss: L(y, ŷ) = ½(y − ŷ)²
- η is the learning rate (shrinkage)
- hₘ(x) is a regression tree fit to the residuals rᵢₘ = −∂L/∂F(xᵢ) = yᵢ − Fₘ₋₁(xᵢ)
- Early stopping monitors validation loss and halts after 15 rounds of no improvement.

**Hyperparameter Search Space** (RandomizedSearchCV, n_iter=20, 3-fold CV):

| Parameter | Search Space |
|-----------|-------------|
| `learning_rate` | {0.01, 0.03, 0.05, 0.1} |
| `max_depth` | {4, 6, 8, None} |
| `min_samples_leaf` | {10, 20, 40} |
| `l2_regularization` | {0.0, 0.1, 1.0, 5.0} |
| `max_leaf_nodes` | {31, 63, 127} |

**Best Parameters Found**: learning_rate=0.1, max_depth=4, min_samples_leaf=20, max_leaf_nodes=63, l2_regularization=1.0

---

#### 6.3.4 XGBoost (Extreme Gradient Boosting) ★ Best Model

**Pipeline**: `SimpleImputer(median)` → `XGBRegressor`

**Algorithm**: XGBoost extends gradient boosting with:
- **Regularized objective**: Includes both L1 (α) and L2 (λ) penalties on leaf weights.
- **Second-order Taylor expansion**: Uses both gradient and Hessian for optimal leaf weight computation.
- **Weighted quantile sketch**: Approximate tree learning for distributed settings.

**Objective**:
```
Obj = Σᵢ L(yᵢ, ŷᵢ) + Σₖ Ω(fₖ)
Ω(f) = γT + ½λ||w||² + α||w||₁
```

Where T is the number of leaves, w is the leaf weight vector, and γ, λ, α are regularization parameters.

**Hyperparameter Search Space** (RandomizedSearchCV, n_iter=25, 3-fold CV):

| Parameter | Search Space |
|-----------|-------------|
| `n_estimators` | {200, 400, 600} |
| `learning_rate` | {0.01, 0.05, 0.1, 0.15} |
| `max_depth` | {4, 6, 8} |
| `subsample` | {0.7, 0.8, 1.0} |
| `colsample_bytree` | {0.7, 0.8, 1.0} |
| `reg_alpha` (L1) | {0, 0.1, 1.0} |
| `reg_lambda` (L2) | {1.0, 5.0, 10.0} |
| `min_child_weight` | {5, 10, 20} |

**Best Parameters Found**: n_estimators=600, learning_rate=0.05, max_depth=8, subsample=0.8, colsample_bytree=1.0, reg_alpha=0, reg_lambda=10.0, min_child_weight=20

**Note on Generalization**: XGBoost achieved the best test performance (RMSE=0.173, R²=0.991). The train-to-test R² gap (0.998 → 0.991) is small, and the strong L2 regularization (`reg_lambda=10`) plus `min_child_weight=20` kept the trees from memorizing noise. Because the target is derived and highly persistent, all tree models converge to similar accuracy; XGBoost's edge is marginal.

---

#### 6.3.5 LightGBM (Light Gradient Boosting Machine)

**Pipeline**: `SimpleImputer(median)` → `LGBMRegressor`

**Algorithm**: LightGBM uses two key innovations:
- **Gradient-based One-Side Sampling (GOSS)**: Retains all instances with large gradients and randomly samples from small-gradient instances, reducing computation while maintaining accuracy.
- **Exclusive Feature Bundling (EFB)**: Bundles mutually exclusive sparse features into single features to reduce dimensionality.
- **Leaf-wise tree growth**: Unlike level-wise growth in XGBoost, LightGBM grows the leaf with the maximum delta loss, producing deeper, more accurate trees with fewer nodes.

**Hyperparameter Search Space** (RandomizedSearchCV, n_iter=25, 3-fold CV):

| Parameter | Search Space |
|-----------|-------------|
| `n_estimators` | {200, 400, 600} |
| `learning_rate` | {0.01, 0.05, 0.1} |
| `max_depth` | {4, 6, 8, −1 (unlimited)} |
| `num_leaves` | {31, 63, 127} |
| `subsample` | {0.7, 0.8, 1.0} |
| `colsample_bytree` | {0.7, 0.8, 1.0} |
| `reg_alpha` (L1) | {0, 0.1, 1.0} |
| `reg_lambda` (L2) | {0, 1.0, 5.0} |
| `min_child_samples` | {10, 20, 50} |

**Best Parameters Found**: n_estimators=200, learning_rate=0.05, max_depth=4, num_leaves=63, subsample=1.0, colsample_bytree=1.0, reg_alpha=0.1, reg_lambda=1.0, min_child_samples=50

### 6.4 Evaluation Metrics

Three complementary metrics are computed on all three splits:

**Mean Absolute Error (MAE)**:
```
MAE = (1/n) Σ |yᵢ − ŷᵢ|
```
Interpretation: Average absolute prediction error in °C.

**Root Mean Squared Error (RMSE)**:
```
RMSE = √((1/n) Σ (yᵢ − ŷᵢ)²)
```
Interpretation: Standard deviation of prediction errors. More sensitive to large errors than MAE.

**Coefficient of Determination (R²)**:
```
R² = 1 − (Σ (yᵢ − ŷᵢ)²) / (Σ (yᵢ − ȳ)²)
```
Interpretation: Proportion of variance explained by the model. R² = 1.0 is perfect; R² = 0.0 equals the mean baseline; R² < 0 is worse than predicting the mean.

### 6.5 Complete Model Comparison Results

| Model | Train MAE | Train RMSE | Train R² | Val MAE | Val RMSE | Val R² | Test MAE | Test RMSE | Test R² |
|-------|-----------|------------|----------|---------|----------|--------|----------|-----------|---------|
| **XGBoost** ★ | 0.055 | 0.076 | 0.998 | 0.129 | 0.177 | 0.990 | **0.127** | **0.173** | **0.991** |
| HGB | 0.088 | 0.122 | 0.995 | 0.130 | 0.178 | 0.990 | 0.129 | 0.176 | 0.990 |
| LightGBM | 0.109 | 0.155 | 0.993 | 0.134 | 0.189 | 0.989 | 0.132 | 0.184 | 0.989 |
| Ridge | 0.122 | 0.171 | 0.991 | 0.141 | 0.198 | 0.988 | 0.136 | 0.189 | 0.989 |
| Dummy Mean | 1.424 | 1.797 | 0.000 | 1.412 | 1.782 | −0.000 | 1.418 | 1.783 | −0.000 |

### 6.6 Model Selection Rationale

XGBoost was selected as the production model based on:
1. **Lowest test RMSE** (0.173 °C) and **highest test R²** (0.991).
2. **Healthy generalization**: The train-to-test R² gap (0.998 → 0.991 = 0.007) is small; validation and test errors are nearly identical.
3. **Robustness**: all four non-trivial models fall within 0.016 °C test RMSE of each other, so the ranking is stable.

**Interpreting the near-perfect fit.** UHI is a *derived* target: the same ERA5 base temperature is assigned to every station, so UHI reduces almost exactly to the station's land-cover offset (a smooth function of NDVI, built-up %, water proximity, elevation and month) plus rounding. The `uhi_lag1` persistence feature then captures the remaining day-to-day structure. The 0.99 R² therefore measures how well the model reconstructs that deterministic offset surface; it does **not** imply that a real 18-sensor UHI network would be equally predictable.

### 6.7 Model Persistence

The best model is serialized to disk using `joblib`:
```
models/best_model.joblib  (serialized best estimator)
models/metadata.json      (training metadata, feature list, metrics)
models/model_results.csv  (full comparison table)
models/test_predictions.csv  (6,588 rows: actual vs. predicted)
```

---

## 7. Model Explainability — SHAP Analysis

### 7.1 SHAP Theory

SHAP (SHapley Additive exPlanations) values provide a unified measure of feature importance derived from cooperative game theory. For each prediction, SHAP decomposes the output into contributions from each feature:

```
f(x) = φ₀ + Σⱼ φⱼ
```

Where:
- φ₀ is the base value (expected model output over the training set).
- φⱼ is the SHAP value for feature j, representing its marginal contribution to the prediction.

The SHAP value for feature j is defined as the weighted average of marginal contributions across all possible feature coalitions S:

```
φⱼ = Σ_{S⊆N\{j}} [ |S|!(|N|−|S|−1)! / |N|! ] × [ f(S ∪ {j}) − f(S) ]
```

For tree-based models, the `shap.Explainer` uses the TreeSHAP algorithm (Lundberg et al., 2020), which computes exact SHAP values in O(TLD²) time, where T is the number of trees, L is the maximum number of leaves, and D is the maximum tree depth.

### 7.2 Implementation Details

- **Sample size**: 3,000 observations (random sample from the full feature matrix).
- **Pipeline unwrapping**: The SHAP explainer operates on the final estimator inside the pipeline, after imputation and scaling have been applied.
- **Outputs generated**:
  - Beeswarm plot (global feature impact distribution)
  - Bar plot (mean |SHAP| ranking)
  - Dependence plots for the top-3 most important features
  - Feature importance CSV with exact mean |SHAP| values

### 7.3 SHAP Feature Importance Rankings

| Rank | Feature | Human-Readable Label | Mean abs SHAP |
|------|---------|----------------------|---------------|
| 1 | `uhi_lag1` | Prev-Day UHI Intensity | 1.1132 |
| 2 | `ndvi` | NDVI (Vegetation Index) | 0.1885 |
| 3 | `heat_index` | Heat Index (Temp × Humidity) | 0.0816 |
| 4 | `is_monsoon` | Monsoon Season Flag | 0.0685 |
| 5 | `doy_cos` | Day-of-Year Cos | 0.0681 |
| 6 | `built_up_pct` | Built-up Area % | 0.0514 |
| 7 | `green_water_index` | Green-Water Cooling Index | 0.0438 |
| 8 | `temp_lag1` | Prev-Day Temperature | 0.0428 |
| 9 | `month` | Month | 0.0401 |
| 10 | `doy_sin` | Day-of-Year Sin | 0.0328 |
| 11 | `years_since_2015` | Years Since 2015 | 0.0277 |
| 12 | `humidity_pct` | Relative Humidity (%) | 0.0190 |
| 13 | `solar_rad_wm2` | Solar Radiation (Wh/m²/day) | 0.0135 |
| 14 | `humidity_roll3` | 3-Day Rolling Humidity | 0.0126 |
| 15 | `solar_urban_heat` | Solar × Urban Heat Amplifier | 0.0116 |
| 16 | `et0_mm` | Evapotranspiration (mm) | 0.0097 |
| 17 | `wind_speed_kmh` | Wind Speed (km/h) | 0.0095 |
| 18 | `rain_roll7` | 7-Day Rolling Rainfall | 0.0091 |
| 19 | `elevation_m` | Elevation (m) | 0.0084 |
| 20 | `water_proximity_km` | Water Proximity (km) | 0.0072 |
| 21 | `urbanization_pressure` | Urbanization Pressure Index | 0.0057 |
| 22 | `wind_roll3` | 3-Day Rolling Wind Speed | 0.0050 |
| 23 | `temp_roll7` | 7-Day Rolling Avg Temp | 0.0037 |
| 24 | `temp_roll3` | 3-Day Rolling Avg Temp | 0.0029 |
| 25 | `built_x_low_ndvi` | Built-up × Low-NDVI (Concrete Jungle) | 0.0016 |
| 26 | `pop_density_per_km2` | Population Density | 0.0015 |

### 7.4 Interpretation of Key Drivers

1. **Previous-Day UHI (SHAP = 1.11)**: By far the dominant feature. UHI is strongly persistent from one day to the next, so yesterday's value explains most of today's variance. This is expected for a derived target that changes mainly with the monthly seasonal multiplier.

2. **NDVI (SHAP = 0.19)**: The strongest land-cover driver. Higher vegetation consistently reduces UHI, validating the evapotranspiration-cooling pathway.

3. **Heat Index (SHAP = 0.082)**: The temperature–humidity compound adds the largest meteorological contribution, reflecting atmospheric heat trapping.

4. **Seasonality (SHAP ≈ 0.068)**: The monsoon flag and day-of-year cosine capture the strong annual cycle; monsoon months systematically suppress UHI.

5. **Built-up % and Green-Water Index (SHAP = 0.051 / 0.044)**: Impervious fraction and combined green/blue cooling retain independent explanatory power.

6. **Remaining meteorological features**: Humidity, solar radiation, ET0, wind and rainfall each contribute small amounts (< 0.02). Because the same ERA5 base temperature is used at every station, weather variables largely cancel out of the UHI difference, leaving the land-cover offset and its persistence as the main signal.

**Caveat for the simulator.** Counterfactual scenario deltas hold `uhi_lag1` fixed, so they represent short-run marginal effects of changing land cover while persistence is unchanged. Long-run effects would be larger as the lag term adjusts.

---

## 8. Counterfactual Scenario Analysis

### 8.1 Methodology

Scenario analysis modifies specific input features while holding all others constant, then compares model predictions against the unmodified baseline. This implements the "ceteris paribus" principle.

### 8.2 Scenario Definitions

**Scenario A: Urban Greening (+0.10 NDVI)**
- `NDVI = clip(NDVI + 0.10, 0, 1)`
- Derived features are recalculated:
  - `built_x_low_ndvi = built_up_pct × (1 − new_NDVI)`
  - `green_water_index = new_NDVI − water_proximity_km / 10.0`
  - `urbanization_pressure = 0.5×(built/100) + 0.3×clip(pop/22,000, 0, 1) + 0.2×(1 − new_NDVI)`

**Scenario B: Urban Densification (+10% built-up area)**
- `built_up_pct = clip(built_up_pct + 10, 0, 100)`
- Derived features are recalculated:
  - `built_x_low_ndvi = new_built × (1 − NDVI)`
  - `urbanization_pressure = 0.5×(new_built/100) + 0.3×clip(pop/22,000, 0, 1) + 0.2×(1 − NDVI)`

### 8.3 Station-Level Scenario Results

| Station | Category | Baseline UHI (°C) | Greening Δ (°C) | Densification Δ (°C) |
|---------|----------|--------------------|------------------|----------------------|
| MG Road CBD | Urban Core | 5.810 | **−0.226** | 0.000 |
| Indiranagar | Dense Residential-Commercial | 4.699 | −0.023 | 0.000 |
| Koramangala | Dense Commercial | 4.697 | −0.087 | 0.000 |
| Whitefield | IT Corridor | 4.525 | −0.103 | +0.037 |
| Electronic City | IT Corridor | 4.414 | −0.050 | +0.081 |
| Sarjapur Road | IT Corridor Rapid Growth | 4.119 | −0.095 | **+0.145** |
| RR Nagar | Developing Suburban | 3.830 | −0.176 | +0.003 |
| Jayanagar | Mature Residential | 3.801 | −0.175 | +0.140 |
| Malleshwaram | Mature Residential | 3.582 | −0.156 | +0.119 |
| Banashankari | Residential | 3.464 | −0.100 | +0.024 |
| Bellandur | Lake-Adjacent Urban | 3.458 | −0.024 | **+0.145** |
| JP Nagar | Residential | 3.443 | −0.099 | +0.086 |
| Yelahanka | Suburban Airport Vicinity | 2.728 | −0.286 | +0.061 |
| Hebbal | Lake-Adjacent Urban | 2.510 | −0.004 | +0.061 |
| Devanahalli Periurban | Peri-Urban Growth Corridor | 1.698 | **−0.763** | 0.000 |
| Cubbon Park | Urban Green | 0.506 | −0.311 | 0.000 |
| Bannerghatta Forest Edge | Rural Reference | 0.002 | −0.000 | 0.000 |
| Lalbagh Botanical Garden | Urban Green | −0.378 | +0.008 | 0.000 |

**Citywide means**: greening **−0.148 °C**, densification **+0.050 °C**.

### 8.4 Key Scenario Insights

1. **Devanahalli** shows the largest greening benefit (−0.763 °C), because its current NDVI of 0.45 still has significant room for improvement, and its low built-up fraction (30%) means vegetation has a proportionally larger cooling effect.

2. **Cubbon Park** (−0.311 °C) and **Yelahanka** (−0.286 °C) also respond strongly to greening, making them good candidates for tree-planting campaigns.

3. **MG Road CBD** gets −0.226 °C from greening but 0.000 °C from densification. It is already at 92% built-up, so adding 10% clips to 100% and produces no meaningful marginal change.

4. **Sarjapur Road** and **Bellandur** show the largest densification penalties (+0.145 °C), reflecting their rapid development and mid-range built-up fractions (70% and 68%).

5. **Lalbagh Botanical Garden** shows a tiny positive greening delta (+0.008 °C). With NDVI already at 0.55, a +0.10 vegetation step has diminishing marginal returns, and the dominant persistence term is held fixed.

6. **Several stations show zero densification delta** because the model's predicted response to +10% built-up is below the reporting precision once the dominant `uhi_lag1` term is held constant. These are short-run marginal effects; long-run effects would compound as the lag term adjusts.

---

## 9. Exploratory Data Analysis (EDA)

### 9.1 Generated EDA Plots

The training pipeline (`train_model.py`) generates the following static visualizations stored in `models/`:

1. **Yearly UHI Trend** (`yearly_uhi_trend.png`): Citywide mean UHI intensity by year (2015–2024). The annual UHI series is essentially flat, with a fitted slope of about −0.017 °C/year (3.34 °C in 2015 vs 3.13 °C in 2024), while absolute mean temperature rises at about +0.03 °C/year.

2. **Category Bar Chart** (`category_uhi_bar.png`): Mean UHI intensity by station category, with color-coding:
   - Red (>4 °C): Urban Core, Dense Commercial/Residential
   - Orange (2–4 °C): IT Corridors, Residential
   - Green (<2 °C): Rural Reference, Urban Green

3. **Monthly Seasonality** (`monthly_uhi_seasonality.png`): The annual UHI cycle showing monsoon suppression (Jun–Sep) and dry-season amplification (Dec–Mar).

4. **NDVI vs UHI Scatter** (`ndvi_vs_uhi.png`): Per-station scatter plot with built-up percentage mapped to color, showing the inverse relationship between vegetation and UHI.

5. **UHI vs Humidity** (`uhi_vs_humidity.png`): Dual-axis monthly plot (when humidity data is available).

### 9.2 Key Statistical Observations

- **Citywide Mean UHI**: 3.16 °C (substantial urban warming relative to rural baseline).
- **Hottest Station**: MG Road CBD (5.81 °C mean UHI).
- **Coolest Station**: Lalbagh Botanical Garden (−0.38 °C mean UHI — cooler than the rural reference due to irrigation and dense tree canopy).
- **UHI Extremes**: Maximum observed UHI of 7.99 °C (MG Road CBD during a pre-monsoon heat day), minimum of −1.35 °C (transient events where urban areas cool faster than rural during rapid weather changes).
- **Monsoon Suppression**: Mean UHI drops from 3.97 °C in January to 2.38 °C in July (a ~40% reduction).

---

## 10. Web Application Architecture

### 10.1 Technology Stack

| Layer | Technology | Version |
|-------|-----------|---------|
| Backend | Flask | ≥ 3.0.0 |
| Frontend | Vanilla HTML/CSS/JS (SPA) | — |
| Charts | Chart.js | 4.4.0 |
| Maps | Leaflet.js | 1.9.4 |
| Fonts | Google Fonts (Inter, JetBrains Mono) | — |
| Model Serving | Joblib | ≥ 1.3.0 |
| Data Processing | Pandas, NumPy | ≥ 2.2.0, ≥ 1.26.0 |

### 10.2 Application Entry Point

`app.py` serves as both the API server and static page renderer. It runs on `http://localhost:5000` with Flask's development server.

### 10.3 RESTful API Endpoints

| Endpoint | Method | Description | Response |
|----------|--------|-------------|----------|
| `/` | GET | Serves the SPA (index.html) | HTML |
| `/api/status` | GET | Model training status and data source info | JSON |
| `/api/health` | GET | Machine-readable health probe (200 healthy / 503 degraded) | JSON |
| `/api/overview` | GET | Hero statistics, yearly/monthly/category trends, station directory | JSON |
| `/api/heatmap?month=M&year=Y` | GET | Spatiotemporal UHI data filtered by month/year. 0 = all. | JSON |
| `/api/timeseries/<station_id>` | GET | Monthly-aggregated time series for a specific station | JSON |
| `/api/yearly_station` | GET | Per-station UHI by year, grouped for animation | JSON |
| `/api/models` | GET | Full model comparison table and metadata | JSON |
| `/api/shap` | GET | SHAP importance CSV + base64-encoded SHAP plots | JSON |
| `/api/scenarios` | GET | Counterfactual scenario analysis results | JSON |
| `/api/predictions` | GET | Test set (2024) actual vs. predicted values | JSON |
| `/api/predict` | POST | Live inference from user-supplied parameters | JSON |
| `/api/correlation` | GET | Pearson correlation matrix for key variables | JSON |
| `/api/eda_images` | GET | Base64-encoded EDA plot images | JSON |
| `/api/future_projection` | GET | 2025–2035 UHI projections under 3 scenarios | JSON |

### 10.4 Live Prediction API

The `/api/predict` endpoint accepts a JSON POST body with user-specified parameters:
- `ndvi`, `built_up_pct`, `water_proximity_km`, `elevation_m`, `pop_density_per_km2`
- `month`, `year`, `temp_lag1`, `rain_roll7`, `uhi_lag1`
- Optional: `humidity_pct`, `wind_speed_kmh`, `solar_rad_wm2`, `et0_mm`

It constructs the full 26-feature vector (including derived cyclical, interaction, and lag features), runs it through the loaded best model, and returns:
- Predicted UHI value (°C)
- Interpretation category: "Very High UHI" (>5), "High UHI" (>3), "Moderate UHI" (>1), "Low UHI" (>0), or "Cooler than rural" (≤0)

### 10.5 Future Projection Model

The `/api/future_projection` endpoint projects UHI intensity from 2025 to 2035 under three scenarios:

| Scenario | Annual UHI Change | Description |
|----------|-------------------|-------------|
| BAU (Business As Usual) | +0.03 °C/year | Built-up area grows ~1.5%/year |
| Green City | −0.05 °C/year | NDVI increases 0.02/year through urban greening policies |
| Dense City | +0.08 °C/year | Built-up area grows ~3%/year with rapid densification |

### 10.6 Frontend Design

The SPA (`templates/index.html`) uses a minimal black-and-white design system with 8 navigable sections:

1. **Overview**: Hero statistics (5-grid), yearly/temp trends, category bar chart, seasonal pattern, full station directory table.
2. **Map**: Leaflet.js interactive map with UHI-colored circle markers, month/year filters, and animated timeline playback. Uses a green→orange→red→purple color scale.
3. **Time Series**: Station selector grid, multi-variable (UHI/Temp/Rainfall) time series, station profile card, actual-vs-predicted scatter.
4. **Models**: Model comparison table, best model highlight, R² and MAE stat cards.
5. **Explainability**: SHAP bar chart, beeswarm plot, dependence plots, feature importance table.
6. **Simulator**: Interactive sliders for all input parameters with real-time live prediction via the `/api/predict` endpoint.
7. **Forecast**: 2025–2035 projection chart with BAU/Green/Dense scenario lines.
8. **EDA**: Gallery of static EDA plots (yearly trend, category bar, seasonality, NDVI-vs-UHI, humidity).

### 10.7 Design System

The frontend implements a minimalist typographic design:
- **Typography**: Inter (body), JetBrains Mono (data values)
- **Color Palette**: Black/white/grey for UI; green→orange→red→purple only for UHI map encoding
- **Layout**: CSS Grid system with responsive breakpoints at 1024px and 768px
- **Interactions**: Section-based SPA navigation, hover effects, animated map timeline

---

## 11. Results and Discussion

### 11.1 Model Performance Summary

The XGBoost model explains **99.1% of UHI variance** on unseen 2024 data with a mean absolute error of **0.127 °C**. As explained in §6.6, this near-perfect fit is a property of the derived target: UHI is almost completely determined by static land-cover attributes and the monthly seasonal multiplier, with `uhi_lag1` capturing persistence. It should not be read as the accuracy achievable on a physical sensor network.

### 11.2 Generalization Analysis

| Model | Train R² | Test R² | Gap (Overfit Indicator) |
|-------|----------|---------|-------------------------|
| XGBoost ★ | 0.998 | 0.991 | 0.007 (healthy) |
| HGB | 0.995 | 0.990 | 0.005 (healthy) |
| LightGBM | 0.993 | 0.989 | 0.003 (healthy) |
| Ridge | 0.991 | 0.989 | 0.002 (healthy) |
| Dummy Mean | 0.000 | −0.000 | 0.000 |

All non-trivial models generalize cleanly, with validation and test R² within 0.002 of each other. Ridge performs almost as well as the boosted trees because the derived UHI target is nearly a linear function of the land-cover features; gradient boosting adds only a small nonlinear refinement.

### 11.3 Spatial Performance Heterogeneity

Station-level test MAE ranges from 0.027 °C (Bannerghatta Forest Edge, the rural reference with a near-zero target) to 0.217 °C (Devanahalli Periurban). The most challenging stations are transitional/peri-urban locations (Devanahalli 0.217 °C, Yelahanka 0.179 °C, Whitefield 0.175 °C), where land-cover attributes are less extreme and the target transitions between regimes. Dense core stations such as MG Road are easier (0.149 °C) because their large, stable UHI offset is unambiguous.

### 11.4 Policy Implications

1. **Urban Greening**: A +0.10 NDVI step reduces predicted UHI by 0.02–0.76 °C depending on the station, with the greatest benefits in peri-urban and suburban areas (Devanahalli −0.76 °C, Cubbon Park −0.31 °C, Yelahanka −0.29 °C).
2. **Urban Densification**: Adding 10% built-up area increases predicted UHI by 0.00–0.145 °C, with the largest penalties at Sarjapur Road and Bellandur (both +0.145 °C).
3. **Monsoon as Natural Mitigation**: Mean UHI falls ~40% from January (3.97 °C) to July (2.38 °C), suggesting engineered water features could partially replicate monsoon cooling in dry months.
4. **Thermal Equity**: The 6.19 °C mean UHI gap between MG Road CBD (5.81 °C) and Lalbagh Botanical Garden (−0.38 °C) highlights a strong thermal inequity aligned with land use and vegetation cover.

---

## 12. Reproducibility and File Inventory

### 12.1 Project Directory Structure

```
Env EL/
├── app.py                    # Flask web server and REST API
├── train_model.py            # ML training pipeline (models, SHAP, scenarios, EDA)
├── feature_engineering.py    # 26-feature engineering module
├── fetch_real_data.py        # Open-Meteo + NASA POWER fetcher and manifest writer
├── generate_dataset.py       # Explicit synthetic fallback generator
├── requirements.txt          # Python dependencies
├── run.bat                   # Full pipeline launcher (install → train → serve)
├── README.md                 # Project overview
├── docs.md                   # This document
├── LICENSE                   # Apache-2.0
├── NOTICE                    # Open-Meteo / NASA POWER attribution
├── .gitignore
├── data/
│   ├── bangalore_real_daily.csv          # Primary real dataset (65,754 rows, ~10.5 MB)
│   ├── bangalore_microclimate_daily.csv  # Synthetic offline fallback (~7.5 MB)
│   └── data_manifest.json                # Provenance, endpoints, SHA-256, availability
├── models/
│   ├── best_model.joblib               # Serialized XGBoost pipeline (~4.7 MB)
│   ├── metadata.json                   # Model metadata, feature list, metrics
│   ├── model_results.csv               # Full model comparison table
│   ├── test_predictions.csv            # 6,588 test predictions
│   ├── scenario_analysis.csv           # 18-station scenario results
│   ├── scenario_analysis.txt           # Human-readable scenario summary
│   ├── shap_feature_importance.csv     # 26 features with mean abs SHAP
│   ├── shap_beeswarm.png               # SHAP beeswarm plot
│   ├── shap_bar.png                    # SHAP bar importance plot
│   ├── shap_dependence_*.png           # Top-3 SHAP dependence plots
│   ├── yearly_uhi_trend.png            # EDA: yearly UHI trend
│   ├── category_uhi_bar.png            # EDA: UHI by category
│   ├── monthly_uhi_seasonality.png     # EDA: monthly seasonality
│   ├── ndvi_vs_uhi.png                 # EDA: NDVI vs UHI scatter
│   └── uhi_vs_humidity.png             # EDA: UHI vs humidity (dual axis)
├── tests/
│   └── test_smoke.py                   # Data, feature, and API smoke tests
└── templates/
    └── index.html                      # SPA frontend
```

### 12.2 Software Dependencies

```
flask>=3.0.0
numpy>=1.26.0
pandas>=2.2.0
scikit-learn>=1.4.0
shap>=0.46.0
matplotlib>=3.8.0
joblib>=1.3.0
xgboost>=2.0.0
lightgbm>=4.3.0
```

### 12.3 Execution Instructions

```bash
# Option 1: Full pipeline (install + train + serve)
run.bat

# Option 2: Step by step
pip install -r requirements.txt
python train_model.py              # trains on the committed real dataset (~5-10 min)
python train_model.py --fetch-real # optional: refresh data from Open-Meteo + NASA POWER first
python app.py                      # dashboard at http://localhost:5000

# Run the smoke tests
python -m unittest discover -s tests -v
```

> Note: if the committed real dataset is present, `python train_model.py` does **not** call the network. Use `--fetch-real` only when you want to refresh it.

---

## 13. Limitations and Future Work

### 13.1 Current Limitations

1. **Spatial Resolution**: ERA5 reanalysis data (~25 km grid) means all 18 stations receive the same base weather. The physics-informed offset model compensates but is itself an approximation.
2. **Static Land Cover**: NDVI, built-up %, and population density are treated as time-invariant. In reality, Bengaluru's land cover has changed significantly between 2015 and 2024.
3. **No Wind Direction**: Wind direction strongly influences UHI patterns (e.g., lake breezes) but is not included.
4. **Derived UHI Target**: UHI intensity is produced by a land-cover offset model applied to ERA5/POWER temperatures, not measured by a physical sensor network. Absolute UHI magnitudes should be read as internally consistent estimates rather than station observations.
5. **No Cross-Station Spatial Interactions**: The model treats each station independently. In reality, heat from one zone can advect to neighboring zones.

### 13.2 Future Improvements

1. **Dynamic Land Cover**: Integrate annual LULC maps from Google Dynamic World or ESA WorldCover to capture temporal land-use change.
2. **Station-Level IoT Sensors**: Deploy low-cost temperature/humidity sensors at each station for ground-truth validation.
3. **Spatiotemporal Models**: Implement Graph Neural Networks or spatiotemporal kriging to model inter-station heat transport.
4. **Higher-Resolution Weather**: Use WRF (Weather Research and Forecasting) model at 1 km resolution for the Bengaluru domain.
5. **Nighttime UHI**: Extend analysis to separate daytime and nighttime UHI, which have different drivers (solar absorption vs. thermal re-emission).
6. **Street-Level Morphology**: Incorporate sky-view factor, building height, and street canyon aspect ratio as features.
7. **Health Outcome Integration**: Link UHI predictions to hospital admission data and heat-related mortality statistics.

---

## 14. References and Data Sources

### 14.1 Data Sources

1. **Open-Meteo Archive API**: Historical weather data based on ERA5 reanalysis. URL: https://archive-api.open-meteo.com. Free, no API key required.
2. **NASA POWER API**: Prediction of Worldwide Energy Resources. URL: https://power.larc.nasa.gov. Provides satellite-derived and model-assimilated climatological data. Free, no API key required.
3. **NDVI**: Static per-station values in the station table, informed by published Bengaluru land-cover studies. They are not fetched live from satellite imagery by this repository.
4. **Built-up Percentage**: Static per-station values informed by published land-use/land-cover (LULC) statistics for Bengaluru.
5. **Population Density**: Static per-station values based on Census of India ward-level figures, projected to the study period.
6. **Elevation**: Static per-station values representative of SRTM-based elevations for the Bengaluru area.

### 14.2 Key References

- Oke, T.R. (1982). The energetic basis of the urban heat island. *Quarterly Journal of the Royal Meteorological Society*, 108(455), 1-24.
- Ramachandra, T.V., & Kumar, U. (2010). Greater Bangalore: Emerging urban heat island. *GIS Development*, 14(1), 86-104.
- Lundberg, S.M., & Lee, S.I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems*, 30.
- Lundberg, S.M., et al. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, 2, 56-67.
- Ke, G., et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems*, 30.
- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD*, 785-794.
- Steadman, R.G. (1979). The assessment of sultriness. Part I: A temperature-humidity index based on human physiology and clothing science. *Journal of Applied Meteorology*, 18(7), 861-873.
- Allen, R.G., et al. (1998). Crop evapotranspiration: Guidelines for computing crop water requirements. *FAO Irrigation and Drainage Paper* No. 56.

---

*This document was generated from a comprehensive analysis of the project codebase, runtime outputs, and trained model artifacts. All numerical results reflect the actual production training run.*
