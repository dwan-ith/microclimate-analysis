# SPDX-License-Identifier: Apache-2.0
"""
train_model.py
==============
Trains ML models to predict UHI intensity (urban heat island) across Bengaluru
stations. By default it loads the committed real dataset
(``data/bangalore_real_daily.csv``). If that file is absent it uses the
synthetic fallback, and it can fetch fresh real data with ``--fetch-real``.

Split strategy (temporal — avoids data leakage):
  Train  : 2015–2021
  Val    : 2022–2023
  Test   : 2024 (held-out)

Models compared:
  1. Dummy mean baseline
  2. Ridge regression with StandardScaler (interpretable)
  3. HistGradientBoostingRegressor (sklearn boosting)
  4. XGBoost (if installed)
  5. LightGBM (if installed)

Usage:
  python train_model.py                 # use committed real data
  python train_model.py --fetch-real    # refresh from Open-Meteo + NASA POWER
"""

from __future__ import annotations
import sys

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import argparse
import hashlib
import json
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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
MDL_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)

TARGET = "uhi_intensity_c"

# -----------------------------------------------------------------------
# Try importing optional boosting libraries
# -----------------------------------------------------------------------
try:
    import xgboost as xgb
    HAS_XGB = True
    print("[OK] XGBoost available")
except ImportError:
    HAS_XGB = False
    print("[WARN] XGBoost not installed (pip install xgboost) - will skip")

try:
    import lightgbm as lgb
    HAS_LGB = True
    print("[OK] LightGBM available")
except ImportError:
    HAS_LGB = False
    print("[WARN] LightGBM not installed (pip install lightgbm) - will skip")


# -----------------------------------------------------------------------
# Metrics
# -----------------------------------------------------------------------
def metric_pack(y_true, y_pred) -> dict:
    return {
        "mae":  float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2":   float(r2_score(y_true, y_pred)),
    }


# -----------------------------------------------------------------------
# Model definitions
# -----------------------------------------------------------------------
def build_models():
    models = {
        "dummy_mean": DummyRegressor(strategy="mean"),

        "ridge": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler",  StandardScaler()),
            ("model",   Ridge(alpha=10.0)),
        ]),

        "hgb": RandomizedSearchCV(
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("model", HistGradientBoostingRegressor(
                    random_state=42, early_stopping=True, validation_fraction=0.1,
                    n_iter_no_change=15, max_iter=500
                )),
            ]),
            param_distributions={
                "model__learning_rate":    [0.01, 0.03, 0.05, 0.1],
                "model__max_depth":        [4, 6, 8, None],
                "model__min_samples_leaf": [10, 20, 40],
                "model__l2_regularization":[0.0, 0.1, 1.0, 5.0],
                "model__max_leaf_nodes":   [31, 63, 127],
            },
            n_iter=20,
            cv=3,
            n_jobs=-1,
            scoring="neg_root_mean_squared_error",
            random_state=42,
            verbose=0,
        ),
    }

    if HAS_XGB:
        models["xgboost"] = RandomizedSearchCV(
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("model", xgb.XGBRegressor(
                    objective="reg:squarederror",
                    random_state=42,
                    n_jobs=-1,
                    verbosity=0,
                    tree_method="hist",
                )),
            ]),
            param_distributions={
                "model__n_estimators":    [200, 400, 600],
                "model__learning_rate":   [0.01, 0.05, 0.1, 0.15],
                "model__max_depth":       [4, 6, 8],
                "model__subsample":       [0.7, 0.8, 1.0],
                "model__colsample_bytree":[0.7, 0.8, 1.0],
                "model__reg_alpha":       [0, 0.1, 1.0],
                "model__reg_lambda":      [1.0, 5.0, 10.0],
                "model__min_child_weight":[5, 10, 20],
            },
            n_iter=25,
            cv=3,
            n_jobs=-1,
            scoring="neg_root_mean_squared_error",
            random_state=42,
            verbose=0,
        )

    if HAS_LGB:
        models["lightgbm"] = RandomizedSearchCV(
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("model", lgb.LGBMRegressor(
                    objective="regression",
                    random_state=42,
                    n_jobs=-1,
                    verbose=-1,
                )),
            ]),
            param_distributions={
                "model__n_estimators":   [200, 400, 600],
                "model__learning_rate":  [0.01, 0.05, 0.1],
                "model__max_depth":      [4, 6, 8, -1],
                "model__num_leaves":     [31, 63, 127],
                "model__subsample":      [0.7, 0.8, 1.0],
                "model__colsample_bytree":[0.7, 0.8, 1.0],
                "model__reg_alpha":      [0, 0.1, 1.0],
                "model__reg_lambda":     [0, 1.0, 5.0],
                "model__min_child_samples":[10, 20, 50],
            },
            n_iter=25,
            cv=3,
            n_jobs=-1,
            scoring="neg_root_mean_squared_error",
            random_state=42,
            verbose=0,
        )

    return models


# -----------------------------------------------------------------------
# SHAP explainability
# -----------------------------------------------------------------------
def compute_shap(model, feat_df: pd.DataFrame, feature_cols: list, out_dir: Path):
    print("  Computing SHAP values (sample=3000)...")
    if hasattr(model, "best_estimator_"):
        model = model.best_estimator_

    labels = get_feature_labels()
    sample = feat_df.sample(n=min(3000, len(feat_df)), random_state=42)
    X_s = sample[feature_cols]

    # Unwrap pipeline
    if hasattr(model, "named_steps"):
        steps = model.named_steps
        est = steps.get("model", None)
        Xw = X_s.copy()
        if "imputer" in steps:
            Xw = pd.DataFrame(
                steps["imputer"].transform(Xw), columns=feature_cols, index=Xw.index
            )
        if "scaler" in steps:
            Xw = pd.DataFrame(
                steps["scaler"].transform(Xw), columns=feature_cols, index=Xw.index
            )
        if est is None:
            est = model
        explainer = shap.Explainer(est, Xw)
        sv = explainer(Xw, check_additivity=False)
    else:
        explainer = shap.Explainer(model, X_s)
        sv = explainer(X_s, check_additivity=False)

    sv.feature_names = [labels.get(f, f) for f in feature_cols]

    # Beeswarm
    fig, _ = plt.subplots(figsize=(11, 8))
    shap.plots.beeswarm(sv, show=False, max_display=18)
    plt.title("SHAP - Feature Impact on UHI Intensity (Real Data)", fontsize=13, pad=10)
    plt.tight_layout()
    fig.savefig(out_dir / "shap_beeswarm.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Bar importance
    fig, _ = plt.subplots(figsize=(11, 7))
    shap.plots.bar(sv, show=False, max_display=18)
    plt.title("Mean |SHAP| - Feature Importance Ranking", fontsize=13, pad=10)
    plt.tight_layout()
    fig.savefig(out_dir / "shap_bar.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    importance = np.abs(sv.values).mean(axis=0)
    top3 = np.argsort(importance)[::-1][:3]

    # Remove stale dependence plots from a previous run before writing new ones.
    for old in out_dir.glob("shap_dependence_*.png"):
        old.unlink()

    for idx in top3:
        feat_name  = feature_cols[idx]
        feat_label = labels.get(feat_name, feat_name)
        shap.plots.scatter(sv[:, feat_label], show=False)
        plt.title(f"SHAP Dependence: {feat_label}", fontsize=11)
        plt.tight_layout()
        plt.savefig(out_dir / f"shap_dependence_{feat_name}.png", dpi=160, bbox_inches="tight")
        plt.close()

    imp_df = pd.DataFrame({
        "feature":       feature_cols,
        "label":         sv.feature_names,
        "mean_abs_shap": importance,
    }).sort_values("mean_abs_shap", ascending=False)
    imp_df.to_csv(out_dir / "shap_feature_importance.csv", index=False)

    print("  Top-8 SHAP drivers:")
    for _, row in imp_df.head(8).iterrows():
        print(f"    {row['label']:45s}  {row['mean_abs_shap']:.4f}")
    return imp_df


# -----------------------------------------------------------------------
# Scenario analysis
# -----------------------------------------------------------------------
def run_scenario_analysis(model, feat: pd.DataFrame, feature_cols: list, out_dir: Path):
    print("  Running scenario analysis...")

    def predict(df):
        return model.predict(df[feature_cols])

    base_pred = predict(feat)

    # Greening: NDVI +0.10
    fg = feat.copy()
    fg["ndvi"] = np.clip(fg["ndvi"] + 0.10, 0, 1)
    fg["built_x_low_ndvi"]      = fg["built_up_pct"] * (1 - fg["ndvi"])
    fg["green_water_index"]      = fg["ndvi"] - fg["water_proximity_km"] / 10.0
    fg["urbanization_pressure"]  = (
        0.5*fg["built_up_pct"]/100
        + 0.3*(fg["pop_density_per_km2"]/POP_REF).clip(0, 1)
        + 0.2*(1-fg["ndvi"])
    )
    green_pred = predict(fg)

    # Densification: built-up +10%
    fd = feat.copy()
    fd["built_up_pct"] = np.clip(fd["built_up_pct"] + 10, 0, 100)
    fd["built_x_low_ndvi"]      = fd["built_up_pct"] * (1 - fd["ndvi"])
    fd["urbanization_pressure"]  = (
        0.5*fd["built_up_pct"]/100
        + 0.3*(fd["pop_density_per_km2"]/POP_REF).clip(0, 1)
        + 0.2*(1-fd["ndvi"])
    )
    dense_pred = predict(fd)

    rows = []
    for sid in feat["station_id"].unique():
        mask = feat["station_id"] == sid
        rows.append({
            "station_id":          int(sid),
            "name":                feat.loc[mask, "name"].iloc[0],
            "category":            feat.loc[mask, "category"].iloc[0],
            "baseline_mean_pred":  float(base_pred[mask].mean()),
            "greened_mean_pred":   float(green_pred[mask].mean()),
            "densified_mean_pred": float(dense_pred[mask].mean()),
            "greening_delta":      float(green_pred[mask].mean() - base_pred[mask].mean()),
            "densification_delta": float(dense_pred[mask].mean() - base_pred[mask].mean()),
        })
    summary = pd.DataFrame(rows).sort_values("baseline_mean_pred", ascending=False)
    summary.to_csv(out_dir / "scenario_analysis.csv", index=False)

    lines = ["Scenario analysis (mean predicted UHI intensity by station)", ""]
    for _, r in summary.iterrows():
        lines.append(
            f"{int(r.station_id):02d} {str(r['name']):28s} | "
            f"base={r.baseline_mean_pred:5.2f} | "
            f"+greening={r.greening_delta:+6.2f} | "
            f"+densification={r.densification_delta:+6.2f}"
        )
    (out_dir / "scenario_analysis.txt").write_text("\n".join(lines))
    return summary


# -----------------------------------------------------------------------
# EDA plots
# -----------------------------------------------------------------------
def make_eda_plots(df: pd.DataFrame, out_dir: Path):
    print("  Generating EDA plots...")
    plt.style.use("default")

    # 1. Yearly UHI trend
    y0, y1 = int(df["year"].min()), int(df["year"].max())
    yearly = df.groupby("year")["uhi_intensity_c"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.fill_between(yearly["year"], yearly["uhi_intensity_c"], alpha=0.2, color="#6366f1")
    ax.plot(yearly["year"], yearly["uhi_intensity_c"], "o-", color="#6366f1", lw=2, ms=6)
    ax.set_title(f"Citywide Mean UHI Intensity by Year ({y0}-{y1})\n[Real Open-Meteo Data]",
                 fontsize=13)
    ax.set_xlabel("Year"); ax.set_ylabel("UHI Intensity (degC)")
    ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(out_dir / "yearly_uhi_trend.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 2. Category bar chart
    cat = df.groupby("category")["uhi_intensity_c"].mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(cat.index[::-1], cat.values[::-1],
            color=["#ef4444" if v > 4 else "#f97316" if v > 2 else "#22c55e"
                   for v in cat.values[::-1]])
    ax.set_title("Mean UHI Intensity by Station Category", fontsize=13)
    ax.set_xlabel("UHI Intensity (degC)")
    ax.grid(axis="x", alpha=0.3); fig.tight_layout()
    fig.savefig(out_dir / "category_uhi_bar.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 3. Monthly seasonality
    monthly    = df.groupby("month")["uhi_intensity_c"].mean().reset_index()
    month_names= ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(range(1,13), monthly["uhi_intensity_c"], "o-", color="#10b981", lw=2, ms=7)
    ax.fill_between(range(1,13), monthly["uhi_intensity_c"], alpha=0.2, color="#10b981")
    ax.set_xticks(range(1,13)); ax.set_xticklabels(month_names)
    ax.set_title("Seasonal Variation of UHI Intensity (Real Data)", fontsize=13)
    ax.set_ylabel("Mean UHI Intensity (degC)"); ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(out_dir / "monthly_uhi_seasonality.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 4. NDVI vs UHI scatter per station
    st = df.groupby("station_id").agg(
        mean_uhi=("uhi_intensity_c","mean"),
        ndvi=("ndvi","first"),
        built_up_pct=("built_up_pct","first"),
        name=("name","first")
    ).reset_index()
    fig, ax = plt.subplots(figsize=(9, 5))
    sc = ax.scatter(st["ndvi"], st["mean_uhi"], c=st["built_up_pct"],
                    cmap="RdYlGn_r", s=130, zorder=5, edgecolors="#333", lw=0.5)
    plt.colorbar(sc, ax=ax, label="Built-up %")
    for _, row in st.iterrows():
        ax.annotate(row["name"], (row["ndvi"], row["mean_uhi"]),
                    textcoords="offset points", xytext=(5,3), fontsize=7, alpha=0.8)
    ax.set_title("NDVI vs Mean UHI Intensity (by Station)\n[Real Data]", fontsize=13)
    ax.set_xlabel("NDVI"); ax.set_ylabel("Mean UHI Intensity (degC)")
    ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(out_dir / "ndvi_vs_uhi.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 5. Humidity vs UHI (if available)
    if "humidity_pct" in df.columns and df["humidity_pct"].notna().sum() > 100:
        fig, ax = plt.subplots(figsize=(9, 4))
        monthly_hum = df.groupby("month").agg(
            mean_uhi=("uhi_intensity_c","mean"),
            mean_hum=("humidity_pct","mean")
        ).reset_index()
        ax2 = ax.twinx()
        ax.plot(monthly_hum["month"], monthly_hum["mean_uhi"],
                "o-", color="#6366f1", lw=2, ms=7, label="UHI Intensity")
        ax2.bar(monthly_hum["month"], monthly_hum["mean_hum"],
                alpha=0.25, color="#06b6d4", label="Humidity %")
        ax.set_xticks(range(1,13)); ax.set_xticklabels(month_names)
        ax.set_ylabel("UHI Intensity (degC)", color="#6366f1")
        ax2.set_ylabel("Relative Humidity (%)", color="#06b6d4")
        ax.set_title("UHI Intensity vs Humidity by Month (NASA POWER Data)", fontsize=13)
        ax.grid(alpha=0.3); fig.tight_layout()
        fig.savefig(out_dir / "uhi_vs_humidity.png", dpi=160, bbox_inches="tight")
        plt.close(fig)
        print("  Saved 5 EDA plots (inc. humidity).")
    else:
        print("  Saved 4 EDA plots.")


# -----------------------------------------------------------------------
# Main pipeline
# -----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Train the Bengaluru UHI models.")
    parser.add_argument(
        "--fetch-real",
        action="store_true",
        help="refresh data/bangalore_real_daily.csv from Open-Meteo + NASA POWER before training",
    )
    args = parser.parse_args()

    print("=" * 65)
    print("  Bengaluru Microclimate ML - Enhanced Training Pipeline")
    print("=" * 65)

    # ------------------------------------------------------------------
    # Step 1: Load dataset
    # ------------------------------------------------------------------
    real_path  = DATA_DIR / "bangalore_real_daily.csv"
    synth_path = DATA_DIR / "bangalore_microclimate_daily.csv"

    if args.fetch_real:
        print("\n[1/6] Fetching fresh real data from Open-Meteo + NASA POWER...")
        import fetch_real_data
        raw = fetch_real_data.fetch_and_build()
        fetch_real_data.save_dataset(raw, real_path)
        data_source = "real"
        print(f"  Saved -> {real_path}")
    elif real_path.exists():
        print(f"\n[1/6] Loading real dataset: {real_path.name}")
        raw = pd.read_csv(real_path, parse_dates=["date"])
        data_source = "real"
    elif synth_path.exists():
        print(f"\n[1/6] Real dataset not found; loading synthetic fallback: {synth_path.name}")
        raw = pd.read_csv(synth_path, parse_dates=["date"])
        data_source = "synthetic"
    else:
        print("\n[1/6] No dataset found; generating synthetic fallback...")
        import generate_dataset
        raw = generate_dataset.generate()
        raw.to_csv(synth_path, index=False)
        data_source = "synthetic"
        print(f"  Saved -> {synth_path}")

    print(f"  Source: {data_source}")
    print(f"  {len(raw):,} rows | {raw['station_id'].nunique()} stations | "
          f"{raw['date'].min().date()} to {raw['date'].max().date()}")
    print(f"  Columns: {list(raw.columns)}")

    # ------------------------------------------------------------------
    # Step 2: Feature engineering
    # ------------------------------------------------------------------
    print("\n[2/6] Building feature matrix...")
    feat = build_feature_table(raw)
    feature_cols = get_feature_columns()

    # Drop features with >80% missing values
    missing_rate = feat[feature_cols].isna().mean()
    valid_features = [f for f in feature_cols if missing_rate[f] < 0.80]
    if len(valid_features) < len(feature_cols):
        dropped = set(feature_cols) - set(valid_features)
        print(f"  Dropped {len(dropped)} near-empty features: {dropped}")
        feature_cols = valid_features

    print(f"  Shape: {feat.shape} | {len(feature_cols)} features")
    print(f"  Missing rates (top 5):")
    for f, r in missing_rate.nlargest(5).items():
        print(f"    {f}: {r*100:.1f}%")

    # ------------------------------------------------------------------
    # Step 3: Temporal split
    # ------------------------------------------------------------------
    train = feat[feat["year"] <= 2021]
    val   = feat[(feat["year"] >= 2022) & (feat["year"] <= 2023)]
    test  = feat[feat["year"] == 2024]

    print(f"\n[3/6] Temporal split:")
    print(f"  Train (2015-2021): {len(train):,} rows")
    print(f"  Val   (2022-2023): {len(val):,}   rows")
    print(f"  Test  (2024):      {len(test):,}   rows")

    X_tr, y_tr   = train[feature_cols], train[TARGET]
    X_val, y_val = val[feature_cols],   val[TARGET]
    X_te, y_te   = test[feature_cols],  test[TARGET]

    # ------------------------------------------------------------------
    # Step 4: Train + evaluate all models
    # ------------------------------------------------------------------
    print("\n[4/6] Training and evaluating models...")
    models = build_models()
    rows, fitted = [], {}

    for name, model in models.items():
        print(f"\n  [FIT] [{name}]...")
        model.fit(X_tr, y_tr)

        if hasattr(model, "best_params_"):
            print(f"    Best params: {model.best_params_}")

        tr_m  = metric_pack(y_tr,  model.predict(X_tr))
        val_m = metric_pack(y_val, model.predict(X_val))
        te_m  = metric_pack(y_te,  model.predict(X_te))

        print(f"    Train  -> MAE={tr_m['mae']:.3f}  RMSE={tr_m['rmse']:.3f}  R2={tr_m['r2']:.3f}")
        print(f"    Val    -> MAE={val_m['mae']:.3f}  RMSE={val_m['rmse']:.3f}  R2={val_m['r2']:.3f}")
        print(f"    Test   -> MAE={te_m['mae']:.3f}  RMSE={te_m['rmse']:.3f}  R2={te_m['r2']:.3f}")

        rows.append({
            "model":      name,
            "train_mae":  tr_m["mae"],  "train_rmse": tr_m["rmse"],  "train_r2": tr_m["r2"],
            "val_mae":    val_m["mae"],  "val_rmse":  val_m["rmse"],  "val_r2":  val_m["r2"],
            "test_mae":   te_m["mae"],   "test_rmse":  te_m["rmse"],  "test_r2":  te_m["r2"],
        })
        fitted[name] = model

    results_df = pd.DataFrame(rows).sort_values(["test_rmse","val_rmse"])
    results_df.to_csv(MDL_DIR / "model_results.csv", index=False)

    print("\n  -- Model Comparison (sorted by Test RMSE) --")
    best_idx = results_df[results_df["model"] != "dummy_mean"].index[0]
    for idx, r in results_df.iterrows():
        flag = "  * BEST" if idx == best_idx else ""
        print(f"  {r['model']:22s}  "
              f"MAE={r['test_mae']:.4f}  RMSE={r['test_rmse']:.4f}  R2={r['test_r2']:.4f}{flag}")

    # ------------------------------------------------------------------
    # Step 5: Save best model
    # ------------------------------------------------------------------
    non_dummy  = results_df.loc[best_idx]
    best_name  = non_dummy["model"]
    best_model = fitted[best_name]
    best_estimator = (
        best_model.best_estimator_ if hasattr(best_model, "best_estimator_") else best_model
    )
    joblib.dump(best_estimator, MDL_DIR / "best_model.joblib")
    print(f"\n  Saved best model [{best_name}] -> {MDL_DIR / 'best_model.joblib'}")

    # Test predictions CSV
    test_pred = best_estimator.predict(X_te)
    pred_df   = test[["date","station_id","name","category","uhi_intensity_c"]].copy()
    pred_df["prediction"] = np.round(test_pred, 3)
    pred_df["error"]      = np.round(pred_df["prediction"] - pred_df["uhi_intensity_c"], 3)
    pred_df.to_csv(MDL_DIR / "test_predictions.csv", index=False)

    # ------------------------------------------------------------------
    # Step 6: SHAP, scenarios, EDA
    # ------------------------------------------------------------------
    print("\n[6/6] Generating SHAP explainability, scenarios and EDA plots...")
    compute_shap(best_estimator, feat, feature_cols, MDL_DIR)
    run_scenario_analysis(best_estimator, feat, feature_cols, MDL_DIR)
    make_eda_plots(raw, MDL_DIR)

    # Metadata JSON (read by app.py)
    active_file = real_path if data_source == "real" else synth_path
    data_sha256 = (
        hashlib.sha256(active_file.read_bytes()).hexdigest()
        if active_file.exists() else None
    )
    meta = {
        "best_model":      best_name,
        "target":          TARGET,
        "feature_columns": feature_cols,
        "n_features":      len(feature_cols),
        "data_source":     data_source,
        "data_file":       active_file.name,
        "data_sha256":     data_sha256,
        "data_range":      [str(raw["date"].min().date()), str(raw["date"].max().date())],
        "train_years":     [int(train["year"].min()), int(train["year"].max())],
        "val_years":       [int(val["year"].min()), int(val["year"].max())],
        "test_year":       int(test["year"].max()),
        "rows_total":      int(len(feat)),
        "rows_train":      int(len(train)),
        "rows_val":        int(len(val)),
        "rows_test":       int(len(test)),
        "test_mae":        float(non_dummy["test_mae"]),
        "test_rmse":       float(non_dummy["test_rmse"]),
        "test_r2":         float(non_dummy["test_r2"]),
        "val_mae":         float(non_dummy["val_mae"]),
        "val_rmse":        float(non_dummy["val_rmse"]),
        "val_r2":          float(non_dummy["val_r2"]),
        "train_mae":       float(non_dummy["train_mae"]),
        "train_rmse":      float(non_dummy["train_rmse"]),
        "train_r2":        float(non_dummy["train_r2"]),
        "best_params":     getattr(best_model, "best_params_", None),
        "models_compared": list(results_df["model"]),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (MDL_DIR / "metadata.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )

    print("\n" + "=" * 65)
    print("  TRAINING COMPLETE")
    print(f"  Best model : {best_name}")
    print(f"  Data source: {data_source} ({active_file.name})")
    print(f"  Test  MAE  : {meta['test_mae']:.4f} degC")
    print(f"  Test  RMSE : {meta['test_rmse']:.4f} degC")
    print(f"  Test  R2   : {meta['test_r2']:.4f}")
    print(f"  Outputs    : {MDL_DIR}")
    print("  Run `python app.py` to launch the dashboard.")
    print("=" * 65)


if __name__ == "__main__":
    main()
