"""
train_model.py — Step 3: predict wildfire ignition probability.

Trains Random Forest and XGBoost on the same data and keeps the better one.
Validation is split BY DAY: the model is tested on whole days it has never seen,
so it cannot cheat by memorising one day's weather.

Output:
  output/model.joblib          the chosen model
  output/model_report.json     accuracy numbers + feature importance
  viewer/data.js               grid + risk map + weather + places to protect, for the simulator
"""
import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
try:                                   # XGBoost needs libomp on Mac; if it's missing we use
    if os.environ.get("FIRELINE_NO_XGB"):   # scikit-learn's own gradient boosting instead
        raise ImportError
    from xgboost import XGBClassifier
    HAVE_XGB = True
except Exception:
    HAVE_XGB = False
    print("Note: XGBoost not available, using scikit-learn Gradient Boosting instead.")

os.makedirs("output", exist_ok=True)
os.makedirs("viewer", exist_ok=True)

FEATURES = ["elevation", "slope", "vegetation_density", "moisture", "fuel_load",
            "temperature", "humidity", "wind_speed", "rainfall_mm", "rain_3day", "dryness_index"]

grid = pd.read_csv("data/clean/grid.csv")
sim = pd.read_csv("data/clean/sim_weather.csv")
REAL = "latitude" in grid.columns            # real Ooty grid (see ooty_grid.py)
CORE = "burnable" in grid.columns and not REAL   # official core datasets (see core_grid.py)
spread_model = None

if CORE:
    # ML model 1 on the official data: learn fire SPREAD from 12,120 real historical transitions,
    # then map each cell's susceptibility (how readily it ignites from a burning neighbour).
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import brier_score_loss
    h = pd.read_csv("data/blackout/clean/historical_transitions.csv")
    HF = ["fuel_density", "moisture", "slope_deg", "wind_toward_target_ms", "distance_m"]
    Xh, yh, gh = h[HF], h["ignited_next_step"], h["scenario_id"]
    cands = {"Logistic Regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
             "Gradient Boosting": lambda: HistGradientBoostingClassifier(max_iter=200, max_depth=3, learning_rate=0.05, random_state=0)}
    results = {}
    for name, mk in cands.items():
        p = np.zeros(len(yh))
        for tr, te in GroupKFold(5).split(Xh, yh, gh):
            p[te] = mk().fit(Xh.iloc[tr], yh.iloc[tr]).predict_proba(Xh.iloc[te])[:, 1]
        results[name] = {"roc_auc": round(roc_auc_score(yh, p), 3), "brier": round(brier_score_loss(yh, p), 4),
                         "accuracy": round(accuracy_score(yh, p >= 0.5), 3)}
        print(f"{name:20s} grouped-CV over {gh.nunique()} past fires: {results[name]}")
    lr = cands["Logistic Regression"]().fit(Xh, yh)
    sc, m = lr[0], lr[-1]
    wts = m.coef_[0] / sc.scale_; b0 = float(m.intercept_[0] - (wts * sc.mean_).sum())
    spread_model = {"w": dict(zip(["fuel", "moisture", "slope", "wind", "distance"], [round(float(v), 5) for v in wts])),
                    "b": round(b0, 5), "offset": -0.2, "burnSteps": 6,
                    "note": "logistic regression on historical_transitions.csv; offset and burn time calibrated on CAL01"}
    imp = np.abs(m.coef_[0]); importance = sorted(zip(HF, [round(float(v / imp.sum()), 4) for v in imp]), key=lambda kv: -kv[1])
    print("spread model:", spread_model["w"], "b", spread_model["b"])
    # susceptibility: mean ignition chance from a burning neighbour, no wind, over the 8 directions
    E = grid["elevation"].to_numpy().reshape(64, 64)
    fuel = grid["vegetation_density"].to_numpy().reshape(64, 64); moist = grid["moisture"].to_numpy().reshape(64, 64)
    acc = np.zeros((64, 64))
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if not (dx or dy): continue
            dist = 141.42 if dx and dy else 100.0
            src = np.pad(E, 1, mode="edge")[1 - dy:65 - dy, 1 - dx:65 - dx]
            slope_ij = np.degrees(np.arctan((E - src) / dist))
            z = b0 + spread_model["offset"] + wts[0] * fuel + wts[1] * moist + wts[2] * slope_ij + wts[4] * dist
            acc += 1 / (1 + np.exp(-z))
    risk = np.where(grid["burnable"].to_numpy() == 1, (acc / 8).ravel(), 0)
    risk_norm = risk / risk.max()
    best = "Logistic Regression"
    report = {"best_model": best, "metrics": results, "feature_importance": importance,
              "trained_on": f"{len(h)} real spread transitions from {gh.nunique()} past fires (official core data)",
              "validation": "grouped 5-fold: whole past fires held out", "train_rows": int(len(h)), "test_rows": int(len(h)),
              "risk_meaning": "spread susceptibility: mean chance of igniting from a burning neighbour (no wind)"}
    joblib.dump(lr, "output/model.joblib")
    json.dump(report, open("output/model_report.json", "w"), indent=2)
    print(f"Risk map (susceptibility): mean {risk_norm.mean():.3f}")
elif REAL:
    import ml_ignition_real
    res = ml_ignition_real.train(grid, print)
    if res and res["status"] == "ok":
        risk = res["risk"]
        joblib.dump(res["model"], "output/model.joblib")
        report = {k: v for k, v in res.items() if k not in ("risk", "model", "fire_hits")}
        report["trained_on"] = "NASA FIRMS VIIRS fire detections over the Ooty grid"
    else:
        # no usable fire records yet: use the team's ready-made risk index so the simulator still runs
        print("ML model 1: no fire records found in data/raw/ -> using the dataset risk score for now")
        risk = grid["dataset_risk"].to_numpy() if "dataset_risk" in grid else grid["fuel_load"].to_numpy() * grid["vegetation_density"].to_numpy()
        report = {"best_model": "none yet (waiting for fire records)", "metrics": {}, "feature_importance": [],
                  "status": (res or {}).get("status", "no_fire_records"), "trained_on": "not trained"}
    risk = np.where(grid["fuel_type"].eq("water").to_numpy(), 0, risk)
    risk_norm = risk / max(risk.max(), 1e-9)
    if "dataset_risk" in grid:
        report["corr_with_dataset_risk"] = round(float(np.corrcoef(risk_norm, grid["dataset_risk"])[0, 1]), 3)
    report["train_rows"] = report.get("train_rows", 0); report["test_rows"] = report.get("test_rows", 0)
    json.dump(report, open("output/model_report.json", "w"), indent=2, default=str)
    print(f"Risk map: mean {risk_norm.mean():.3f}")
else:
    df = pd.read_csv("data/clean/training.csv")
    # split by DAY: a random 60% of days to train, 20% to tune the cut-off, 20% to test
    days = np.random.default_rng(42).permutation(df["date"].unique())
    n = len(days)
    train = df[df["date"].isin(days[: int(n * 0.6)])]
    val = df[df["date"].isin(days[int(n * 0.6): int(n * 0.8)])]
    test = df[df["date"].isin(days[int(n * 0.8):])]
    print(f"Days: {int(n*0.6)} train / {int(n*0.8)-int(n*0.6)} validation / {n-int(n*0.8)} test "
          f"(fires in test: {int(test['fire_occurred'].sum())})")
    Xtr, ytr, Xte, yte = train[FEATURES], train["fire_occurred"], test[FEATURES], test["fire_occurred"]
    ratio = (ytr == 0).sum() / max((ytr == 1).sum(), 1)
    models = {
        "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=10, min_samples_leaf=5,
                                                class_weight="balanced", random_state=42, n_jobs=-1),
    }
    if HAVE_XGB:
        models["XGBoost"] = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                                          colsample_bytree=0.8, scale_pos_weight=ratio, random_state=42,
                                          eval_metric="logloss", n_jobs=2)
    else:
        models["Gradient Boosting"] = HistGradientBoostingClassifier(max_iter=300, max_depth=4, learning_rate=0.05,
                                                                     class_weight="balanced", random_state=42)

    results = {}
    for name, m in models.items():
        m.fit(Xtr, ytr)
        p = m.predict_proba(Xte)[:, 1]
        # pick the cut-off that gives the best F1 on the validation days
        pv = m.predict_proba(val[FEATURES])[:, 1]
        th = max(np.linspace(0.05, 0.95, 91), key=lambda t: f1_score(val["fire_occurred"], pv >= t))
        pred = p >= th
        results[name] = {
            "roc_auc": round(roc_auc_score(yte, p), 3),
            "accuracy": round(accuracy_score(yte, pred), 3),
            "precision": round(precision_score(yte, pred, zero_division=0), 3),
            "recall": round(recall_score(yte, pred), 3),
            "f1": round(f1_score(yte, pred), 3),
            "threshold": round(float(th), 2),
        }
        print(f"{name:14s} {results[name]}")

    best = max(results, key=lambda k: results[k]["roc_auc"])
    model = models[best]
    print(f"\nBest model: {best}")
    joblib.dump(model, "output/model.joblib")

    if hasattr(model, "feature_importances_"):
        imp = model.feature_importances_
    else:
        imp = np.clip(permutation_importance(model, Xte, yte, scoring="roc_auc", n_repeats=3, random_state=0).importances_mean, 0, None)
    importance = sorted(zip(FEATURES, [round(float(v), 4) for v in imp / imp.sum()]), key=lambda kv: -kv[1])
    print("Feature importance:", importance[:5])

    # ---------- risk map for the simulation day ----------
    start = sim.iloc[:6].mean(numeric_only=True)                  # first hour of the day
    X = grid.copy()
    X["temperature"], X["humidity"], X["wind_speed"] = start["temperature"], start["humidity"], start["wind_speed"]
    X["rainfall_mm"], X["rain_3day"] = 0.0, 0.0
    X["dryness_index"] = (start["temperature"] / 40 + (100 - start["humidity"]) / 100) / 2
    risk = model.predict_proba(X[FEATURES])[:, 1]
    risk[grid["fuel_type"].eq("water").to_numpy()] = 0
    risk_norm = risk / risk.max()
    print(f"Risk map: mean {risk.mean():.3f}, max {risk.max():.3f}")

    report = {"best_model": best, "metrics": results, "feature_importance": importance,
              "train_rows": len(train), "test_rows": len(test), "split": "random 60/20/20 by day"}
    json.dump(report, open("output/model_report.json", "w"), indent=2)

# ---------- export for the simulator (works offline, no server needed) ----------
r = lambda a, d=3: [round(float(v), d) for v in a]
# places to protect: people first (school, village), then economy (tea estate)
ASSET_WEIGHT = {"school": 12, "village": 10, "town": 10, "tea_estate": 4}
assets, meta = [], {}
if CORE:
    pass                                                                            # official data has no settlements
elif os.path.exists("data/clean/assets.json") and "latitude" in grid.columns:      # real Ooty grid
    j = json.load(open("data/clean/assets.json")); assets, meta = j["assets"], j["meta"]
elif os.path.exists("data/raw/assets.csv"):
    for a in pd.read_csv("data/raw/assets.csv").itertuples():
        cells = [y * 64 + x for y in range(int(a.y0), int(a.y1) + 1) for x in range(int(a.x0), int(a.x1) + 1)
                 if grid["fuel_type"].iloc[y * 64 + x] != "water"]
        assets.append({"name": a.name, "type": a.type, "weight": ASSET_WEIGHT.get(a.type, 5), "cells": cells})
def town_station(assets):
    """Assumed town fire station: the built-up cell closest to the centre of the main town."""
    cells = assets[0]["cells"]
    cx = sum(c % 64 for c in cells) / len(cells); cy = sum(c // 64 for c in cells) / len(cells)
    best = min(cells, key=lambda c: (c % 64 - cx) ** 2 + (c // 64 - cy) ** 2)
    return [min(62, best % 64), max(1, best // 64)]
FUEL_CODE = {"water": 0, "grass": 1, "shrub": 2, "forest": 3, "cropland": 4, "built": 5, "bare": 6, "wetland": 7}
def weather_block(df):
    out = {c: r(df[c], 1) for c in ["temperature", "humidity", "wind_speed", "wind_direction"]}
    out["moisture_factor"] = r(df["moisture_factor"], 2) if "moisture_factor" in df else [1.0] * len(df)
    return out
scenarios = {"observed": {"label": ("Official weather (core_reference)" if CORE else "Observed weather" + (" (1 Jan 2024)" if meta else "")), "weather": weather_block(sim)}}
if os.path.exists("data/clean/sim_weather_dry.csv") and meta and not CORE:
    scenarios["dry"] = {"label": "Dry-season stress test (assumed)", "weather": weather_block(pd.read_csv("data/clean/sim_weather_dry.csv"))}
data = {
    "N": 64, "cellMetres": 100, "stepMinutes": 10,
    "elevation": r(grid["elevation"], 1), "slope": r(grid["slope"], 2),
    "vegetation": r(grid["vegetation_density"]), "moisture": r(grid["moisture"]),
    "fuelLoad": r(grid["fuel_load"], 2),
    "water": ([int(b == 0) for b in grid["burnable"]] if CORE else [int(f == "water") for f in grid["fuel_type"]]),
    "risk": r(risk_norm),
    "fuelType": [FUEL_CODE.get(f, 2) for f in grid["fuel_type"]],
    "datasetRisk": r(grid["dataset_risk"]) if "dataset_risk" in grid else None,
    "fireHits": (res["fire_hits"] if REAL and res and res.get("status") == "ok" else None),
    "lat": r(grid["latitude"], 5) if "latitude" in grid else None,
    "lon": r(grid["longitude"], 5) if "longitude" in grid else None,
    "assets": assets,
    "weather": scenarios["observed"]["weather"],
    "scenarios": scenarios,
    "defaultBase": town_station(assets) if (meta and assets) else None,
    "meta": meta,
    "real": bool(meta),
    "core": bool(CORE), "spreadModel": spread_model,
    "unitSpecs": (json.load(open("data/clean/units.json"))["units"] if CORE else None),
    "times": sim["time"].tolist(),
    "model": report,
}
if CORE:
    # official grid has row 0 at the SOUTH edge; flip rows for display so north is up on screen.
    # 'flipY' lets the page show the official cell id (C#### = official_row * 64 + col) on hover.
    flip = lambda a: np.asarray(a).reshape(64, 64)[::-1].ravel().tolist()
    for k, v in list(data.items()):
        if isinstance(v, list) and len(v) == 64 * 64:
            data[k] = flip(v)
    for u in data["unitSpecs"]:
        u["y"] = 63 - u["y"]
    data["flipY"] = True
with open("viewer/data.js", "w") as fh:
    fh.write("// generated by train_model.py\nvar FIRE_DATA = " + json.dumps(data) + ";\n"
             "if (typeof module !== 'undefined') module.exports = FIRE_DATA;\n")
print("Wrote viewer/data.js")
