"""
ml_ignition_real.py — ML model 1 on the REAL Ooty grid, trained on NASA FIRMS fire detections.

Labels: a cell is "fire" (1) if a VIIRS 375 m active-fire detection fell inside it or in one of
its 8 neighbours (a VIIRS pixel is ~375 m wide, so the exact 100 m cell is uncertain), else 0.
Features: terrain + land cover only (the weather file is a single-day snapshot, so this is a
"where do fires happen" susceptibility model).
Validation: SPATIAL cross-validation. The grid is cut into 16 blocks of 16 x 16 cells and whole
blocks are held out, so neighbouring cells cannot leak answers between train and test.
The team's ready-made risk score is scored against the same fire labels for comparison.
"""
import glob
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score

N = 64


def find_firms():
    for f in sorted(glob.glob("data/raw/*.csv")):
        try:
            cols = set(pd.read_csv(f, nrows=1).columns.str.lower())
        except Exception:
            continue
        if {"latitude", "longitude", "acq_date"} <= cols:
            return f
    return None


def dist_to(mask):
    """Chebyshev distance (in cells) from every cell to the nearest True cell."""
    INF = 10 ** 6
    d = np.where(mask, 0, INF).astype(float)
    for _ in range(2):                                   # two sweeps of a distance transform
        for y in range(N):
            for x in range(N):
                for dy, dx in ((-1, -1), (-1, 0), (-1, 1), (0, -1)):
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < N and 0 <= xx < N:
                        d[y, x] = min(d[y, x], d[yy, xx] + 1)
        for y in range(N - 1, -1, -1):
            for x in range(N - 1, -1, -1):
                for dy, dx in ((1, 1), (1, 0), (1, -1), (0, 1)):
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < N and 0 <= xx < N:
                        d[y, x] = min(d[y, x], d[yy, xx] + 1)
    return np.minimum(d, 64)


def train(grid, log):
    path = find_firms()
    if not path:
        return None
    f = pd.read_csv(path)
    f.columns = f.columns.str.lower()
    log(f"FIRE RECORDS: {path}, {len(f)} detections")
    before = len(f)
    f = f.drop_duplicates(subset=["latitude", "longitude", "acq_date"] + (["acq_time"] if "acq_time" in f else []))
    log(f"  removed {before - len(f)} duplicate detections")
    if "confidence" in f:
        low = f["confidence"].astype(str).str.lower().isin(["l", "low"]) | (pd.to_numeric(f["confidence"], errors="coerce") < 30)
        f = f[~low]
        log(f"  removed {int(low.sum())} low-confidence detections")
    if "type" in f:                                       # FIRMS type: 0 vegetation fire, 1 volcano, 2 static land source, 3 offshore
        nonveg = pd.to_numeric(f["type"], errors="coerce").isin([1, 2, 3])
        f = f[~nonveg]
        log(f"  removed {int(nonveg.sum())} non-vegetation detections (industrial / static sources)")

    lat = grid["latitude"].to_numpy().reshape(N, N); lon = grid["longitude"].to_numpy().reshape(N, N)
    lat_step = (lat[0, 0] - lat[-1, 0]) / (N - 1); lon_step = (lon[0, -1] - lon[0, 0]) / (N - 1)
    rows = np.rint((lat[0, 0] - f["latitude"]) / lat_step).astype(int)
    cols = np.rint((f["longitude"] - lon[0, 0]) / lon_step).astype(int)
    inside = (rows >= 0) & (rows < N) & (cols >= 0) & (cols < N)
    f = f[inside].assign(row=rows[inside], col=cols[inside])
    log(f"  {len(f)} detections inside the 64 x 64 Ooty grid")
    if len(f):
        months = pd.to_datetime(f["acq_date"], errors="coerce").dt.month
        season = (months.between(1, 4)).mean()
        log(f"  {season:.0%} of detections in January-April (dry season)")

    hits = np.zeros((N, N), int)
    for r, c in zip(f["row"], f["col"]):
        hits[r, c] += 1
    label = np.zeros((N, N), int)
    for r, c in zip(*np.where(hits > 0)):
        label[max(0, r - 1):r + 2, max(0, c - 1):c + 2] = 1
    water = (grid["fuel_type"] == "water").to_numpy().reshape(N, N)
    label[water] = 0
    n_pos = int(label.sum())
    log(f"  {int((hits > 0).sum())} cells with detections -> {n_pos} fire-labelled cells (incl. 1-cell neighbourhood)")
    if n_pos < 10 or n_pos > N * N - 10:
        log("  too few fire cells to train a reliable model; keeping the dataset risk index")
        return {"status": "too_few", "source": path, "detections": int(len(f)), "fire_cells": n_pos}

    # ---- features ----
    g = lambda c: grid[c].to_numpy().reshape(N, N)
    wc = g("worldcover")
    asp = np.radians(g("aspect"))
    feats = {
        "elevation": g("elevation"), "slope": g("slope"), "aspect_north": np.cos(asp), "aspect_east": np.sin(asp),
        "vegetation": g("vegetation_density"), "fuel_load": g("fuel_load"),
        "is_forest": (wc == 10) * 1.0, "is_grassland": (wc == 30) * 1.0, "is_cropland": (wc == 40) * 1.0,
        "dist_to_town": dist_to(wc == 50), "dist_to_water": dist_to(wc == 80),
    }
    # local relief: how much higher this cell is than its surroundings (ridges burn more)
    E = g("elevation"); pad = np.pad(E, 3, mode="edge")
    feats["relief"] = E - np.mean([pad[3 + dy:N + 3 + dy, 3 + dx:N + 3 + dx] for dy in range(-3, 4) for dx in range(-3, 4)], axis=0)
    FEAT = list(feats)
    X = pd.DataFrame({k: v.ravel() for k, v in feats.items()})
    y = label.ravel()
    keep = ~water.ravel()
    X, y = X[keep], y[keep]
    blocks = ((np.arange(N * N) // N) // 16 * 4 + (np.arange(N * N) % N) // 16)[keep]

    models = {
        "Random Forest": RandomForestClassifier(n_estimators=400, max_depth=8, min_samples_leaf=10,
                                                class_weight="balanced", random_state=42, n_jobs=-1),
        "Gradient Boosting": HistGradientBoostingClassifier(max_iter=200, max_depth=3, learning_rate=0.05,
                                                            class_weight="balanced", random_state=42),
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
    }
    results, oof = {}, {}
    gkf = GroupKFold(n_splits=4)
    for name, m in models.items():
        p = np.zeros(len(y))
        for tr, te in gkf.split(X, y, blocks):
            if y[tr].sum() == 0:
                p[te] = y[tr].mean(); continue
            m.fit(X.iloc[tr], y[tr]); p[te] = m.predict_proba(X.iloc[te])[:, 1]
        oof[name] = p
        results[name] = {"roc_auc": round(roc_auc_score(y, p), 3), "pr_auc": round(average_precision_score(y, p), 3)}
        log(f"  {name:20s} spatial-CV ROC-AUC {results[name]['roc_auc']}, PR-AUC {results[name]['pr_auc']}")
    if "dataset_risk" in grid:
        dr = grid["dataset_risk"].to_numpy()[keep]
        results["Dataset risk score (reference)"] = {"roc_auc": round(roc_auc_score(y, dr), 3), "pr_auc": round(average_precision_score(y, dr), 3)}
        log(f"  {'Dataset risk score':20s} (no training)  ROC-AUC {results['Dataset risk score (reference)']['roc_auc']}")
    best = max((k for k in models), key=lambda k: results[k]["roc_auc"])
    model = models[best].fit(X, y)
    risk = np.zeros(N * N)
    risk[keep] = model.predict_proba(X)[:, 1]
    if hasattr(model, "feature_importances_"):
        imp = model.feature_importances_
    else:
        from sklearn.inspection import permutation_importance
        imp = np.clip(permutation_importance(model, X, y, scoring="roc_auc", n_repeats=3, random_state=0).importances_mean, 0, None)
    importance = sorted(((k, round(float(v / max(imp.sum(), 1e-9)), 4)) for k, v in zip(FEAT, imp)), key=lambda kv: -kv[1])
    log(f"  best model: {best}; top features {importance[:4]}")
    return {"status": "ok", "source": path, "best_model": best, "metrics": results, "feature_importance": importance,
            "risk": risk, "detections": int(len(f)), "fire_cells": n_pos, "fire_hits": hits.ravel().tolist(),
            "validation": "spatial 4-fold, 16x16-cell blocks", "model": model}
