"""
ooty_grid.py — loads the REAL Ooty 64 x 64 grid (data/raw/ooty_grid_*.csv) for preprocess.py.

Source files: ooty_multisource_proxies_20240101.pdf and risk_scores.pdf (same grid + a relative
risk score and risk band), converted from PDF by scripts/pdf_to_csv.py.
Columns: row, col, elevation_m, slope_deg, vegetation_fraction, moisture_fraction,
wind_speed_m_s, wind_to_deg, latitude, longitude, dominant_worldcover_code,
temperature_c, relative_humidity_pct, precipitation_mm_day[, relative_risk_score, risk_band].

Land cover uses ESA WorldCover codes: 10 tree cover, 20 shrubland, 30 grassland,
40 cropland, 50 built-up, 60 bare/sparse, 70 snow, 80 water, 90 wetland, 95 mangrove, 100 moss.
"""
import glob
import json
import numpy as np
import pandas as pd

N = 64
WORLDCOVER = {  # code: (fuel_type, fuel_load, display name)
    10: ("forest", 1.00, "Tree cover (shola forest / plantation)"),
    20: ("shrub", 0.70, "Shrubland"),
    30: ("grass", 0.60, "Grassland"),
    40: ("cropland", 0.35, "Cropland / tea & vegetable farms"),
    50: ("built", 0.15, "Built-up area"),
    60: ("bare", 0.05, "Bare / sparse ground"),
    80: ("water", 0.00, "Water body"),
    90: ("wetland", 0.10, "Wetland"),
}


def find():
    files = sorted(glob.glob("data/raw/ooty_grid_*.csv"))
    return files[-1] if files else None


def load(path, log):
    d = pd.read_csv(path)
    log(f"OOTY GRID (real data): {path}, {len(d)} rows, {d.shape[1]} columns")

    # --- duplicates and completeness ---
    before = len(d)
    d = d.drop_duplicates(subset=["row", "col"], keep="first")
    log(f"  removed {before - len(d)} duplicate cells")
    full = pd.MultiIndex.from_product([range(N), range(N)], names=["row", "col"]).to_frame(index=False)
    d = full.merge(d, on=["row", "col"], how="left")
    log(f"  {int(d['elevation_m'].isna().sum())} grid cells missing")

    # --- inconsistent measurements: units and ranges ---
    if d["vegetation_fraction"].max() > 1.5:                       # given as percent
        pct = d["vegetation_fraction"] > 1
        d.loc[pct, "vegetation_fraction"] /= 100
        log(f"  converted {pct.sum()} vegetation values from percent")
    if d["moisture_fraction"].max() > 1.5:
        d["moisture_fraction"] /= 100
    for col, lo, hi in [("vegetation_fraction", 0, 1), ("moisture_fraction", 0, 1), ("slope_deg", 0, 90),
                        ("relative_humidity_pct", 0, 100), ("elevation_m", -500, 9000)]:
        bad = (d[col] < lo) | (d[col] > hi)
        if bad.any():
            d.loc[bad, col] = np.nan
        log(f"  {col}: {int(bad.sum())} out-of-range values")
    bad_code = ~d["dominant_worldcover_code"].isin(WORLDCOVER.keys())
    log(f"  land cover: {int(bad_code.sum())} unknown WorldCover codes")
    d.loc[bad_code, "dominant_worldcover_code"] = np.nan

    # --- missing values: fill from the 8 neighbouring cells ---
    def grid(col):
        return d.pivot(index="row", columns="col", values=col).to_numpy(dtype=float)
    def fill(g, name):
        n = int(np.isnan(g).sum())
        for _ in range(6):
            if not np.isnan(g).any():
                break
            pad = np.pad(g, 1, constant_values=np.nan)
            stack = np.stack([pad[1 + dy:N + 1 + dy, 1 + dx:N + 1 + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx])
            with np.errstate(all="ignore"):
                g = np.where(np.isnan(g), np.nanmean(stack, axis=0), g)
        if n:
            log(f"  filled {n} missing '{name}' values from neighbouring cells")
        return np.where(np.isnan(g), np.nanmean(g), g)

    elev = fill(grid("elevation_m"), "elevation")
    veg = np.clip(fill(grid("vegetation_fraction"), "vegetation"), 0, 1)
    moist = np.clip(fill(grid("moisture_fraction"), "moisture"), 0, 1)
    code = grid("dominant_worldcover_code")
    if np.isnan(code).any():                                       # most common neighbour code
        code = pd.DataFrame(code).T.ffill().bfill().T.to_numpy()

    # --- feature engineering + consistency check ---
    gy, gx = np.gradient(elev, 100)
    slope_calc = np.degrees(np.arctan(np.hypot(gx, gy)))
    slope_given = grid("slope_deg")
    ok = ~np.isnan(slope_given)
    corr = np.corrcoef(slope_calc[ok], slope_given[ok])[0, 1] if ok.sum() > 10 else float("nan")
    log(f"  slope check: given slope vs slope recomputed from elevation, correlation {corr:.3f}")
    slope = np.where(ok, slope_given, slope_calc)
    aspect = (np.degrees(np.arctan2(-gx, gy)) + 360) % 360
    fuel = np.vectorize(lambda c: WORLDCOVER.get(int(c), WORLDCOVER[30])[0])(code)
    load_ = np.vectorize(lambda c: WORLDCOVER.get(int(c), WORLDCOVER[30])[1])(code)
    counts = pd.Series(code.ravel()).value_counts()
    log("  land cover: " + ", ".join(f"{WORLDCOVER[int(k)][2]} {v}" for k, v in counts.items() if int(k) in WORLDCOVER))

    # constant columns = a single-day snapshot, not a time series
    consts = [c for c in ["moisture_fraction", "wind_speed_m_s", "wind_to_deg", "temperature_c",
                          "relative_humidity_pct", "precipitation_mm_day"] if d[c].nunique() <= 1]
    log(f"  constant across the grid (single-day snapshot): {', '.join(consts)}")

    out = pd.DataFrame({
        "x": np.tile(np.arange(N), N), "y": np.repeat(np.arange(N), N),
        "latitude": grid("latitude").ravel().round(6), "longitude": grid("longitude").ravel().round(6),
        "elevation": elev.ravel().round(1), "slope": slope.ravel().round(2), "aspect": aspect.ravel().round(0),
        "vegetation_density": veg.ravel().round(3), "moisture": moist.ravel().round(3),
        "fuel_type": fuel.ravel(), "fuel_load": load_.ravel(), "worldcover": code.ravel().astype(int),
    })
    # the team's risk-score file adds a ready-made relative risk index (kept as a reference layer)
    if "relative_risk_score" in d:
        out["dataset_risk"] = grid("relative_risk_score").ravel().round(4)
        out["dataset_risk_band"] = d.pivot(index="row", columns="col", values="risk_band").to_numpy().ravel()
        bands = pd.Series(out["dataset_risk_band"]).value_counts().to_dict()
        corr_v = np.corrcoef(out["dataset_risk"], out["vegetation_density"])[0, 1]
        log(f"  dataset risk score: bands {bands}; correlation with vegetation {corr_v:.2f} (a calculated index, not fire records)")

    # --- weather snapshot -> simulation weather (24 h, every 10 min) ---
    w = {k: float(d[c].median()) for k, c in [("temperature", "temperature_c"), ("humidity", "relative_humidity_pct"),
                                               ("wind_speed", "wind_speed_m_s"), ("wind_to", "wind_to_deg"),
                                               ("rain", "precipitation_mm_day")]}
    wind_from = (w["wind_to"] + 180) % 360                          # dataset gives where wind blows TO
    log(f"  weather 2024-01-01: {w['temperature']:.1f} C, humidity {w['humidity']:.0f}%, wind {w['wind_speed']:.2f} m/s "
        f"blowing towards {w['wind_to']:.0f} deg (from {wind_from:.0f} deg), rain {w['rain']:.0f} mm")
    steps = 145
    times = pd.date_range("2024-01-01 11:00", periods=steps, freq="10min").strftime("%Y-%m-%d %H:%M")
    observed = pd.DataFrame({"step": range(steps), "time": times, "temperature": w["temperature"],
                             "humidity": w["humidity"], "wind_speed": w["wind_speed"], "wind_direction": wind_from,
                             "moisture_factor": 1.0})
    # dry-season stress test (ASSUMED, not observed): a hot, dry, windy Jan-Mar afternoon,
    # same wind direction as observed; fuel moisture scaled down with humidity.
    t = np.arange(steps)
    day = np.sin((t - 12) / 144 * 2 * np.pi)
    dry = pd.DataFrame({"step": t, "time": times, "temperature": (26 + 3 * day).round(1),
                        "humidity": (32 - 8 * day).round(1), "wind_speed": np.where(t < 30, 5.5, 7.5),
                        "wind_direction": np.where(t < 30, wind_from, (wind_from + 45) % 360),
                        "moisture_factor": 0.55})
    meta = {"source": path, "date": "2024-01-01", "center": [float(d["latitude"].mean()), float(d["longitude"].mean())],
            "observed_weather": w, "wind_from_deg": wind_from}

    # --- places to protect: connected built-up areas (8-connected) ---
    built = code == 50
    lab = np.zeros((N, N), int); k = 0
    for y in range(N):
        for x in range(N):
            if built[y, x] and not lab[y, x]:
                k += 1; stack = [(y, x)]; lab[y, x] = k
                while stack:
                    cy, cx = stack.pop()
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            ny, nx = cy + dy, cx + dx
                            if 0 <= ny < N and 0 <= nx < N and built[ny, nx] and not lab[ny, nx]:
                                lab[ny, nx] = k; stack.append((ny, nx))
    comps = sorted(([int(y * N + x) for y, x in zip(*np.where(lab == i))] for i in range(1, k + 1)), key=len, reverse=True)
    comps = [c for c in comps if len(c) >= 6]
    lat, lon = grid("latitude"), grid("longitude")
    assets = []
    for i, cells in enumerate(comps[:8]):
        ys, xs = np.array(cells) // N, np.array(cells) % N
        clat, clon = lat[ys, xs].mean(), lon[ys, xs].mean()
        name = "Ooty town (main built-up area)" if i == 0 else f"Settlement {chr(64 + i)} ({clat:.3f}N, {clon:.3f}E)"
        assets.append({"name": name, "type": "town" if i == 0 else "village", "cells": cells,
                       "weight": 10, "lat": round(float(clat), 4), "lon": round(float(clon), 4)})
    log(f"  places to protect: {len(assets)} built-up areas from WorldCover (largest {len(comps[0]) if comps else 0} cells)")
    return out, observed, dry, assets, meta


def save_assets(assets, meta):
    json.dump({"assets": assets, "meta": meta}, open("data/clean/assets.json", "w"))
