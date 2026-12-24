"""
preprocess.py — Step 2: clean and combine the datasets.

Fixes: duplicate rows, missing values, wrong units (ft->m, F->C, km/h->m/s,
percent->fraction), mixed date formats, sensor error codes, inconsistent text.
Feature engineering: slope and aspect from elevation, fuel load, dryness index.
Spatial-temporal join: history rows get their cell's terrain + that day's weather.

Output (data/clean/):
  grid.csv          4096 rows, one per cell, all cleaned features
  training.csv      history joined with terrain + weather (for the ML model)
  sim_weather.csv   10-minute weather with gaps filled
  cleaning_report.txt   what was fixed (show this to the judges!)
"""
import json
import os
import numpy as np
import pandas as pd

N = 64
CELL_M = 100
os.makedirs("data/clean", exist_ok=True)
report = []
def log(msg):
    print(msg)
    report.append(msg)

# ---------------- TERRAIN ----------------
import ooty_grid
import core_grid
CORE = core_grid.available()
REAL = ooty_grid.find() if not CORE else None
if CORE:
    # official Mission 01 core datasets (organisers' pack, core_reference/)
    grid, sim_core, units = core_grid.load(log)
    grid.to_csv("data/clean/grid.csv", index=False)
    json.dump({"units": units}, open("data/clean/units.json", "w"))
    REAL = "core"
elif REAL:
    # real Ooty grid (64 x 64, WorldCover land cover, 1 Jan 2024 weather snapshot)
    grid, sim_obs, sim_dry, assets, meta = ooty_grid.load(REAL, log)
    grid.to_csv("data/clean/grid.csv", index=False)
    ooty_grid.save_assets(assets, meta)
else:
    t = pd.read_csv("data/raw/terrain.csv")
    log(f"TERRAIN: {len(t)} raw rows")
    before = len(t)
    t = t.drop_duplicates(subset=["x", "y"], keep="first")
    log(f"  removed {before - len(t)} duplicate cells")

    t["fuel_type"] = t["fuel_type"].astype(str).str.strip().str.lower()
    ft = t["elev_unit"].eq("ft")
    t.loc[ft, "elevation"] = t.loc[ft, "elevation"] / 3.281
    log(f"  converted {ft.sum()} elevations from feet to metres")
    pct = t["vegetation_density"] > 1
    t.loc[pct, "vegetation_density"] = t.loc[pct, "vegetation_density"] / 100
    log(f"  converted {pct.sum()} vegetation values from percent to 0-1")

    # put everything on the 64x64 grid so we can fill gaps from neighbours
    full = pd.MultiIndex.from_product([range(N), range(N)], names=["y", "x"]).to_frame(index=False)
    t = full.merge(t, on=["x", "y"], how="left")
    missing_cells = t["fuel_type"].isna().sum()
    if missing_cells:
        log(f"  {missing_cells} grid cells had no record at all")

    def fill_from_neighbours(col):
        """Fill a missing cell with the average of its 8 neighbours (spatial interpolation)."""
        g = t.pivot(index="y", columns="x", values=col).to_numpy(dtype=float)
        n_missing = int(np.isnan(g).sum())
        for _ in range(5):                       # repeat in case neighbours are also missing
            if not np.isnan(g).any():
                break
            pad = np.pad(g, 1, constant_values=np.nan)
            stack = np.stack([pad[1 + dy:N + 1 + dy, 1 + dx:N + 1 + dx]
                              for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx])
            with np.errstate(all="ignore"):
                avg = np.nanmean(stack, axis=0)
            g = np.where(np.isnan(g), avg, g)
        g = np.where(np.isnan(g), np.nanmean(g), g)
        log(f"  filled {n_missing} missing '{col}' values from neighbouring cells")
        return g

    elev = fill_from_neighbours("elevation")
    veg = fill_from_neighbours("vegetation_density")
    moist = fill_from_neighbours("moisture")
    fuel = t.pivot(index="y", columns="x", values="fuel_type").fillna("shrub").to_numpy()
    veg = np.clip(veg, 0, 1)
    moist = np.clip(moist, 0, 1)

    # --- feature engineering ---
    gy, gx = np.gradient(elev, CELL_M)                     # rise per metre
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))        # slope in degrees
    aspect = (np.degrees(np.arctan2(-gx, gy)) + 360) % 360 # which way the slope faces
    fuel_load = {"forest": 1.0, "shrub": 0.7, "grass": 0.45, "water": 0.0}
    load = np.vectorize(lambda f: fuel_load.get(f, 0.6))(fuel)
    log(f"  engineered features: slope (max {slope.max():.1f} deg), aspect, fuel_load")

    grid = pd.DataFrame({
        "x": np.tile(np.arange(N), N), "y": np.repeat(np.arange(N), N),
        "elevation": elev.ravel().round(1), "slope": slope.ravel().round(2),
        "aspect": aspect.ravel().round(0), "vegetation_density": veg.ravel().round(3),
        "moisture": moist.ravel().round(3), "fuel_type": fuel.ravel(), "fuel_load": load.ravel(),
    })
    grid.to_csv("data/clean/grid.csv", index=False)


# ---------------- WEATHER (daily) + FIRE HISTORY (practice data only) ----------------
# On the real Ooty grid, fire history comes from NASA FIRMS instead (see ml_ignition_real.py).
if REAL:
    log("PRACTICE WEATHER / FIRE HISTORY: skipped (" + ("official core data: spread learned from historical_transitions.csv" if CORE else "real grid in use; fire records = NASA FIRMS file in data/raw/") + ")")
else:
    w = pd.read_csv("data/raw/weather.csv")
    log(f"WEATHER: {len(w)} raw rows")
    iso = pd.to_datetime(w["date"], format="%Y-%m-%d", errors="coerce")   # 2024-01-31
    dmy = pd.to_datetime(w["date"], format="%d/%m/%Y", errors="coerce")   # 31/01/2024
    w["date"] = iso.fillna(dmy).dt.strftime("%Y-%m-%d")
    log("  unified two date formats (YYYY-MM-DD and DD/MM/YYYY)")
    before = len(w)
    w = w.drop_duplicates(subset=["date"])
    log(f"  removed {before - len(w)} duplicate days")
    f = w["temp_unit"].eq("F")
    w.loc[f, "temperature"] = (w.loc[f, "temperature"] - 32) * 5 / 9
    log(f"  converted {f.sum()} temperatures from F to C")
    k = w["wind_unit"].eq("km/h")
    w.loc[k, "wind_speed"] = w.loc[k, "wind_speed"] / 3.6
    log(f"  converted {k.sum()} wind speeds from km/h to m/s")
    bad = (w["humidity"] < 0) | (w["humidity"] > 100)
    w.loc[bad, "humidity"] = np.nan
    log(f"  removed {bad.sum()} impossible humidity values (sensor error codes)")
    w = w.sort_values("date")
    for col in ["temperature", "humidity", "wind_speed", "wind_direction", "rainfall_mm"]:
        n = w[col].isna().sum()
        w[col] = w[col].interpolate(limit_direction="both")   # fill from nearby days
        if n:
            log(f"  filled {n} missing '{col}' values by time interpolation")
    w = w.drop(columns=["temp_unit", "wind_unit"])
    # dryness: hot + dry + windy + no rain in last 3 days
    w["rain_3day"] = w["rainfall_mm"].rolling(3, min_periods=1).sum()
    w["dryness_index"] = (w["temperature"] / 40 + (100 - w["humidity"]) / 100) / 2

    # ---------------- HISTORY + JOIN ----------------
    h = pd.read_csv("data/raw/fire_history.csv")
    log(f"HISTORY: {len(h)} raw rows")
    before = len(h)
    h = h.drop_duplicates()
    log(f"  removed {before - len(h)} duplicate records")
    train = h.merge(grid, on=["x", "y"], how="left").merge(w, on="date", how="left")
    train = train[train["fuel_type"] != "water"]
    train = train.dropna()
    log(f"  joined with terrain (by cell) and weather (by date): {len(train)} training rows, "
        f"{train['fire_occurred'].mean():.1%} fire rate")
    train.to_csv("data/clean/training.csv", index=False)


# ---------------- SIM WEATHER (10 min) ----------------
if CORE:
    sim_core.to_csv("data/clean/sim_weather.csv", index=False)
    log("SIM WEATHER: official hourly station weather, interpolated to 10-minute steps (24 h from 10:00)")
elif REAL:
    sim_obs.to_csv("data/clean/sim_weather.csv", index=False)
    sim_dry.to_csv("data/clean/sim_weather_dry.csv", index=False)
    log("SIM WEATHER: observed 1 Jan 2024 snapshot held for 24 h + assumed dry-season stress test")
s = pd.read_csv("data/raw/sim_weather.csv") if not REAL else (sim_core if CORE else sim_obs)
n = s.isna().sum().sum()
num = s.select_dtypes("number").columns
s[num] = s[num].interpolate(limit_direction="both")
log(f"SIM WEATHER: {len(s)} ten-minute steps, filled {n} gaps")
if not REAL:
    s.to_csv("data/clean/sim_weather.csv", index=False)

with open("data/clean/cleaning_report.txt", "w") as fh:
    fh.write("\n".join(report) + "\n")
print("\nClean data written to data/clean/")
