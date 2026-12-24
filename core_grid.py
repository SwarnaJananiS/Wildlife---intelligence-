"""
core_grid.py — the OFFICIAL Mission 01 core datasets (from the organisers' pack, core_reference/).

Uses the cleaned files written by blackout/clean.py (data/blackout/clean/):
  terrain.csv                 64 x 64 cells: elevation, fuel density, fuel moisture, land cover
  core_weather.csv            64 stations x 24 hours: wind, temperature, humidity
  historical_transitions.csv  12,120 real burning->neighbour spread outcomes from 120 past fires
  resources.csv               the 6 firefighting units (start cell, speed, capacity, cooldown)
Grid orientation (checked on the labelled CAL01 fire): x = east, y = NORTH (row 0 is the south edge).
"""
import os
import numpy as np
import pandas as pd

N = 64
CLEAN = "data/blackout/clean"


def available():
    return os.path.exists(f"{CLEAN}/terrain.csv") and os.environ.get("FIRELINE_MAP", "core") == "core"


def load(log):
    t = pd.read_csv(f"{CLEAN}/terrain.csv").sort_values("cell_id")
    log(f"OFFICIAL CORE TERRAIN: {CLEAN}/terrain.csv, {len(t)} cells (cleaned by blackout/clean.py; see its report)")
    g = lambda c: t[c].to_numpy(dtype=float).reshape(N, N)
    elev = g("elevation")
    gy, gx = np.gradient(elev, 100)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    aspect = (np.degrees(np.arctan2(gx, gy)) + 360) % 360
    lc = t["land_cover"].to_numpy()
    fuel_type = np.where(lc == "rock", "bare", lc)
    grid = pd.DataFrame({
        "x": np.tile(np.arange(N), N), "y": np.repeat(np.arange(N), N),
        "elevation": elev.ravel().round(2), "slope": slope.ravel().round(2), "aspect": aspect.ravel().round(0),
        "vegetation_density": g("fuel_density").ravel().round(4), "moisture": g("fuel_moisture").ravel().round(4),
        "fuel_type": fuel_type, "fuel_load": g("fuel_density").ravel().round(4),
        "burnable": t["burnable"].to_numpy(), "land_cover": lc,
    })
    log(f"  land cover: {pd.Series(lc).value_counts().to_dict()} (rock cannot burn)")

    # official hourly weather -> 10-minute simulation weather (24 h starting 10:00)
    w = pd.read_csv(f"{CLEAN}/core_weather.csv")
    def circ(a):
        a = a.dropna(); r = np.radians(a)
        return (np.degrees(np.arctan2(np.sin(r).mean(), np.cos(r).mean())) + 360) % 360
    hourly = w.groupby("hour").agg(wind_speed=("wind_speed", "median"), temperature=("temp_c", "median"),
                                   humidity=("humidity_pct", "median"))
    hourly["wind_direction"] = w.groupby("hour")["wind_from_deg"].apply(circ)
    log(f"  official weather: {w['station_id'].nunique()} stations x {w['hour'].nunique()} hours; "
        f"wind {hourly.wind_speed.min():.1f}-{hourly.wind_speed.max():.1f} m/s from {hourly.wind_direction.min():.0f}-{hourly.wind_direction.max():.0f} deg, "
        f"{hourly.temperature.min():.0f}-{hourly.temperature.max():.0f} C, humidity {hourly.humidity.min():.0f}-{hourly.humidity.max():.0f}%")
    steps = 145
    start = 10
    hrs = (start + np.arange(steps) / 6.0) % 24
    def interp(col, angle=False):
        v = hourly[col].reindex(range(24)).interpolate().bfill().ffill().to_numpy()
        if angle:                                       # unwrap so 350 -> 10 deg interpolates the short way
            u = np.degrees(np.unwrap(np.radians(v)))
            x = np.interp(hrs, np.arange(25), np.concatenate([u, [u[0] + 360 * round((u[-1] - u[0]) / 360)]]))
            return x % 360
        return np.interp(hrs, np.arange(25), np.concatenate([v, v[:1]]))
    sim = pd.DataFrame({"step": range(steps),
                        "time": pd.date_range(f"2025-01-01 {start:02d}:00", periods=steps, freq="10min").strftime("%Y-%m-%d %H:%M"),
                        "temperature": interp("temperature").round(1), "humidity": interp("humidity").round(1),
                        "wind_speed": interp("wind_speed").round(2), "wind_direction": interp("wind_direction", True).round(1),
                        "moisture_factor": 1.0})
    res = pd.read_csv(f"{CLEAN}/resources.csv")
    units = [{"id": r.unit_id, "x": int(r.start_cell[1:]) % N, "y": int(r.start_cell[1:]) // N,
              "speedCells": round(r.speed_m_per_min * 10 / 100, 2), "capacity": int(r.capacity_cells),
              "cooldownSteps": max(1, int(round(r.cooldown_min / 10)))} for r in res.itertuples()]
    log(f"  firefighting units (official): " + ", ".join(f"{u['id']} {u['speedCells']} cells/step cap {u['capacity']} cooldown {u['cooldownSteps']} steps" for u in units))
    return grid, sim, units
