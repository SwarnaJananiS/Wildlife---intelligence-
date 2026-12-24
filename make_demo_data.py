"""
make_demo_data.py — creates PRACTICE datasets that look like hackathon data.

Use this only until the organisers give you the real files.
It deliberately adds problems (missing values, duplicates, mixed units,
mixed date formats) so preprocess.py has real cleaning work to do.

Output (data/raw/):
  terrain.csv       one row per grid cell: elevation, vegetation, moisture, fuel
  weather.csv       daily historical weather
  fire_history.csv  past days: which cells caught fire (1) or not (0)
  sim_weather.csv   weather every 10 minutes for the simulation day
  assets.csv        villages, school and tea estate to protect
"""
import os
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N = 64                       # 64 x 64 grid
os.makedirs("data/raw", exist_ok=True)

# ---------- terrain ----------
yy, xx = np.mgrid[0:N, 0:N]
# hills: a few smooth bumps
elev = 1800 + np.zeros((N, N))
for cx, cy, h, w in [(15, 20, 420, 12), (45, 40, 560, 14), (30, 55, 300, 9), (55, 10, 250, 8)]:
    elev += h * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * w * w))
elev += rng.normal(0, 8, (N, N))

# a river valley = wet and low vegetation
river = np.abs(yy - (32 + 10 * np.sin(xx / 9))) < 1.5
veg = np.clip(0.55 + 0.3 * np.sin(xx / 7) * np.cos(yy / 11) + rng.normal(0, 0.08, (N, N)), 0.05, 1)
veg[river] = 0.1
moist = np.clip(0.35 - 0.15 * veg + 0.0002 * (elev - 1800) + rng.normal(0, 0.05, (N, N)), 0.05, 0.9)
moist[river] = 0.95
fuel = np.where(veg > 0.7, "forest", np.where(veg > 0.4, "shrub", "grass"))
fuel[river] = "water"

terrain = pd.DataFrame({
    "x": xx.ravel(), "y": yy.ravel(),
    "elevation": elev.ravel().round(1),
    "vegetation_density": veg.ravel().round(3),
    "moisture": moist.ravel().round(3),
    "fuel_type": fuel.ravel(),
})
# --- add mess ---
terrain["elev_unit"] = "m"
feet = rng.random(len(terrain)) < 0.05                       # 5% recorded in feet
terrain.loc[feet, "elevation"] = (terrain.loc[feet, "elevation"] * 3.281).round(1)
terrain.loc[feet, "elev_unit"] = "ft"
pct = rng.random(len(terrain)) < 0.04                        # 4% vegetation as percent
terrain.loc[pct, "vegetation_density"] = (terrain.loc[pct, "vegetation_density"] * 100).round(1)
for col, frac in [("elevation", 0.03), ("vegetation_density", 0.04), ("moisture", 0.05)]:
    terrain.loc[rng.random(len(terrain)) < frac, col] = np.nan
terrain.loc[rng.random(len(terrain)) < 0.02, "fuel_type"] = terrain["fuel_type"].str.upper()
terrain = pd.concat([terrain, terrain.sample(120, random_state=1)])  # duplicates
terrain = terrain.sample(frac=1, random_state=2)                    # shuffle
terrain.to_csv("data/raw/terrain.csv", index=False)

# ---------- historical daily weather ----------
days = pd.date_range("2024-01-01", periods=400, freq="D")
season = np.sin((days.dayofyear - 30) / 365 * 2 * np.pi)       # dry season peak
temp = 20 + 8 * season + rng.normal(0, 3, len(days))
hum = np.clip(55 - 20 * season + rng.normal(0, 10, len(days)), 8, 98)
wind = np.clip(rng.gamma(2.5, 2.2, len(days)), 0, 25)
wdir = (rng.normal(250, 50, len(days))) % 360
rain = np.where(rng.random(len(days)) < 0.25 - 0.15 * season, rng.gamma(2, 4, len(days)), 0)
weather = pd.DataFrame({"date": days, "temperature": temp.round(1), "temp_unit": "C",
                        "humidity": hum.round(1), "wind_speed": wind.round(1), "wind_unit": "m/s",
                        "wind_direction": wdir.round(0), "rainfall_mm": rain.round(1)})
f = rng.random(len(days)) < 0.1
weather.loc[f, "temperature"] = (weather.loc[f, "temperature"] * 9 / 5 + 32).round(1)
weather.loc[f, "temp_unit"] = "F"
k = rng.random(len(days)) < 0.1
weather.loc[k, "wind_speed"] = (weather.loc[k, "wind_speed"] * 3.6).round(1)
weather.loc[k, "wind_unit"] = "km/h"
weather["date"] = [d.strftime("%d/%m/%Y") if rng.random() < 0.2 else d.strftime("%Y-%m-%d") for d in days]
for col in ["temperature", "humidity", "wind_speed"]:
    weather.loc[rng.random(len(days)) < 0.05, col] = np.nan
weather.loc[rng.random(len(days)) < 0.01, "humidity"] = -999          # sensor error code
weather = pd.concat([weather, weather.sample(15, random_state=3)])
weather.to_csv("data/raw/weather.csv", index=False)

# ---------- fire history (labels) ----------
# true (hidden) chance of ignition depends on dryness, vegetation, slope, wind, heat
gy, gx = np.gradient(elev, 100)
slope = np.degrees(np.arctan(np.hypot(gx, gy)))
rows = []
for i, d in enumerate(days):
    cells = rng.choice(N * N, 40, replace=False)
    for c in cells:
        y, x = divmod(c, N)
        if fuel[y, x] == "water":
            continue
        z = (-4.2 + 3.2 * veg[y, x] - 5.0 * moist[y, x] + 0.10 * (temp[i] - 20)
             - 0.05 * (hum[i] - 50) + 0.10 * wind[i] + 0.04 * slope[y, x] - 0.25 * rain[i])
        p = 1 / (1 + np.exp(-z))
        rows.append((days[i].strftime("%Y-%m-%d"), x, y, int(rng.random() < p)))
hist = pd.DataFrame(rows, columns=["date", "x", "y", "fire_occurred"])
hist = pd.concat([hist, hist.sample(200, random_state=4)])
hist.to_csv("data/raw/fire_history.csv", index=False)

# ---------- simulation-day weather, every 10 minutes ----------
steps = 145                                                     # 24 h
t = np.arange(steps)
sim = pd.DataFrame({
    "step": t,
    "time": pd.date_range("2025-03-15 11:00", periods=steps, freq="10min").strftime("%Y-%m-%d %H:%M"),
    "temperature": (31 + 4 * np.sin((t - 12) / 144 * 2 * np.pi) + rng.normal(0, 0.4, steps)).round(1),
    "humidity": (22 - 6 * np.sin((t - 12) / 144 * 2 * np.pi) + rng.normal(0, 1, steps)).round(1),
    # wind from the west, then it swings round from the south-west at ~4 pm (tests adaptability)
    "wind_speed": (np.where(t < 30, 6, 9) + rng.normal(0, 0.6, steps)).round(1),
    "wind_direction": np.where(t < 30, 270, 225).astype(float),
})
sim.loc[rng.random(steps) < 0.04, "wind_speed"] = np.nan
sim.to_csv("data/raw/sim_weather.csv", index=False)

# ---------- places to protect (villages, school, tea estate) ----------
pd.DataFrame([
    ("Kurinji Village", "village", 26, 13, 28, 15),
    ("Hilltop Tea Estate", "tea_estate", 40, 15, 45, 18),
    ("Panchayat School", "school", 12, 25, 13, 26),
    ("Shola Hamlet", "village", 49, 49, 51, 51),
], columns=["name", "type", "x0", "y0", "x1", "y1"]).to_csv("data/raw/assets.csv", index=False)

print("Practice data written to data/raw/")
print(f"  terrain {len(terrain)} rows, weather {len(weather)}, history {len(hist)}, sim weather {len(sim)}")
