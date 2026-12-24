"""
blackout/clean.py — cleans every Blackout dataset and writes data/blackout/clean/.

Input folder (default data/blackout/raw/): the organisers' pack
  thermal_packets.csv, weather_packets.csv, sensor_sources.csv, checkpoints.csv,
  scenario_catalog.csv, calibration_truth.csv, core_reference/{terrain,weather,
  historical_transitions,resources}.csv
Every fix is counted and written to data/blackout/clean/cleaning_report.txt.
"""
import os
import sys
import numpy as np
import pandas as pd

N = 64
RAW = sys.argv[1] if len(sys.argv) > 1 else "data/blackout/raw"
OUT = "data/blackout/clean"
os.makedirs(OUT, exist_ok=True)
report = []
def log(m):
    print(m); report.append(m)

def neighbour_fill(grid):
    """Fill NaNs in a 64x64 grid with the mean of the 8 neighbours (repeated until full)."""
    g = grid.astype(float).copy()
    for _ in range(10):
        if not np.isnan(g).any():
            break
        pad = np.pad(g, 1, constant_values=np.nan)
        st = np.stack([pad[1 + dy:N + 1 + dy, 1 + dx:N + 1 + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx])
        with np.errstate(all="ignore"):
            g = np.where(np.isnan(g), np.nanmean(st, axis=0), g)
    return np.where(np.isnan(g), np.nanmean(g), g)

# ======================= TERRAIN =======================
t = pd.read_csv(f"{RAW}/core_reference/terrain.csv")
log(f"TERRAIN: {len(t)} rows")
dup_conflict = t[t.duplicated("cell_id", keep=False)].groupby("cell_id").nunique().gt(1).any(axis=1).sum()
t = t.drop_duplicates("cell_id", keep="first")
log(f"  removed {4186 - len(t) if len(t) < 4186 else 0} duplicate cells ({dup_conflict} duplicates disagreed; kept the first)")
t["n"] = t["cell_id"].str[1:].astype(int)
assert (t["x_m"] == (t["n"] % N) * 100).all() and (t["y_m"] == (t["n"] // N) * 100).all(), "cell id must equal y*64 + x"
ft = t["elevation_unit"].eq("ft")
t.loc[ft, "elevation"] = t.loc[ft, "elevation"] / 3.28084
log(f"  converted {ft.sum()} elevations from feet to metres")
bad_fuel = ~t["fuel_density"].between(0, 1)
t.loc[bad_fuel, "fuel_density"] = np.nan
log(f"  {bad_fuel.sum()} invalid fuel densities (-999 sentinel) -> filled from neighbours")
bad_m = ~t["fuel_moisture"].between(0, 1)
t.loc[bad_m, "fuel_moisture"] = np.nan
log(f"  {int(bad_m.sum())} missing/invalid fuel moistures -> filled from neighbours")
full = pd.DataFrame({"n": np.arange(N * N)}).merge(t, on="n", how="left")
log(f"  {int(full['cell_id'].isna().sum())} cells missing entirely")
grid = lambda c: full[c].to_numpy(dtype=float).reshape(N, N)
elev = neighbour_fill(grid("elevation"))
# elevation outliers (e.g. a stray value thousands of metres off): compare with neighbour median
pad = np.pad(elev, 1, mode="edge")
med = np.median(np.stack([pad[1 + dy:N + 1 + dy, 1 + dx:N + 1 + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]), axis=0)
spike = np.abs(elev - med) > 300
elev = np.where(spike, med, elev)
log(f"  {int(spike.sum())} elevation spikes (> 300 m from neighbours) replaced by the neighbour median")
fuel = np.clip(neighbour_fill(grid("fuel_density")), 0, 1)
moist = np.clip(neighbour_fill(grid("fuel_moisture")), 0, 1)
lc = full["land_cover"].fillna("unknown").str.strip().str.lower().to_numpy().reshape(N, N)
burnable = (lc != "rock")
log(f"  land cover: {pd.Series(lc.ravel()).value_counts().to_dict()}; rock treated as non-burnable "
    f"({int((~burnable).sum())} cells)")
pd.DataFrame({"cell_id": [f"C{i:04d}" for i in range(N * N)], "x": np.tile(np.arange(N), N), "y": np.repeat(np.arange(N), N),
              "elevation": elev.ravel().round(2), "fuel_density": fuel.ravel().round(4), "fuel_moisture": moist.ravel().round(4),
              "land_cover": lc.ravel(), "burnable": burnable.ravel().astype(int)}).to_csv(f"{OUT}/terrain.csv", index=False)

# ======================= WEATHER PACKETS =======================
def clean_weather(w, name):
    log(f"{name}: {len(w)} rows")
    key = [c for c in ["scenario_id", "station_id", "event_step", "hour"] if c in w]
    if "packet_id" in w:
        b = len(w); w = w.drop_duplicates("packet_id"); log(f"  removed {b - len(w)} duplicate packet ids")
    b = len(w); w = w.drop_duplicates(key, keep="last"); log(f"  removed {b - len(w)} repeated station reports (same station + time)")
    kmh = w["speed_unit"].astype(str).str.lower().eq("km/h")
    w = w.assign(wind_speed=np.where(kmh, w["wind_speed"] / 3.6, w["wind_speed"]))
    log(f"  converted {kmh.sum()} wind speeds from km/h to m/s")
    bad = ~w["wind_speed"].between(0, 40)
    log(f"  {int(bad.sum())} impossible wind speeds (<0 or >40 m/s, or missing) removed")
    w.loc[bad, "wind_speed"] = np.nan
    bad = ~w["wind_from_deg"].between(0, 360)
    log(f"  {int(bad.sum())} impossible wind directions (<0 or >360 deg, e.g. 400/721 codes) removed")
    w.loc[bad, "wind_from_deg"] = np.nan
    bad = ~w["humidity_pct"].between(0, 100)
    log(f"  {int(bad.sum())} impossible humidity values removed")
    w.loc[bad, "humidity_pct"] = np.nan
    bad = ~w["temp_c"].between(-30, 60)
    log(f"  {int(bad.sum())} impossible temperatures (-999 codes) removed")
    w.loc[bad, "temp_c"] = np.nan
    return w.drop(columns=["speed_unit"])

clean_weather(pd.read_csv(f"{RAW}/weather_packets.csv"), "WEATHER PACKETS").to_csv(f"{OUT}/weather_packets.csv", index=False)
clean_weather(pd.read_csv(f"{RAW}/core_reference/weather.csv"), "CORE WEATHER (hourly)").to_csv(f"{OUT}/core_weather.csv", index=False)

# ======================= THERMAL PACKETS =======================
th = pd.read_csv(f"{RAW}/thermal_packets.csv")
log(f"THERMAL PACKETS: {len(th)} rows")
b = len(th); th = th.drop_duplicates("packet_id"); log(f"  removed {b - len(th)} duplicate packet ids")
v = th["thermal_value"].astype(float)
unit = th["thermal_unit"].astype(str).str.lower()
missing = v.isna() | (v <= -900)
log(f"  {int(missing.sum())} missing readings (blank or -999 code) dropped")
neg = (v < 0) & ~missing
log(f"  {int(neg.sum())} negative readings (sign errors, e.g. -0.35 / -35) -> sign flipped")
v = v.abs()
pct = unit.eq("pct")
# unit label errors: a 'fraction' above 1 is really a percent; a 'pct' above 100 is out of range (saturated)
frac_as_pct = ~pct & (v > 1) & ~missing
log(f"  {int(frac_as_pct.sum())} 'fraction' readings above 1 -> treated as percent")
f = np.where(pct | frac_as_pct, v / 100, v)
sat = (f > 1) & ~missing
log(f"  {int(sat.sum())} readings above 100% (sensor saturation) -> capped at 1.0")
f = np.clip(f, 0, 1)
th = th.assign(thermal=f.round(4), flag_saturated=sat.astype(int), flag_sign=neg.astype(int))[~missing.to_numpy()]
th["cell"] = th["cell_id"].str[1:].astype(int)
bad_cell = ~th["cell"].between(0, N * N - 1)
th = th[~bad_cell]
late = th["available_step"] < th["event_step"]
log(f"  {int(bad_cell.sum())} bad cell ids, {int(late.sum())} packets arriving before they were measured (dropped)")
th = th[~late]
log(f"  latency (arrival - measurement): median {int((th.available_step - th.event_step).median())} steps, max {int((th.available_step - th.event_step).max())}")
th.drop(columns=["thermal_value", "thermal_unit"]).to_csv(f"{OUT}/thermal_packets.csv", index=False)

# ======================= HISTORICAL TRANSITIONS =======================
h = pd.read_csv(f"{RAW}/core_reference/historical_transitions.csv")
log(f"HISTORICAL TRANSITIONS: {len(h)} rows from {h['scenario_id'].nunique()} past fires")
b = len(h); h = h.drop_duplicates(); log(f"  removed {b - len(h)} exact duplicates")
n_nan = int(h.isna().any(axis=1).sum())
h = h.dropna()
log(f"  removed {n_nan} rows with missing values; ignition rate {h['ignited_next_step'].mean():.1%}")
h.to_csv(f"{OUT}/historical_transitions.csv", index=False)

# ======================= OTHER FILES =======================
for f_ in ["sensor_sources.csv", "checkpoints.csv", "scenario_catalog.csv", "calibration_truth.csv"]:
    pd.read_csv(f"{RAW}/{f_}").to_csv(f"{OUT}/{f_}", index=False)
pd.read_csv(f"{RAW}/core_reference/resources.csv").to_csv(f"{OUT}/resources.csv", index=False)
open(f"{OUT}/cleaning_report.txt", "w").write("\n".join(report) + "\n")
print(f"\nClean Blackout data written to {OUT}/")
