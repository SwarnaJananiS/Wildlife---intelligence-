"""
blackout/features.py — per-cell evidence at a checkpoint, built ONLY from packets that have arrived.

For every cell at checkpoint C we combine:
  * physics ensemble (model.py + live wind): P(burning), P(affected), P(new in 3 / 6 steps)
  * sensor evidence from thermal packets with available_step <= C:
      latest reading and its age, max / mean of recent readings, number of readings,
      readings weighted by each source's reliability, 'ever seen hot', and the same in the
      3x3 and 5x5 neighbourhood (fire spreads from neighbours), plus conflict between sources.
"""
import numpy as np
import pandas as pd

N = 64


def neigh_max(a, r):
    pad = np.pad(a, r, constant_values=0)
    return np.max(np.stack([pad[r + dy:N + r + dy, r + dx:N + r + dx] for dy in range(-r, r + 1) for dx in range(-r, r + 1)]), 0)


def neigh_mean(a, r):
    pad = np.pad(a, r, constant_values=0)
    return np.mean(np.stack([pad[r + dy:N + r + dy, r + dx:N + r + dx] for dy in range(-r, r + 1) for dx in range(-r, r + 1)]), 0)


def sensor_features(thermal, scenario, cutoff, reliability):
    th = thermal[(thermal.scenario_id == scenario) & (thermal.available_step <= cutoff) & (thermal.event_step <= cutoff)].copy()
    th["w"] = th["source_id"].map(reliability).fillna(0.5)
    th["age"] = cutoff - th["event_step"]
    f = {}
    def grid_from(series, fill):
        g = np.full(N * N, fill, float); g[series.index.to_numpy()] = series.to_numpy(); return g.reshape(N, N)
    last = th.sort_values("event_step").groupby("cell").tail(1).set_index("cell")
    f["last_reading"] = grid_from(last["thermal"], -1)
    f["last_age"] = grid_from(last["age"], 99)
    recent = th[th.age <= 3]
    f["recent_max"] = grid_from(recent.groupby("cell")["thermal"].max(), -1)
    f["recent_wmean"] = grid_from(recent.groupby("cell").apply(lambda g: np.average(g.thermal, weights=g.w), include_groups=False), -1)
    f["recent_n"] = grid_from(recent.groupby("cell").size(), 0)
    f["recent_spread"] = grid_from(recent.groupby("cell")["thermal"].agg(lambda v: v.max() - v.min()), 0)   # conflict between packets
    hot = th[th.thermal >= 0.6]
    f["ever_hot"] = grid_from(hot.groupby("cell").size() > 0, 0)
    f["first_hot_age"] = grid_from(hot.groupby("cell")["age"].max(), 99)
    f["n_hot"] = grid_from(hot.groupby("cell").size(), 0)
    f["all_mean"] = grid_from(th.groupby("cell")["thermal"].mean(), -1)
    f["all_n"] = grid_from(th.groupby("cell").size(), 0)
    rh = recent[recent.thermal >= 0.6]
    f["recent_hot"] = grid_from(rh.groupby("cell").size() > 0, 0)
    for r in (1, 2):
        f[f"ever_hot_n{r}"] = neigh_mean(f["ever_hot"], r)
        f[f"recent_hot_n{r}"] = neigh_mean(f["recent_hot"], r)
        f[f"recent_max_n{r}"] = neigh_max(f["recent_max"], r)
    f["ever_hot_n4"] = neigh_mean(f["ever_hot"], 4)
    return f


def physics_features(ens):
    f = {"phys_burning": ens["burning"], "phys_affected": ens["affected"], "phys_new3": ens["new_3"], "phys_new6": ens["new_6"]}
    for r in (1, 2):
        f[f"phys_burning_n{r}"] = neigh_mean(ens["burning"], r)
        f[f"phys_affected_n{r}"] = neigh_mean(ens["affected"], r)
    return f


def table(thermal, ens, scenario, cutoff, reliability, terrain):
    f = sensor_features(thermal, scenario, cutoff, reliability)
    f.update(physics_features(ens))
    f["fuel"] = terrain.fuel; f["moisture"] = terrain.moist; f["elev"] = terrain.elev
    f["cutoff"] = np.full((N, N), cutoff, float)
    return pd.DataFrame({k: v.ravel() for k, v in f.items()})
