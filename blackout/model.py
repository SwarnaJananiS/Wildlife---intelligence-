"""
blackout/model.py — fire physics for The Blackout, built on the REAL historical transitions.

Spread model (ML, trained in fit_spread()): for a burning cell i and an unburnt neighbour j,
  P(j ignites next step | i) = sigmoid(b + w . [fuel_j, moisture_j, slope_ij, wind_toward_j, distance_ij])
Several burning neighbours combine as 1 - prod(1 - p). A cell burns for BURN_STEPS steps.
Everything is vectorised over an ensemble of P possible fires, shape (P, 64, 64).
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

N = 64
CLEAN = "data/blackout/clean"
FEATURES = ["fuel_density", "moisture", "slope_deg", "wind_toward_target_ms", "distance_m"]
NB = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]   # (dx, dy) from source to target


def fit_spread():
    h = pd.read_csv(f"{CLEAN}/historical_transitions.csv")
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(h[FEATURES], h["ignited_next_step"])
    sc, lr = m[0], m[-1]
    w = lr.coef_[0] / sc.scale_
    b = lr.intercept_[0] - (w * sc.mean_).sum()
    return dict(zip(FEATURES, w)), float(b)


class Terrain:
    def __init__(self):
        t = pd.read_csv(f"{CLEAN}/terrain.csv").sort_values("cell_id")
        g = lambda c: t[c].to_numpy(dtype=float).reshape(N, N)
        self.elev, self.fuel, self.moist = g("elevation"), g("fuel_density"), g("fuel_moisture")
        self.burnable = g("burnable").astype(bool)
        self.land = t["land_cover"].to_numpy().reshape(N, N)


def shift(a, dx, dy):
    """out[..., y, x] = a[..., y - dy, x - dx] (value of the source cell that sits at offset (-dx,-dy)); zeros outside."""
    out = np.zeros_like(a)
    H, W = a.shape[-2], a.shape[-1]
    ys, yd = (slice(0, H - dy), slice(dy, H)) if dy >= 0 else (slice(-dy, H), slice(0, H + dy))
    xs, xd = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))
    out[..., yd, xd] = a[..., ys, xs]
    return out


class Physics:
    """Per-direction ignition logits, given wind. north_up=True means north = smaller y (row 0 at the top)."""
    def __init__(self, terrain, coef, intercept, north_up=True, burn_steps=6):
        self.T, self.w, self.b = terrain, coef, intercept
        self.north_up, self.burn_steps = north_up, burn_steps
        base = []
        for dx, dy in NB:
            dist = 141.42 if dx and dy else 100.0
            src_elev = shift(terrain.elev, dx, dy)               # elevation of the burning source for each target
            slope = np.degrees(np.arctan((terrain.elev - src_elev) / dist))
            z = (self.b + self.w["fuel_density"] * terrain.fuel + self.w["moisture"] * terrain.moist
                 + self.w["slope_deg"] * slope + self.w["distance_m"] * dist)
            base.append(z)
        self.base = np.stack(base)                                # (8, 64, 64) without wind
        # unit vector of each spread direction in (east, north) coordinates
        self.dir_en = np.array([[dx, (-dy if north_up else dy)] for dx, dy in NB], float)
        self.dir_en /= np.linalg.norm(self.dir_en, axis=1, keepdims=True)

    def probs(self, wind_speed, wind_from_deg, logit_offset=0.0):
        """Ignition probability per direction. wind_* and logit_offset can be arrays of shape (P,)."""
        ws = np.atleast_1d(np.asarray(wind_speed, float)); wd = np.atleast_1d(np.asarray(wind_from_deg, float))
        off = np.atleast_1d(np.asarray(logit_offset, float))
        to = np.radians(wd + 180.0)                               # direction the wind blows towards
        wvec = np.stack([np.sin(to), np.cos(to)], axis=1) * ws[:, None]   # (P, 2) east, north
        toward = wvec @ self.dir_en.T                             # (P, 8) wind component toward each target
        z = self.base[None] + self.w["wind_toward_target_ms"] * toward[:, :, None, None] + off[:, None, None, None]
        return 1.0 / (1.0 + np.exp(-z))                           # (P, 8, 64, 64)

    def step(self, burn_left, affected, p_dir, rng):
        """One 10-minute step for an ensemble. burn_left: int8 (P,64,64) steps of burning left (0 = not burning)."""
        burning = burn_left > 0
        no_ign = np.ones(burning.shape)
        for k, (dx, dy) in enumerate(NB):
            no_ign *= 1.0 - p_dir[:, k] * shift(burning, dx, dy)
        new = (~affected) & self.T.burnable[None] & (rng.random(burning.shape) > no_ign)
        burn_left = np.where(burning, burn_left - 1, burn_left).astype(np.int8)
        burn_left[new] = self.burn_steps
        affected = affected | new
        return burn_left, affected, new
