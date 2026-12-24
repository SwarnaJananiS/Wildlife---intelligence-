"""
blackout/filter.py — reconstructs the hidden fire from unreliable packets and forecasts 30/60 min.

Method: an ENSEMBLE of P possible fires (the physics in model.py) with LOCAL Bayesian updates.
  1. Wind: per step, the robust median of all weather-station packets that have ARRIVED by the
     checkpoint (circular mean for direction). Missing steps are interpolated; after the checkpoint
     the last 3 steps are held (persistence). Every ensemble member gets its own wind error.
  2. Sensors: for each source we learned on CAL01 how its (cleaned) thermal reading is distributed
     when a cell is unburnt / burning / burnt (histograms). A live bias tracker removes drifting
     offsets (e.g. DRONE_B reading too hot) by comparing each source with what the ensemble expects.
  3. Update: when a packet for cell c at step t arrives, the ensemble's share of each state in c is
     multiplied by the sensor likelihood (tempered), and the fewest members needed are switched so the
     ensemble matches the new probabilities. This avoids the "particle collapse" of a plain filter.
  4. Only packets with available_step <= checkpoint are used, each applied at its event_step.
"""
import numpy as np
import pandas as pd
from .model import N, Physics, Terrain, fit_spread

CLEAN = "data/blackout/clean"
STATES = 3            # 0 unburnt, 1 burning, 2 burnt
BINS = np.linspace(0, 1, 11)


def cell_state(burn_left, affected):
    return np.where(burn_left > 0, 1, np.where(affected, 2, 0))


class SensorModel:
    """P(reading bin | state) per source, learned from labelled checkpoints."""
    def __init__(self, thermal, truth, exclude_cutoff=None, smooth=1.0):
        tr = truth if exclude_cutoff is None else truth[truth.cutoff_step != exclude_cutoff]
        tr = tr.assign(state=np.where(tr.burning_now == 1, 1, np.where(tr.affected_now == 1, 2, 0)))
        m = thermal.merge(tr[["scenario_id", "cutoff_step", "cell_id", "state"]],
                          left_on=["scenario_id", "event_step", "cell_id"], right_on=["scenario_id", "cutoff_step", "cell_id"])
        self.sources = sorted(thermal["source_id"].unique())
        self.lik, self.mean, self.n = {}, {}, {}
        for s in self.sources:
            g = m[m.source_id == s]
            H = np.zeros((STATES, len(BINS) - 1)) + smooth
            for k in range(STATES):
                v = g[g.state == k]["thermal"].to_numpy()
                H[k] += np.histogram(v, BINS)[0]
            self.lik[s] = H / H.sum(1, keepdims=True)
            self.mean[s] = np.array([g[g.state == k]["thermal"].mean() if (g.state == k).any() else [0.2, 0.8, 0.3][k] for k in range(STATES)])
            self.n[s] = len(g)

    def likelihood(self, source, value):
        b = np.clip(np.digitize(value, BINS) - 1, 0, len(BINS) - 2)
        return self.lik[source][:, b]                           # (3,) or (3, n)


def wind_series(weather, cutoff, last_step):
    w = weather[weather.available_step <= cutoff]
    steps = range(last_step + 1)
    ws = w.groupby("event_step")["wind_speed"].median().reindex(steps)
    def circ(a):
        a = a.dropna()
        if not len(a): return np.nan
        r = np.radians(a); return (np.degrees(np.arctan2(np.sin(r).mean(), np.cos(r).mean())) + 360) % 360
    wd = w.groupby("event_step")["wind_from_deg"].apply(circ).reindex(steps)
    hum = w.groupby("event_step")["humidity_pct"].median().reindex(steps)
    known = ws.index <= cutoff
    ws[~known] = np.nan; wd[~known] = np.nan
    # unwrap direction so interpolation goes the short way round
    d = wd.copy(); valid = d.dropna()
    if len(valid):
        un = np.degrees(np.unwrap(np.radians(valid.to_numpy())))
        d.loc[valid.index] = un
    ws = ws.interpolate(limit_area="inside"); d = d.interpolate(limit_area="inside")
    hold_s = ws[:cutoff + 1].dropna().tail(3).median() if ws[:cutoff + 1].notna().any() else 6.0
    hold_d = d[:cutoff + 1].dropna().tail(3).median() if d[:cutoff + 1].notna().any() else 90.0
    ws = ws.fillna(hold_s).bfill(); d = d.fillna(hold_d).bfill()
    return ws.to_numpy(), (d.to_numpy() % 360), hum.to_numpy()


class EnsembleFilter:
    def __init__(self, P=200, temper=0.6, floor=0.01, wind_dir_sd=12.0, wind_speed_sd=0.15, offset=-0.2,
                 offset_sd=0.25, burn_steps=6, north_up=False, bias_track=True, seed=0):
        self.P, self.temper, self.floor = P, temper, floor
        self.wd_sd, self.ws_sd, self.offset, self.offset_sd = wind_dir_sd, wind_speed_sd, offset, offset_sd
        self.burn_steps, self.bias_track = burn_steps, bias_track
        coef, b = fit_spread()
        self.T = Terrain()
        self.phys = Physics(self.T, coef, b, north_up=north_up, burn_steps=burn_steps)
        self.seed = seed

    def run(self, thermal, weather, sensors, scenario, cutoff, ignition_cell, horizons=(3, 6)):
        rng = np.random.default_rng(self.seed + cutoff)
        P = self.P
        th = thermal[(thermal.scenario_id == scenario) & (thermal.available_step <= cutoff) & (thermal.event_step <= cutoff)]
        by_step = {t: g for t, g in th.groupby("event_step")}
        ws, wd, _ = wind_series(weather[weather.scenario_id == scenario], cutoff, cutoff + max(horizons))
        # each member: its own constant wind direction error, speed factor and spread offset
        dir_err = rng.normal(0, self.wd_sd, P); spd_fac = np.exp(rng.normal(0, self.ws_sd, P))
        off = rng.normal(self.offset, self.offset_sd, P)
        bl = np.zeros((P, N, N), np.int8); af = np.zeros((P, N, N), bool)
        iy, ix = divmod(ignition_cell, N)
        bl[:, iy, ix] = self.burn_steps; af[:, iy, ix] = True
        bias = {s: 0.0 for s in sensors.sources}
        self.bias_log, self.conflicts = [], 0
        for t in range(0, cutoff + 1):
            if t > 0:
                p = self.phys.probs(ws[t - 1] * spd_fac, wd[t - 1] + dir_err + rng.normal(0, 4, P), off)
                bl, af, _ = self.phys.step(bl, af, p, rng)
            if t in by_step:
                bl, af = self.assimilate(by_step[t], bl, af, sensors, bias, rng)
                self.bias_log.append((t, dict(bias)))
        self._last = (bl.copy(), af.copy(), spd_fac, dir_err, off)
        state = cell_state(bl, af)
        out = {"burning": (state == 1).mean(0), "affected": af.mean(0), "bias": bias, "wind": (ws[cutoff], wd[cutoff])}
        # forecast: no more observations, wind held at the last estimate
        b2, a2 = bl.copy(), af.copy()
        for h in range(1, max(horizons) + 1):
            t = cutoff + h
            p = self.phys.probs(ws[t - 1] * spd_fac, wd[t - 1] + dir_err + rng.normal(0, 4, P), off)
            b2, a2, _ = self.phys.step(b2, a2, p, rng)
            if h in horizons:
                out[f"new_{h}"] = (a2 & ~af).mean(0)
        nb = ~self.T.burnable
        for k in list(out):
            if isinstance(out[k], np.ndarray):
                out[k] = np.where(nb, 0.0, out[k])
        return out

    def run_state(self, thermal, weather, sensors, scenario, cutoff, ignition_cell=2015):
        """Ensemble state at the checkpoint (same random seed as run(), so the same possible fires)."""
        self.run(thermal, weather, sensors, scenario, cutoff, ignition_cell)
        bl, af, spd_fac, dir_err, off = self._last
        return bl.copy(), af.copy(), spd_fac, dir_err, off

    def assimilate(self, packets, bl, af, sensors, bias, rng):
        P = self.P
        st = cell_state(bl, af).reshape(P, -1)
        cells = packets["cell"].to_numpy(); src = packets["source_id"].to_numpy(); val = packets["thermal"].to_numpy()
        # live bias tracking: residual vs the reading the ensemble expects
        if self.bias_track:
            for s in np.unique(src):
                sel = src == s
                q = np.stack([(st[:, cells[sel]] == k).mean(0) for k in range(STATES)])     # (3, n)
                expected = (sensors.mean[s][:, None] * q).sum(0)
                r = np.median(val[sel] - bias[s] - expected)
                bias[s] = 0.8 * bias[s] + 0.2 * (bias[s] + r) if sel.sum() >= 5 else bias[s]
        burn_flat = bl.reshape(P, -1); aff_flat = af.reshape(P, -1)
        # where could the fire plausibly be? ensemble share of affected cells within +-2 cells.
        # A reading can only "create" fire near that zone: a real fire cannot appear far away.
        near = af.mean(0)
        pad = np.pad(near, 2)
        near = np.max(np.stack([pad[2 + dy:N + 2 + dy, 2 + dx:N + 2 + dx] for dy in range(-2, 3) for dx in range(-2, 3)]), 0).ravel()
        for c in np.unique(cells):
            sel = cells == c
            L = np.ones(STATES)
            for s, v in zip(src[sel], val[sel]):
                L *= sensors.likelihood(s, np.clip(v - bias[s], 0, 1)) ** self.temper
            prior = np.array([(st[:, c] == k).mean() for k in range(STATES)])
            fl = self.floor * min(1.0, near[c] * 5)                  # ~0 far from any possible fire
            prior = prior + np.array([self.floor, fl, fl])
            prior /= prior.sum()
            post = prior * L; post /= post.sum()
            target = np.floor(post * P).astype(int)
            target[np.argmax(post - target / P)] += P - target.sum()
            cur = st[:, c]
            counts = np.bincount(cur, minlength=STATES)
            if (counts == target).all():
                continue
            # move the fewest members: take random members from states with too many
            pool = []
            for k in range(STATES):
                extra = counts[k] - target[k]
                if extra > 0:
                    idx = np.flatnonzero(cur == k); pool.extend(rng.choice(idx, extra, replace=False))
            pool = rng.permutation(pool); i = 0
            for k in range(STATES):
                need = target[k] - counts[k]
                for _ in range(max(0, need)):
                    m = pool[i]; i += 1
                    if k == 0:
                        burn_flat[m, c] = 0; aff_flat[m, c] = False
                    elif k == 1:
                        burn_flat[m, c] = rng.integers(1, self.burn_steps + 1); aff_flat[m, c] = True
                    else:
                        burn_flat[m, c] = 0; aff_flat[m, c] = True
            st[:, c] = cell_state(burn_flat[:, c], aff_flat[:, c])
        return burn_flat.reshape(bl.shape), aff_flat.reshape(af.shape)
