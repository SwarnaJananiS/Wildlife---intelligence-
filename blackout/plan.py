"""
blackout/plan.py — dispatch the 6 firefighting units under uncertainty, and measure the effect.

Units (resources.csv): start cell, speed (m/min), capacity (cells it can treat per deployment),
cooldown (min). One 10-minute step = 10 min, so a unit covers speed*10/100 cells per step.

Plans compared, for the next 60 minutes, on the SAME ensemble of possible fires:
  * baseline — each unit drives to the nearest cell whose latest reading looked hot (>= 0.6),
               and treats the nearest hot-looking cells (it trusts raw sensors, ignores uncertainty).
  * AI       — each unit treats the cells with the highest EXPECTED loss it can still prevent:
               P(cell burns within 60 min, after the unit can arrive) x (1 + fuel), using the
               probability maps; units take different areas (greedy, no overlap).
Effect = expected number of newly affected cells in 60 min, averaged over the possible fires.
"""
import numpy as np
from .model import N, NB, shift
from .filter import cell_state


def cells_per_step(speed_m_min):
    return max(1.0, speed_m_min * 10 / 100)


def unit_start(res):
    return [(int(c[1:]) % N, int(c[1:]) // N) for c in res.start_cell]


def cheb(a, b):
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def block(center, k, ok):
    """k treatable cells closest to centre (spiral), inside the grid and allowed by ok(cell)."""
    cx, cy = center; out = []
    for r in range(0, 6):
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if max(abs(dx), abs(dy)) != r: continue
                x, y = cx + dx, cy + dy
                if 0 <= x < N and 0 <= y < N and ok(y * N + x):
                    out.append(y * N + x)
                    if len(out) >= k: return out
    return out


def make_plans(probs, features, res, burnable):
    starts = unit_start(res); spd = [cells_per_step(s) for s in res.speed_m_per_min]; cap = list(res.capacity_cells)
    last = features["last_reading"].to_numpy(); age = features["last_age"].to_numpy()
    hot = np.flatnonzero((last >= 0.6) & (age <= 6) & burnable)
    # ---- baseline: nearest observed hot cell ----
    base = []
    used = set()
    for u, s in enumerate(starts):
        if not len(hot): break
        c = min(hot, key=lambda c: cheb(s, (c % N, c // N)))
        cells = block((c % N, c // N), cap[u], lambda j: burnable[j] and last[j] >= 0.4 and j not in used)
        used.update(cells)
        base.append({"unit": res.unit_id[u], "target": int(c), "cells": [int(x) for x in cells],
                     "arrive_step": int(np.ceil(cheb(s, (c % N, c // N)) / spd[u])), "why": "nearest hot reading"})
    # ---- AI: expected loss prevented ----
    pa, p3, p6, pb = probs["p_affected_now"], probs["p_new_affected_3"], probs["p_new_affected_6"], probs["p_burning_now"]
    fuel = features["fuel"].to_numpy()
    ai, used = [], set()
    for u in np.argsort(spd)[::-1]:                     # fastest units choose first
        s = starts[u]
        best, bv = None, 0
        cand = np.flatnonzero(burnable & ((p6 > 0.05) | (pb > 0.2)))
        for c in cand:
            if c in used: continue
            t = np.ceil(cheb(s, (c % N, c // N)) / spd[u])
            if t > 5: continue
            # loss we can still prevent: new spread not already happening before arrival,
            # plus putting out a likely-burning cell (stops its spread)
            still = p6[c] - (p3[c] if t > 3 else 0.0)
            v = (still + 0.6 * pb[c]) * (1 + fuel[c]) / (1 + 0.15 * t)
            if v > bv: bv, best = v, c
        if best is None: continue
        score = lambda j: (p6[j] + 0.6 * pb[j]) * (1 + fuel[j])
        neigh = block((best % N, best // N), cap[u] * 3, lambda j: burnable[j] and j not in used and pa[j] < 0.95)
        cells = sorted(neigh, key=score, reverse=True)[:cap[u]]
        used.update(block((best % N, best // N), 9, lambda j: True))
        used.update(cells)
        t = int(np.ceil(cheb(s, (best % N, best // N)) / spd[u]))
        why = (f"P(burns within 60 min) {p6[best]:.0%}, P(burning now) {pb[best]:.0%}, fuel {fuel[best]:.2f}, "
               f"arrives in {t * 10} min")
        ai.append({"unit": res.unit_id[u], "target": int(best), "cells": [int(x) for x in cells], "arrive_step": t, "why": why})
    return base, ai


def evaluate(flt, scenario, cutoff, plan, thermal, weather, sensors, wind, seed):
    """Expected new cells in 60 min for a plan, over the physics ensemble at this checkpoint."""
    rng = np.random.default_rng(seed)
    P = flt.P
    # rebuild the ensemble state at the checkpoint (same seed as the forecast run)
    st = flt.run_state(thermal, weather, sensors, scenario, cutoff)
    bl, af, spd_fac, dir_err, off = st
    ws, wd = wind
    a0 = af.copy()
    blocked = np.zeros((N, N), bool)
    for h in range(1, 7):
        for u in plan:
            if u["arrive_step"] == h - 1 or (h == 1 and u["arrive_step"] <= 0):
                for c in u["cells"]:
                    y, x = divmod(c, N); blocked[y, x] = True
                    bl[:, y, x] = 0
        p = flt.phys.probs(ws[cutoff + h - 1] * spd_fac, wd[cutoff + h - 1] + dir_err + rng.normal(0, 4, P), off)
        p = p * (~blocked)[None, None]
        bl, af, _ = flt.phys.step(bl, af, p, rng)
    return float((af & ~a0).sum((1, 2)).mean())


def compare(flt, ens_seed, scenario, cutoff, probs, features, resources, wind, thermal, weather, sensors):
    burnable = flt.T.burnable.ravel()
    base, ai = make_plans(probs, features, resources, burnable)
    ev = lambda plan: evaluate(flt, scenario, cutoff, plan, thermal, weather, sensors, wind, seed=ens_seed + 77)
    e = {"no_action": ev([]), "baseline": ev(base), "ai": ev(ai)}
    return {"baseline": base, "ai": ai, "expected_new_60": e}
