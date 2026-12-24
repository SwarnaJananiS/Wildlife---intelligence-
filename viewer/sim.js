/*
 * sim.js — Steps 4 & 5: physics-based fire spread + firefighting units.
 *
 * Fire spread is a Cellular Automaton on the 64 x 64 grid (1 cell = 100 m, 1 step = 10 min).
 * Each burning cell may ignite each of its 8 neighbours with probability:
 *   p = base x fuel x dryness x slope x wind x ML-risk
 *   - slope:  exp(0.069 * slope angle)           fire runs faster uphill
 *   - wind:   exp(0.045 V) * exp(0.131 V (cos t - 1))   (Alexandridis et al. 2008)
 *   - ML risk: the Random Forest ignition probability for that cell
 *
 * FAIRNESS: every random number comes from hash(seed, step, from, to), so the baseline
 * and optimised runs see exactly the same "luck". Only the strategy differs.
 *
 * Works in the browser (window.FireSim) and in Node (require('./sim.js')).
 */
(function (root) {
  "use strict";
  const FUEL = 0, BURNING = 1, BURNT = 2, SAFE = 3;      // SAFE = extinguished or wetted
  const NB = [[-1, -1], [0, -1], [1, -1], [-1, 0], [1, 0], [-1, 1], [0, 1], [1, 1]];

  const DEFAULTS = {
    seed: 7, ignition: [[20, 22]], startStep: 0, maxSteps: 144,
    units: 4, base: [3, 60], speed: 4, capacity: 8, reach: 3,
    actionCooldown: 1, refillSteps: 3, strategy: "optimised", baseSpread: 0.6,
    firebreakWeight: 0.3, travelPenalty: 1, firebreakMin: 0.15,   // chosen by tune.js
    spotting: true,              // embers can jump 2-5 cells downwind in strong wind
    lookahead: 0,                // optimised: every N steps, simulate both plans ahead and keep the better (0 = off)
    lookaheadSteps: 12, lookaheadRuns: 2,
    protectAssets: true,         // optimised strategy protects villages/school/tea estate first
    commitment: 1,               // >1 = trucks prefer to keep their current target
    initialAttack: 0,            // optimised: rush to the nearest flames while the fire has <= this many burning cells
  };

  // deterministic random number in [0,1) from integers
  function rand(seed, a, b, c) {
    let h = (seed * 374761393 + a * 668265263 + b * 2246822519 + c * 3266489917) >>> 0;
    h = Math.imul(h ^ (h >>> 15), 2246822507) >>> 0;
    h = Math.imul(h ^ (h >>> 13), 3266489909) >>> 0;
    return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
  }

  function cheb(ax, ay, bx, by) { return Math.max(Math.abs(ax - bx), Math.abs(ay - by)); }

  // Which asset each cell belongs to (-1 = none), and a "protection weight" field:
  // cells close to villages/schools count more, fading with distance.
  function assetInfo(data) {
    if (data._assetInfo) return data._assetInfo;
    const N = data.N, n = N * N, of = new Int16Array(n).fill(-1), protect = new Float32Array(n).fill(1);
    const assets = data.assets || [];
    assets.forEach((a, k) => {
      for (const c of a.cells) of[c] = k;
      for (let i = 0; i < n; i++) {
        let d = 1e9;
        for (const c of a.cells) d = Math.min(d, cheb(i % N, (i / N) | 0, c % N, (c / N) | 0));
        protect[i] += a.weight * Math.exp(-d / 2.5);
      }
    });
    return (data._assetInfo = { of, protect, assets });
  }

  function create(data, options) {
    // official core data: no ember spotting in the historical transitions, so it is off by default there;
    // travelPenalty 2 was chosen on the tuning fires for the official map
    const o = Object.assign({}, DEFAULTS, data.defaultBase ? { base: data.defaultBase } : {}, data.core ? { spotting: false, travelPenalty: 2 } : {}, options || {});
    const N = data.N, n = N * N;
    const sim = {
      data, o, N, step: o.startStep, t: 0,
      state: new Uint8Array(n), timer: new Uint8Array(n), ever: new Uint8Array(n),
      windOverride: null, contained: false, containStep: null,
      water: 0, distance: 0, actions: 0, peakFront: 0, log: [], embers: [],
      assetHit: new Uint8Array((data.assets || []).length),
    };
    for (let i = 0; i < n; i++) if (data.water[i]) sim.state[i] = SAFE;
    for (const [x, y] of o.ignition) ignite(sim, y * N + x);
    sim.units = [];
    if (data.unitSpecs && o.units > 0) {
      // official units (resources.csv): own start cell, speed, capacity (cells) and cooldown
      const homes = o.aiStaging ? bestStations(data, data.unitSpecs.length) : data.unitSpecs.map(u => [u.x, u.y]);
      data.unitSpecs.forEach((u, k) => sim.units.push({ id: k, name: u.id, x: homes[k][0], y: homes[k][1], home: homes[k],
        speed: u.speedCells, cap: u.capacity, cooldownSteps: u.cooldownSteps, water: u.capacity,
        cooldown: 0, mode: "ready", target: null, path: [], reason: "waiting at start cell" }));
    } else {
      for (let k = 0; k < o.units; k++) {
        sim.units.push({ id: k, x: Math.min(N - 1, o.base[0] + (k % 2)), y: Math.max(0, o.base[1] - Math.floor(k / 2)),
          water: o.capacity, cooldown: 0, mode: "ready", target: null, path: [], reason: "waiting at station" });
      }
    }
    return sim;
  }

  function ignite(sim, i) {
    if (sim.state[i] !== FUEL) return;
    sim.state[i] = BURNING;
    sim.ever[i] = 1;
    const a = assetInfo(sim.data).of[i];
    if (a >= 0) sim.assetHit[a] = 1;
    sim.timer[i] = sim.data.spreadModel ? sim.data.spreadModel.burnSteps        // calibrated on CAL01: 60 min
                 : 2 + Math.round(4 * sim.data.fuelLoad[i]);   // burns 20-60 minutes
  }

  function weather(sim) {
    const w = sim.data.weather, s = Math.min(sim.step, w.wind_speed.length - 1);
    const now = { speed: w.wind_speed[s], dir: w.wind_direction[s], hum: w.humidity[s], temp: w.temperature[s],
                  mf: w.moisture_factor ? w.moisture_factor[s] : 1 };
    if (sim.windOverride) { now.speed = sim.windOverride.speed; now.dir = sim.windOverride.dir; }
    return now;
  }

  // probability that burning cell i ignites neighbour j this step
  function spreadProb(sim, i, j, dx, dy, w) {
    const d = sim.data;
    if (sim.state[j] !== FUEL) return 0;
    const dist = (dx && dy) ? 141.4 : 100;
    if (d.spreadModel) {
      // official data: logistic regression learned from 12,120 real spread transitions
      const M = d.spreadModel, k = M.w;
      const slopeDeg = Math.atan((d.elevation[j] - d.elevation[i]) / dist) * 180 / Math.PI;
      const to = (w.dir + 180) * Math.PI / 180;
      const toward = w.speed * (dx * Math.sin(to) + dy * -Math.cos(to)) / Math.hypot(dx, dy);   // north = -y on screen
      const z = M.b + M.offset + Math.log(sim.o.baseSpread / 0.6) * 2 + k.fuel * d.fuelLoad[j] + k.moisture * d.moisture[j]
              + k.slope * slopeDeg + k.wind * toward + k.distance * dist;
      return 1 / (1 + Math.exp(-z));
    }
    const angle = Math.atan((d.elevation[j] - d.elevation[i]) / dist) * 180 / Math.PI;
    const slopeF = Math.exp(0.069 * angle);
    // wind blows FROM w.dir, so fire is pushed towards w.dir + 180
    const to = (w.dir + 180) * Math.PI / 180;
    const wx = Math.sin(to), wy = -Math.cos(to);                 // north = -y on screen
    const cos = (dx * wx + dy * wy) / Math.hypot(dx, dy);
    const windF = Math.exp(0.045 * w.speed) * Math.exp(0.131 * w.speed * (cos - 1));
    const fuelF = d.fuelLoad[j] * (0.4 + 0.6 * d.vegetation[j]);
    const dryF = Math.pow(1 - d.moisture[j] * (w.mf ?? 1), 2) * Math.max(0.05, 1 + (30 - w.hum) / 60) * (1 + (w.temp - 30) / 50);
    const riskF = 0.7 + 0.6 * d.risk[j];
    const diag = (dx && dy) ? 0.83 : 1;
    return Math.max(0, Math.min(0.95, sim.o.baseSpread * fuelF * dryF * slopeF * windF * riskF * diag));
  }

  // ---------- strategies ----------
  function burningCells(sim) {
    const out = [];
    for (let i = 0; i < sim.state.length; i++) if (sim.state[i] === BURNING) out.push(i);
    return out;
  }

  // value of acting on each cell (used by the optimised strategy)
  function cellValues(sim, w) {
    const N = sim.N, val = new Map();
    const prot = sim.o.protectAssets ? assetInfo(sim.data).protect : null;
    for (const i of burningCells(sim)) {
      const x = i % N, y = (i / N) | 0;
      let potential = 0;
      for (const [dx, dy] of NB) {
        const nx = x + dx, ny = y + dy;
        if (nx < 0 || ny < 0 || nx >= N || ny >= N) continue;
        const j = ny * N + nx, p = spreadProb(sim, i, j, dx, dy, w);
        if (p <= 0) continue;
        const wj = prot ? prot[j] : 1;
        potential += p * (1 + sim.data.risk[j]) * wj;
        // threatened fuel cell: worth wetting as a firebreak (scaled lower than putting fire out)
        const prev = val.get(j) || 0;
        val.set(j, 1 - (1 - prev) * (1 - Math.min(0.95, p * sim.o.firebreakWeight * (0.5 + sim.data.risk[j]) * wj)));
      }
      // fires that will keep burning longer and spread more are more urgent
      val.set(i, potential * (0.6 + 0.4 * sim.timer[i] / 6) + 0.05);
    }
    return val;
  }

  function cloneSim(sim, opts) {
    const c = Object.assign({}, sim, {
      o: Object.assign({}, sim.o, opts), state: sim.state.slice(), timer: sim.timer.slice(), ever: sim.ever.slice(),
      assetHit: sim.assetHit.slice(), units: sim.units.map(u => Object.assign({}, u)), embers: [], log: [] });
    return c;
  }

  // Look-ahead (model-predictive) choice: simulate "AI plan" and "nearest fire" forward with
  // DIFFERENT random luck from the real fire (so no peeking at the future); keep the plan that burns less.
  function lookaheadPolicy(sim) {
    const o = sim.o, res = {};
    for (const pol of ["optimised", "baseline"]) {
      let tot = 0;
      for (let r = 0; r < o.lookaheadRuns; r++) {
        const c = cloneSim(sim, { strategy: pol, lookahead: 0, seed: o.seed * 7919 + sim.step * 131 + r + 1 });
        for (let s = 0; s < o.lookaheadSteps && !c.contained; s++) step(c);
        let burned = 0, burning = 0;
        for (let i = 0; i < c.ever.length; i++) { burned += c.ever[i]; burning += c.state[i] === BURNING; }
        tot += burned + 2 * burning;
      }
      res[pol] = tot / o.lookaheadRuns;
    }
    sim._policy = res.baseline < res.optimised ? "baseline" : "optimised";
    sim._policyWhy = `look-ahead ${o.lookaheadSteps * 10} min: AI plan ~${Math.round(res.optimised)} ha vs nearest-fire ~${Math.round(res.baseline)} ha`;
  }

  function chooseTargets(sim, w) {
    const N = sim.N, ready = sim.units.filter(u => u.mode === "ready" && u.water > 0);
    if (!ready.length) return;
    const nFires = burningCells(sim).length;
    if (sim.o.strategy === "optimised" && sim.o.lookahead > 0) {
      if (sim._policy == null || sim.t % sim.o.lookahead === 0) lookaheadPolicy(sim);
    }
    const usingNearest = sim.o.strategy === "optimised" && sim._policy === "baseline";
    // "initial attack": while the fire is still small, the optimised strategy also rushes
    // every truck straight at the flames (like real crews); smart planning starts once it grows
    const initialAttack = sim.o.strategy === "optimised" && nFires > 0 && nFires <= sim.o.initialAttack;
    if (sim.o.strategy === "baseline" || initialAttack || usingNearest) {
      // baseline: every unit drives to its nearest fire, no teamwork
      const fires = burningCells(sim);
      for (const u of ready) {
        let best = null, bd = 1e9;
        for (const i of fires) {
          const d = cheb(u.x, u.y, i % N, (i / N) | 0);
          if (d < bd) { bd = d; best = i; }
        }
        u.target = best;
        u.reason = best == null ? "no fire to attack" : (usingNearest ? `${sim._policyWhy} → nearest flames, ${bd} cells away`
          : initialAttack ? `initial attack: fire still small (${nFires} cells), rush to nearest flames, ${bd} cells away` : `nearest fire, ${bd} cells away`);
      }
      return;
    }
    // optimised: score = value / travel time, give each unit a different area
    const vals = [...cellValues(sim, w).entries()].sort((a, b) => b[1] - a[1]).slice(0, 400);
    const taken = new Set();
    const pairs = [];
    for (const u of ready) for (const [c, v] of vals) {
      const travel = Math.ceil(cheb(u.x, u.y, c % N, (c / N) | 0) / (u.speed || sim.o.speed));
      // stick with the current job unless something clearly better appears (stops zig-zagging)
      const keep = u.target != null && cheb(c % N, (c / N) | 0, u.target % N, (u.target / N) | 0) <= 2 ? sim.o.commitment : 1;
      pairs.push([keep * v / Math.pow(1 + travel, sim.o.travelPenalty), u, c]);
    }
    pairs.sort((a, b) => b[0] - a[0]);
    const assigned = new Set();
    for (const [, u, c] of pairs) {
      if (assigned.has(u.id) || taken.has(c)) continue;
      u.target = c; assigned.add(u.id);
      u.reason = (sim._policyWhy ? sim._policyWhy + " → " : "") + explain(sim, c, w);
      const cx = c % N, cy = (c / N) | 0;
      for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) taken.add((cy + dy) * N + cx + dx);
      if (assigned.size === ready.length) break;
    }
    // spare trucks (fire still small): send them to the best remaining spot anyway,
    // so nobody waits at the station while the fire grows
    const used = new Set([...ready].filter(u => assigned.has(u.id)).map(u => u.target));
    for (const [, u, c] of pairs) {
      if (assigned.has(u.id) || used.has(c)) continue;
      u.target = c; assigned.add(u.id); used.add(c);
      u.reason = "support: " + explain(sim, c, w);
    }
    for (const u of ready) if (!assigned.has(u.id)) { u.target = null; u.reason = "standing by"; }
  }

  // Plain-English reason for an optimised decision (explainable AI)
  function explain(sim, c, w) {
    const N = sim.N, d = sim.data, x = c % N, y = (c / N) | 0, burning = sim.state[c] === BURNING;
    const to = (w.dir + 180) * Math.PI / 180, wx = Math.sin(to), wy = -Math.cos(to);
    let bestP = 0, down = false, up = false;
    for (const [dx, dy] of NB) {
      const nx = x + dx, ny = y + dy;
      if (nx < 0 || ny < 0 || nx >= N || ny >= N) continue;
      const j = ny * N + nx;
      // burning target: look at where it would spread; firebreak: look at the fire coming in
      const from = burning ? c : j, into = burning ? j : c, sx = burning ? dx : -dx, sy = burning ? dy : -dy;
      if (sim.state[from] !== BURNING) continue;
      const p = spreadProb(sim, from, into, sx, sy, w);
      if (p > bestP) {
        bestP = p;
        down = (sx * wx + sy * wy) / Math.hypot(sx, sy) > 0.5;
        up = d.elevation[into] - d.elevation[from] > 3;
      }
    }
    const why = [];
    if (down) why.push("wind is pushing it this way");
    if (up) why.push("it would run uphill");
    if (d.risk[c] > 0.75) why.push(`high ML risk (${Math.round(d.risk[c] * 100)}%)`);
    const info = assetInfo(d);
    let near = null, nd = 1e9;
    info.assets.forEach(a => { for (const k of a.cells) { const dd = cheb(x, y, k % N, (k / N) | 0); if (dd < nd) { nd = dd; near = a; } } });
    if (near && nd <= 6) why.push(`protects ${near.name} (${nd * 100} m away)`);
    const act = burning ? "put out fire" : "wet a firebreak";
    return `${act} · ${Math.round(bestP * 100)}% chance to spread in 10 min` + (why.length ? ` · ${why.join(", ")}` : "");
  }

  // move up to `speed` cells; steep ground and rivers cost more movement
  function moveTowards(sim, u, tx, ty) {
    const d = sim.data, N = sim.N;
    const speed = u.speed || sim.o.speed;
    let budget = speed;
    while (budget > 0 && (u.x !== tx || u.y !== ty)) {
      const nx = u.x + Math.sign(tx - u.x), ny = u.y + Math.sign(ty - u.y), j = ny * N + nx;
      const cost = 1 + d.slope[j] / 20 + (d.water[j] ? 2 : 0) + (sim.state[j] === BURNING ? 1 : 0);
      if (cost > budget && budget < speed) break;
      budget -= cost;
      sim.distance += (nx !== u.x && ny !== u.y) ? 1.414 : 1;
      u.x = nx; u.y = ny;
    }
  }

  function act(sim, u, w, vals) {
    const N = sim.N, cand = [];
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      const x = u.x + dx, y = u.y + dy;
      if (x < 0 || y < 0 || x >= N || y >= N) continue;
      const j = y * N + x;
      if (sim.state[j] === BURNING) cand.push([j, vals ? (vals.get(j) || 0) + 1 : 1]);
      else if (vals && sim.state[j] === FUEL && (vals.get(j) || 0) > sim.o.firebreakMin) cand.push([j, vals.get(j)]);
    }
    if (!cand.length) return false;
    cand.sort((a, b) => b[1] - a[1]);
    const treat = cand.slice(0, u.cap ? Math.min(sim.o.reach, u.water) : sim.o.reach);
    for (const [j] of treat) sim.state[j] = SAFE;
    const used = u.cap ? treat.length : 1;                 // official units: capacity counts cells treated
    u.water -= used; sim.water += used; sim.actions++;
    u.cooldown = u.cooldownSteps || sim.o.actionCooldown;
    return true;
  }

  function updateUnits(sim, w) {
    const N = sim.N, o = sim.o;
    for (const u of sim.units) {
      if (u.cooldown > 0) { u.cooldown--; continue; }
      if (u.mode === "refilling") { u.mode = "ready"; u.water = u.cap || o.capacity; u.reason = "refilled, ready"; continue; }
      if (u.water <= 0) u.mode = "returning";
      if (u.mode === "returning") {
        u.reason = "out of water, driving back to refill";
        const hb = u.home || o.base;
        moveTowards(sim, u, hb[0], hb[1]);
        if (cheb(u.x, u.y, hb[0], hb[1]) <= 1) { u.mode = "refilling"; u.cooldown = o.refillSteps - 1; u.reason = "refilling water at base"; }
      }
    }
    if (sim.contained) return;
    chooseTargets(sim, w);
    const vals = o.strategy === "optimised" ? cellValues(sim, w) : null;
    for (const u of sim.units) {
      if (u.mode !== "ready" || u.cooldown > 0 || u.target == null) continue;
      const tx = u.target % N, ty = (u.target / N) | 0;
      if (cheb(u.x, u.y, tx, ty) > 1) moveTowards(sim, u, tx, ty);
      if (cheb(u.x, u.y, tx, ty) <= 1) act(sim, u, w, vals);
    }
  }

  // ---------- one 10-minute step ----------
  function step(sim) {
    if (sim.t >= sim.o.maxSteps) return sim;
    const N = sim.N, w = weather(sim);
    if (!sim.contained) {
      const newly = [], embers = [];
      for (const i of burningCells(sim)) {
        const x = i % N, y = (i / N) | 0;
        for (let k = 0; k < 8; k++) {
          const [dx, dy] = NB[k], nx = x + dx, ny = y + dy;
          if (nx < 0 || ny < 0 || nx >= N || ny >= N) continue;
          const j = ny * N + nx, p = spreadProb(sim, i, j, dx, dy, w);
          if (p > 0 && rand(sim.o.seed, sim.step, i, j) < p) newly.push(j);
        }
        // flying embers: in strong wind a burning cell can throw sparks 2-5 cells downwind
        if (sim.o.spotting && w.speed > 4) {
          const pS = 0.012 * Math.pow(w.speed / 8, 2) * sim.data.fuelLoad[i];
          if (rand(sim.o.seed, sim.step, i, 77777) < pS) {
            const dist = 2 + Math.floor(rand(sim.o.seed, sim.step, i, 88888) * 4);
            const ang = (w.dir + 180) * Math.PI / 180 + (rand(sim.o.seed, sim.step, i, 99999) - 0.5) * 0.7;
            const tx = x + Math.round(Math.sin(ang) * dist), ty = y + Math.round(-Math.cos(ang) * dist);
            if (tx >= 0 && ty >= 0 && tx < N && ty < N) {
              const j = ty * N + tx;
              if (sim.state[j] === FUEL && rand(sim.o.seed, sim.step, j, 66666) < (1 - sim.data.moisture[j] * (w.mf ?? 1)) * sim.data.fuelLoad[j]) {
                newly.push(j); embers.push([i, j]);
              }
            }
          }
        }
        if (--sim.timer[i] === 0) sim.state[i] = BURNT;
      }
      for (const j of newly) ignite(sim, j);
      sim.embers = embers;
    }
    updateUnits(sim, w);
    sim.step++; sim.t++;
    const front = burningCells(sim).length;
    sim.peakFront = Math.max(sim.peakFront, front);
    if (!sim.contained && front === 0) { sim.contained = true; sim.containStep = sim.t; }
    return sim;
  }

  function run(data, options) {
    const sim = create(data, options);
    while (sim.t < sim.o.maxSteps && !sim.contained) step(sim);
    return sim;
  }

  function metrics(sim) {
    let burned = 0, burning = 0;
    for (let i = 0; i < sim.ever.length; i++) { burned += sim.ever[i]; burning += sim.state[i] === BURNING; }
    return {
      burnedHa: burned,                                         // 1 cell = 100 m x 100 m = 1 ha
      burningNow: burning,
      contained: sim.contained,
      containMin: sim.contained ? sim.containStep * 10 : null,
      elapsedMin: sim.t * 10,
      waterLoads: sim.water,
      travelKm: Math.round(sim.distance * 100) / 1000,
      peakFront: sim.peakFront,
      assetsLost: sim.assetHit.reduce((a, b) => a + b, 0),
      builtBurnedHa: (() => { const of = assetInfo(sim.data).of; let c = 0; for (let i = 0; i < of.length; i++) if (of[i] >= 0 && sim.ever[i]) c++; return c; })(),
      assetsTotal: sim.assetHit.length,
    };
  }

  // Monte-Carlo forecast: chance each cell is burning/burnt in `steps` steps if nobody acts
  function forecast(sim, steps, runs) {
    const n = sim.state.length, prob = new Float32Array(n);
    for (let r = 0; r < runs; r++) {
      const c = create(sim.data, Object.assign({}, sim.o, { units: 0, ignition: [], seed: 1000 + r, startStep: sim.step }));
      c.state.set(sim.state); c.timer.set(sim.timer); c.windOverride = sim.windOverride;
      for (let s = 0; s < steps; s++) step(c);
      for (let i = 0; i < n; i++) if (c.state[i] === BURNING || (c.state[i] === BURNT && sim.state[i] !== BURNT)) prob[i] += 1 / runs;
    }
    return prob;
  }


  // ---------- early warning: when will the fire reach each village? ----------
  // Fastest-path search (Dijkstra) from the fire, where crossing a cell costs ~1/p steps.
  const ETA_CALIBRATION = 0.25;
  function assetETA(sim) {
    const N = sim.N, n = N * N, w = weather(sim), dist = new Float32Array(n).fill(Infinity);
    const heap = [];
    const push = (d, i) => { heap.push([d, i]); let k = heap.length - 1; while (k) { const p = (k - 1) >> 1; if (heap[p][0] <= heap[k][0]) break; [heap[p], heap[k]] = [heap[k], heap[p]]; k = p; } };
    const pop = () => { const top = heap[0], last = heap.pop(); if (heap.length) { heap[0] = last; let k = 0; for (;;) { const l = 2 * k + 1, r = l + 1; let m = k; if (l < heap.length && heap[l][0] < heap[m][0]) m = l; if (r < heap.length && heap[r][0] < heap[m][0]) m = r; if (m === k) break; [heap[m], heap[k]] = [heap[k], heap[m]]; k = m; } } return top; };
    for (const i of burningCells(sim)) { dist[i] = 0; push(0, i); }
    while (heap.length) {
      const [d, i] = pop();
      if (d > dist[i] || d > 144) continue;
      const x = i % N, y = (i / N) | 0;
      for (const [dx, dy] of NB) {
        const nx = x + dx, ny = y + dy;
        if (nx < 0 || ny < 0 || nx >= N || ny >= N) continue;
        const j = ny * N + nx;
        if (sim.state[j] !== FUEL) continue;
        const p = spreadProb(sim, i, j, dx, dy, w);
        if (p <= 0.005) continue;
        const nd = d + 1 / p;
        if (nd < dist[j]) { dist[j] = nd; push(nd, j); }
      }
    }
    return assetInfo(sim.data).assets.map((a, k) => {
      let best = Infinity;
      for (const c of a.cells) best = Math.min(best, dist[c]);
      // x calibration factor: measured on 80 fires by scripts/check_eta.js for the loaded map
      // (fire reaches a place from several sides at once, so it arrives faster than the single fastest path)
      return { name: a.name, type: a.type, burned: !!sim.assetHit[k],
               etaMin: isFinite(best) ? Math.round(best * 10 * (sim.data.etaCalibration || ETA_CALIBRATION) / 10) * 10 : null };
    });
  }

  // AI fire-station placement: the land cell with the lowest risk-weighted travel distance
  // to every cell (high-risk areas and places near villages count more).
  function bestStation(data) {
    if (data._bestStation) return data._bestStation;
    const N = data.N, n = N * N, prot = assetInfo(data).protect, wgt = new Float32Array(n);
    for (let i = 0; i < n; i++) wgt[i] = data.water[i] ? 0 : data.risk[i] * data.risk[i] * (1 + 0.15 * (prot[i] - 1));
    let best = null, bs = Infinity;
    for (let c = 0; c < n; c++) {
      const cx = c % N, cy = (c / N) | 0;
      if (data.water[c] || cx > N - 2 || cy < 1 || data.slope[c] > 12) continue;
      let sc = 0;
      for (let i = 0; i < n; i++) if (wgt[i]) sc += wgt[i] * cheb(cx, cy, i % N, (i / N) | 0);
      if (sc < bs) { bs = sc; best = [cx, cy]; }
    }
    return (data._bestStation = best);
  }

  // AI staging for several units: greedy p-median (each new point cuts the risk-weighted distance most)
  function bestStations(data, k) {
    const key = "_bestStations" + k;
    if (data[key]) return data[key];
    const N = data.N, n = N * N, wgt = [], cells = [];
    for (let i = 0; i < n; i++) if (!data.water[i]) { const r = data.risk[i]; if (r > 0) { wgt.push(r * r); cells.push(i); } }
    let cur = new Float32Array(cells.length).fill(64);
    const chosen = [];
    const cand = []; for (let c = 0; c < n; c++) if (!data.water[c] && (c % 2 === 0) && (((c / N) | 0) % 2 === 0)) cand.push(c);
    for (let s = 0; s < k; s++) {
      let best = -1, bs = Infinity;
      for (const c of cand) {
        const cx = c % N, cy = (c / N) | 0; let sc = 0;
        for (let q = 0; q < cells.length; q++) { const d = cheb(cx, cy, cells[q] % N, (cells[q] / N) | 0); sc += wgt[q] * Math.min(cur[q], d); }
        if (sc < bs) { bs = sc; best = c; }
      }
      chosen.push([best % N, (best / N) | 0]);
      for (let q = 0; q < cells.length; q++) cur[q] = Math.min(cur[q], cheb(best % N, (best / N) | 0, cells[q] % N, (cells[q] / N) | 0));
    }
    return (data[key] = chosen);
  }

  // ---------- ML spread model support ----------
  // Features for an unburnt cell next to the fire. Same list and order as train_spread_model.py.
  const SPREAD_FEATURES = ["n_burning", "max_wind_align", "mean_upslope", "wind_speed", "humidity",
    "temperature", "vegetation", "moisture", "fuel_load", "risk", "slope"];

  function cellFeatures(sim, j, w) {
    const N = sim.N, d = sim.data, x = j % N, y = (j / N) | 0;
    const to = (w.dir + 180) * Math.PI / 180, wx = Math.sin(to), wy = -Math.cos(to);
    let n = 0, align = -1, up = 0;
    for (const [dx, dy] of NB) {
      const sx = x - dx, sy = y - dy;                  // a burning neighbour at (sx, sy) spreads by (dx, dy)
      if (sx < 0 || sy < 0 || sx >= N || sy >= N) continue;
      const i = sy * N + sx;
      if (sim.state[i] !== BURNING) continue;
      n++;
      align = Math.max(align, (dx * wx + dy * wy) / Math.hypot(dx, dy));
      up += Math.atan((d.elevation[j] - d.elevation[i]) / ((dx && dy) ? 141.4 : 100)) * 180 / Math.PI;
    }
    if (!n) return null;
    return [n, align, up / n, w.speed, w.hum, w.temp, d.vegetation[j], d.moisture[j], d.fuelLoad[j], d.risk[j], d.slope[j]];
  }

  // unburnt cells touching the fire
  function frontCells(sim) {
    const N = sim.N, seen = new Set();
    for (const i of burningCells(sim)) {
      const x = i % N, y = (i / N) | 0;
      for (const [dx, dy] of NB) {
        const nx = x + dx, ny = y + dy;
        if (nx < 0 || ny < 0 || nx >= N || ny >= N) continue;
        const j = ny * N + nx;
        if (sim.state[j] === FUEL) seen.add(j);
      }
    }
    return [...seen];
  }

  // Forecast with the ML model: chance each cell is on fire within `steps` steps (no firefighting)
  function mlForecast(sim, model, steps, runs) {
    const n = sim.state.length, prob = new Float32Array(n);
    for (let r = 0; r < runs; r++) {
      const c = create(sim.data, Object.assign({}, sim.o, { units: 0, ignition: [], startStep: sim.step }));
      c.state.set(sim.state); c.timer.set(sim.timer); c.windOverride = sim.windOverride;
      for (let s = 0; s < steps; s++) {
        const w = weather(c), newly = [];
        for (const j of frontCells(c)) {
          const f = cellFeatures(c, j, w);
          if (f && rand(2000 + r, c.step, j, 0) < model.predict(f)) newly.push(j);
        }
        for (const i of burningCells(c)) if (--c.timer[i] === 0) c.state[i] = BURNT;
        for (const j of newly) ignite(c, j);
        c.step++; c.t++;
      }
      for (let i = 0; i < n; i++) if (c.ever[i] && !sim.ever[i]) prob[i] += 1 / runs;
    }
    return prob;
  }

  const api = { create, step, run, metrics, forecast, mlForecast, cellFeatures, frontCells, weather, spreadProb,
    assetETA, bestStation, bestStations, assetInfo, explain,
    SPREAD_FEATURES, DEFAULTS, FUEL, BURNING, BURNT, SAFE };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.FireSim = api;
})(this);
