/*
 * spread_data.js — makes training data for the ML spread model.
 * Runs 160 fires with different start points and winds (no firefighters). Before every
 * 10-minute step it records each unburnt cell touching the fire (its features), and after
 * the step whether that cell caught fire (label 1) or not (0).
 * When official historical spread data is available, build the same table from it instead.
 * Run: node spread_data.js   Output: data/clean/spread_training.csv
 */
const fs = require("fs");
const S = require("./viewer/sim.js"), D = require("./viewer/data.js");
const N = 64, rows = [];
let r = 12345;
const rnd = () => ((r = (r * 1103515245 + 12345) % 2147483648) / 2147483648);
const land = []; for (let i = 0; i < N * N; i++) if (!D.water[i]) land.push(i);

for (let run = 0; run < 160; run++) {
  const c = land[Math.floor(rnd() * land.length)];
  if (D.scenarios && D.scenarios.dry) D.weather = D.scenarios[run % 4 === 0 ? "observed" : "dry"].weather;   // mostly the dry-season test, some humid days
  const sim = S.create(D, { units: 0, ignition: [[c % N, (c / N) | 0]], seed: 9000 + run, startStep: Math.floor(rnd() * 60) });
  if (run % 2) sim.windOverride = { speed: Math.round(rnd() * 16), dir: Math.round(rnd() * 72) * 5 };
  for (let t = 0; t < 36 && !sim.contained; t++) {
    const w = S.weather(sim), cand = [];
    for (const j of S.frontCells(sim)) cand.push([j, S.cellFeatures(sim, j, w)]);
    S.step(sim);
    for (const [j, f] of cand) if (rnd() < 0.5) rows.push([run, ...f.map(v => +v.toFixed(4)), sim.state[j] === S.BURNING || sim.ever[j] ? 1 : 0]);
  }
}
fs.writeFileSync("data/clean/spread_training.csv",
  ["fire_id", ...S.SPREAD_FEATURES, "caught_fire"].join(",") + "\n" + rows.map(x => x.join(",")).join("\n") + "\n");
const pos = rows.filter(x => x[x.length - 1]).length;
console.log(`Spread training data: ${rows.length} rows from 160 fires, ${(pos / rows.length * 100).toFixed(1)}% caught fire`);
