/*
 * evaluate.js — Step 7: baseline vs optimised under IDENTICAL starting conditions.
 * Uses 30 new fires (different from the ones tune.js used), same seed for both strategies.
 * Run: node evaluate.js     Output: output/evaluation.csv and output/evaluation.md
 */
const fs = require("fs");
const S = require("./viewer/sim.js"), D = require("./viewer/data.js");
const SCENARIO = process.env.SCENARIO || "dry";
if (D.scenarios && D.scenarios[SCENARIO]) D.weather = D.scenarios[SCENARIO].weather;   // real map: dry-season stress test by default
const N = 64;
const cand = [];
for (let i = 0; i < N * N; i++) if (!D.water[i] && D.risk[i] > 0.5) cand.push(i);
const scenarios = [];   // fires start in cells with risk > 0.5
for (let k = 0; k < 30; k++) {
  const i = cand[(k * 1543 + 311) % cand.length];
  scenarios.push({ id: k + 1, ignition: [[i % N, (i / N) | 0]], seed: 500 + k, baseSpread: k % 2 ? 0.65 : 0.5 });
}
const station = S.bestStation(D);
const strategies = { "No action": { units: 0, strategy: "baseline" }, Baseline: { strategy: "baseline" }, Optimised: { strategy: "optimised" },
  "Optimised + AI station": D.core ? { strategy: "optimised", aiStaging: true } : { strategy: "optimised", base: station } };
const rows = [], sums = {};
for (const sc of scenarios) for (const [name, opt] of Object.entries(strategies)) {
  const m = S.metrics(S.run(D, Object.assign({}, sc, opt)));
  const r = { scenario: sc.id, x: sc.ignition[0][0], y: sc.ignition[0][1], strategy: name,
    burned_ha: m.burnedHa, contained: m.contained, contain_min: m.containMin ?? 1440,
    water_loads: m.waterLoads, travel_km: m.travelKm, places_hit: m.assetsLost };
  rows.push(r);
  const s = (sums[name] = sums[name] || { burned_ha: 0, contain_min: 0, water_loads: 0, travel_km: 0, contained: 0, places_hit: 0 });
  for (const k of Object.keys(s)) s[k] += Number(r[k]);
}
fs.mkdirSync("output", { recursive: true });
fs.writeFileSync("output/evaluation.csv", Object.keys(rows[0]).join(",") + "\n" + rows.map(r => Object.values(r).join(",")).join("\n") + "\n");

const n = scenarios.length, avg = k => Object.fromEntries(Object.entries(sums).map(([s, v]) => [s, v[k] / n]));
const metrics = [["Burned area (ha)", "burned_ha", 0], ["Containment time (min)", "contain_min", 0],
  ["Water loads used", "water_loads", 1], ["Unit travel (km)", "travel_km", 1], ["Places reached by fire (per fire)", "places_hit", 2],
  ["Fire out within 24 h (%)", "contained", 0]];
let md = `# Baseline vs Optimised — ${n} scenarios, identical starting conditions\n\n`;
md += "| Metric | No action | Baseline | Optimised | Improvement | Optimised + AI station | Improvement |\n|---|---|---|---|---|---|---|\n";
for (const [label, key, dp] of metrics) {
  const a = avg(key), mult = key === "contained" ? 100 : 1;
  const b = a.Baseline * mult, o = a.Optimised * mult, st = a["Optimised + AI station"] * mult;
  const imp = v => key === "contained" ? `${(v - b) >= 0 ? "+" : ""}${(v - b).toFixed(0)} pts` : b ? `${((b - v) / b * 100).toFixed(1)}% lower` : "—";
  md += `| ${label} | ${(a["No action"] * mult).toFixed(dp)} | ${b.toFixed(dp)} | ${o.toFixed(dp)} | ${imp(o)} | ${st.toFixed(dp)} | ${imp(st)} |\n`;
}
const wins = scenarios.filter(sc => {
  const b = rows.find(r => r.scenario === sc.id && r.strategy === "Baseline"), o = rows.find(r => r.scenario === sc.id && r.strategy === "Optimised");
  return o.burned_ha < b.burned_ha; }).length;
md += `\nOptimised burned less area than baseline in **${wins} of ${n}** scenarios.\n`;
const defBase = D.defaultBase || S.DEFAULTS.base;
md += D.core ? `\nOfficial core data: 6 official units (resources.csv); "AI station" = AI staging points for the 6 units (${JSON.stringify(S.bestStations(D, 6))}) instead of the official start cells. ` : "";
md += D.core ? `Weather: official hourly station data. Flying embers off (not in the official spread records). `
  : `\nWeather: ${D.scenarios && D.scenarios[SCENARIO] ? D.scenarios[SCENARIO].label : "practice day"}. AI-placed station: cell (${station[0]}, ${station[1]}); default station: (${defBase[0]}, ${defBase[1]})${D.defaultBase ? " (assumed at the town centre)" : ""}. Flying embers on. `;
md += "Fires not contained within 24 h are counted as 1440 min. 1 cell = 1 ha.\n";
fs.writeFileSync("output/evaluation.md", md);
console.log(md);
