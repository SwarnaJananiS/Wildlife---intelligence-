/*
 * forecast_eval.js — how accurate is the ML 1-hour spread forecast?
 * For 30 new fires: let each burn for 2 hours, forecast the next hour, then compare with
 * what really happened. Compared against a simple guess: "the fire grows 2 cells in every direction".
 * Run: node forecast_eval.js   Output: output/forecast_evaluation.md
 */
const fs = require("fs");
const S = require("./viewer/sim.js"), D = require("./viewer/data.js"), M = require("./viewer/spread_model.js");
const SCENARIO = process.env.SCENARIO || "dry";
if (D.scenarios && D.scenarios[SCENARIO]) D.weather = D.scenarios[SCENARIO].weather;   // real map: dry-season stress test by default
const N = 64, land = [];
for (let i = 0; i < N * N; i++) if (!D.water[i] && D.risk[i] > 0.4) land.push(i);

function auc(scores, labels) {
  const idx = scores.map((s, k) => k).sort((a, b) => scores[a] - scores[b]);
  let rank = 0, pos = 0, sum = 0;
  for (let k = 0; k < idx.length; k++) { rank = k + 1; if (labels[idx[k]]) { pos++; sum += rank; } }
  const neg = idx.length - pos;
  return pos && neg ? (sum - pos * (pos + 1) / 2) / (pos * neg) : NaN;
}
const tot = { ml: { auc: 0, iou: 0 }, ring: { auc: 0, iou: 0 } };
let used = 0;
for (let k = 0; k < 30; k++) {
  const c = land[(k * 2311 + 97) % land.length];
  const sim = S.create(D, { units: 0, ignition: [[c % N, (c / N) | 0]], seed: 7000 + k });
  for (let t = 0; t < 12; t++) S.step(sim);                     // burn for 2 hours
  if (!S.frontCells(sim).length) continue;
  const before = sim.ever.slice();
  const ml = D.core ? S.forecast(sim, 6, 30) : S.mlForecast(sim, M, 6, 30);   // forecast next hour (official data: real-data spread model)
  for (let t = 0; t < 6; t++) S.step(sim);                      // what really happens
  // simple guess: every unburnt land cell within 2 cells of the fire
  const ring = new Float32Array(N * N);
  for (let i = 0; i < N * N; i++) if (before[i]) for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) {
    const x = i % N + dx, y = ((i / N) | 0) + dy;
    if (x >= 0 && y >= 0 && x < N && y < N && !before[y * N + x] && !D.water[y * N + x]) ring[y * N + x] = 1;
  }
  // score only cells near the fire (within 8 cells), not already burnt
  const sc = { ml: [], ring: [] }, lab = [];
  for (let i = 0; i < N * N; i++) {
    if (before[i] || D.water[i]) continue;
    let near = false;
    for (let j = 0; j < N * N && !near; j++) if (before[j] && Math.max(Math.abs(j % N - i % N), Math.abs(((j / N) | 0) - ((i / N) | 0))) <= 8) near = true;
    if (!near) continue;
    sc.ml.push(ml[i]); sc.ring.push(ring[i]); lab.push(sim.ever[i] ? 1 : 0);
  }
  if (!lab.some(v => v)) continue;
  used++;
  for (const m of ["ml", "ring"]) {
    let inter = 0, uni = 0;
    for (let q = 0; q < lab.length; q++) { const p = sc[m][q] >= 0.5; inter += p && lab[q]; uni += p || lab[q]; }
    tot[m].auc += auc(sc[m], lab); tot[m].iou += uni ? inter / uni : 1;
  }
}
const f = v => (v / used).toFixed(3);
const md = `# 1-hour spread forecast accuracy (${used} unseen fires)\n\n| Method | ROC-AUC | IoU (overlap with real burned area) |\n|---|---|---|\n` +
  `| Simple guess (grow 2 cells all around) | ${f(tot.ring.auc)} | ${f(tot.ring.iou)} |\n| **${D.core ? "Real-data spread model (logistic regression), run forward" : "ML spread model (Gradient Boosting)"}** | **${f(tot.ml.auc)}** | **${f(tot.ml.iou)}** |\n\n` +
  `IoU = cells predicted AND burned ÷ cells predicted OR burned (1.0 = perfect).\n`;
fs.writeFileSync("output/forecast_evaluation.md", md);
console.log(md);
