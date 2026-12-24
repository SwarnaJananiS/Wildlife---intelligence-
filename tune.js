// tune.js — tries settings for the optimised strategy (run: node tune.js)
const S = require('./viewer/sim.js'), D = require('./viewer/data.js');
const SCENARIO = process.env.SCENARIO || "dry";
if (D.scenarios && D.scenarios[SCENARIO]) D.weather = D.scenarios[SCENARIO].weather;   // real map: dry-season stress test by default
const N = 64, cand = [];
for (let i = 0; i < N * N; i++) if (!D.water[i] && D.risk[i] > 0.5) cand.push(i);
const pts = []; for (let k = 0; k < 16; k++) { const i = cand[(k * 977) % cand.length]; pts.push([i % N, (i / N) | 0]); }
function score(extra) { let b = 0, t = 0;
  for (const p of pts) for (const sp of [0.5, 0.65]) { const m = S.metrics(S.run(D, Object.assign({ ignition: [p], baseSpread: sp, seed: p[0] * 7 + p[1] }, extra))); b += m.burnedHa; t += m.containMin || 1440; }
  return [b / pts.length / 2, t / pts.length / 2]; }
console.log('baseline', score({ strategy: 'baseline' }).map(Math.round));
for (const fw of [0, 0.3, 0.6]) for (const tp of [0.5, 1, 1.5, 2]) for (const fm of [0.15, 0.4])
  console.log(`fw=${fw} tp=${tp} fm=${fm}`, score({ strategy: 'optimised', firebreakWeight: fw, travelPenalty: tp, firebreakMin: fm }).map(Math.round));
