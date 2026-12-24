// check_eta.js — calibrates and tests the early-warning time for the loaded map.
// 1) on 80 calibration fires: how much faster does fire really arrive than the fastest-path estimate?
// 2) saves that factor into viewer/data.js
// 3) tests it on 80 DIFFERENT fires. Run: node scripts/check_eta.js
const S = require("../viewer/sim.js"), D = require("../viewer/data.js"), N = 64;
if (D.scenarios && D.scenarios.dry) D.weather = D.scenarios.dry.weather;
const land = []; for (let i = 0; i < N * N; i++) if (!D.water[i] && D.fuelLoad[i] > 0.3) land.push(i);
function run(k0, k1) {
  const pairs = []; let soon = 0, warned = 0;
  for (let k = k0; k < k1; k++) {
    const c = land[(k * 2311 + 97) % land.length];
    const s = S.create(D, { units: 0, ignition: [[c % N, (c / N) | 0]], seed: 300 + k });
    for (let t = 0; t < 6; t++) S.step(s);
    const eta = S.assetETA(s), first = eta.map(() => null);
    for (let t = 6; t < 144 && !s.contained; t++) { S.step(s); s.assetHit.forEach((h, a) => { if (h && first[a] == null) first[a] = (t + 1 - 6) * 10; }); }
    eta.forEach((e, a) => {
      if (e.etaMin != null && first[a] != null && e.etaMin > 0) pairs.push([e.etaMin, first[a]]);
      if (first[a] != null && first[a] <= 60) { soon++; if (e.etaMin != null && e.etaMin <= 90) warned++; }
    });
  }
  return { pairs, soon, warned };
}
const fs = require("fs");
if (!(D.assets || []).length) {          // no places to protect on this map: nothing to calibrate
  fs.appendFileSync(__dirname + "/../viewer/data.js", `FIRE_DATA.etaCalibration = 0.25;\n`);
  console.log("ETA: no places to protect on this map, calibration skipped"); process.exit(0);
}
D.etaCalibration = 1;
const cal = run(0, 80).pairs.map(p => p[1] / p[0]).sort((a, b) => a - b);
// safety first: use the 25th percentile, so 3 out of 4 fires arrive no sooner than the warning says
const factor = +cal[Math.floor(cal.length * 0.25)].toFixed(3);
D.etaCalibration = factor;
fs.appendFileSync(__dirname + "/../viewer/data.js", `FIRE_DATA.etaCalibration = ${factor};   // from scripts/check_eta.js\n`);
console.log(`ETA calibration factor ${factor} (cautious 25th percentile of real/estimated arrival, ${cal.length} place-fire pairs)`);
const t = run(100, 180), err = t.pairs.map(p => Math.abs(p[0] - p[1]) / p[1]).sort((a, b) => a - b);
const early = t.pairs.filter(p => p[1] < p[0]).length;
console.log(`test fires: median timing error ${Math.round(err[err.length >> 1] * 100)}%, fire arrived EARLIER than warned in ${early} of ${t.pairs.length} cases; ` +
  `places reached within 1 h: ${t.soon}, of which warned (ETA <= 90 min): ${t.warned}`);
const check = { factor, median_error: +(err[err.length >> 1]).toFixed(3), arrived_earlier_than_warned: early, cases: t.pairs.length, reached_within_1h: t.soon, warned_in_time: t.warned };
fs.appendFileSync(__dirname + "/../viewer/data.js", `FIRE_DATA.etaCheck = ${JSON.stringify(check)};\n`);
fs.writeFileSync(__dirname + "/../output/eta_check.json", JSON.stringify({ factor, median_error: +(err[err.length >> 1]).toFixed(3), arrived_earlier_than_warned: early, cases: t.pairs.length, reached_within_1h: t.soon, warned_in_time: t.warned }, null, 2));
