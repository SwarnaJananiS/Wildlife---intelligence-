"""
blackout/run.py — THE BLACKOUT bonus mission, end to end (offline).

  python3 blackout/clean.py      # 1. clean the organisers' pack (data/blackout/raw -> data/blackout/clean)
  python3 -m blackout.run        # 2. reconstruct + forecast + plan, for CAL01, BLIND01, BLIND02

Outputs (output/blackout/):
  forecasts.csv            per scenario / checkpoint / cell: p_burning_now, p_affected_now,
                           p_new_affected_3 (30 min), p_new_affected_6 (60 min)
  calibration_scores.json  CAL01 scores, leave-one-checkpoint-out (labels of the scored checkpoint hidden)
  sensor_report.json       per-source reliability, coverage over time, drift
  containment_plans.json   unit dispatch per checkpoint + expected effect (vs baseline)
  viewer/blackout_data.js  everything the Blackout page needs
"""
import json
import os
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss
from .filter import EnsembleFilter, SensorModel, wind_series
from .features import table
from .model import N
from . import plan as planner

C = "data/blackout/clean"
OUT = "output/blackout"
os.makedirs(OUT, exist_ok=True)
P = int(os.environ.get("BLACKOUT_P", 200))
TARGETS = [("p_burning_now", "burning_now", "phys_burning"), ("p_affected_now", "affected_now", "phys_affected"),
           ("p_new_affected_3", "new_affected_3", "phys_new3"), ("p_new_affected_6", "new_affected_6", "phys_new6")]
t0 = time.time()
th = pd.read_csv(f"{C}/thermal_packets.csv"); we = pd.read_csv(f"{C}/weather_packets.csv")
truth = pd.read_csv(f"{C}/calibration_truth.csv"); truth["n"] = truth["cell_id"].str[1:].astype(int)
cps = pd.read_csv(f"{C}/checkpoints.csv"); cat = pd.read_csv(f"{C}/scenario_catalog.csv")
res = pd.read_csv(f"{C}/resources.csv")

# ---------------- sensor reliability (learned on CAL01 labels) ----------------
m = th.merge(truth, left_on=["scenario_id", "event_step", "cell_id"], right_on=["scenario_id", "cutoff_step", "cell_id"])
reliability, sensor_report = {}, {"sources": {}}
for s, g in m.groupby("source_id"):
    reliability[s] = float(roc_auc_score(g.burning_now, g.thermal))
    drift = {int(cp): {"auc_burning": round(float(roc_auc_score(gg.burning_now, gg.thermal)), 3) if gg.burning_now.nunique() > 1 else None,
                       "mean_unburnt": round(float(gg[gg.affected_now == 0].thermal.mean()), 3)} for cp, gg in g.groupby("cutoff_step")}
    cov = th[(th.source_id == s)].groupby(["scenario_id", th.event_step // 6]).size().unstack(0).fillna(0).astype(int)
    sensor_report["sources"][s] = {"reliability_auc": round(reliability[s], 3), "drift_by_checkpoint": drift,
                                   "packets_per_hour": {sc: cov[sc].tolist() for sc in cov.columns},
                                   "median_latency_steps": float((th[th.source_id == s].available_step - th[th.source_id == s].event_step).median())}
json.dump(sensor_report, open(f"{OUT}/sensor_report.json", "w"), indent=1)
print("sensor reliability (AUC for burning, CAL01):", {k: round(v, 3) for k, v in reliability.items()})

# ---------------- physics ensembles for every scenario / checkpoint ----------------
flt = EnsembleFilter(P=P, temper=0.0, bias_track=False)
sm = SensorModel(th, truth)
ens = {}
for _, r in cps.iterrows():
    sc, cp = r.scenario_id, int(r.cutoff_step)
    ign = int(cat.set_index("scenario_id").loc[sc, "initial_ignition_cell"][1:])
    ens[(sc, cp)] = flt.run(th, we, sm, sc, cp, ign)
print(f"physics ensembles done ({time.time() - t0:.0f}s)")

def build(sc, cp):
    return table(th, ens[(sc, cp)], sc, cp, reliability, flt.T)

# ---------------- ML combiner, trained on CAL01 ----------------
cal_rows = []
for cp in sorted(cps[cps.scenario_id == "CAL01"].cutoff_step):
    X = build("CAL01", cp); g = truth[truth.cutoff_step == cp].sort_values("n").reset_index(drop=True)
    cal_rows.append(X.assign(_cp=cp, _burnable=g.burnable.values, **{t: g[t].values for _, t, _ in TARGETS}))
D = pd.concat(cal_rows, ignore_index=True)
FEAT = [c for c in D.columns if not c.startswith("_") and c not in [t for _, t, _ in TARGETS]]
D = D[D._burnable == 1]
mk = lambda: HistGradientBoostingClassifier(max_iter=200, max_depth=4, learning_rate=0.05, min_samples_leaf=40, random_state=0)

scores = {"method": "leave-one-checkpoint-out on CAL01 (the scored checkpoint's labels are never used)", "targets": {}}
for pcol, tcol, phcol in TARGETS:
    rows = []
    for cp in sorted(D._cp.unique()):
        tr_, te = D[D._cp != cp], D[D._cp == cp]
        p = mk().fit(tr_[FEAT], tr_[tcol]).predict_proba(te[FEAT])[:, 1]
        y = te[tcol].to_numpy()
        naive = {"p_burning_now": te.recent_hot, "p_affected_now": te.ever_hot,
                 "p_new_affected_3": (te.recent_hot_n1 > 0) & (te.ever_hot == 0), "p_new_affected_6": (te.recent_hot_n2 > 0) & (te.ever_hot == 0)}[pcol].astype(float)
        def sc_(q):
            q = np.clip(q, 1e-4, 1 - 1e-4)
            return {"brier": round(float(brier_score_loss(y, q)), 4), "auc": round(float(roc_auc_score(y, q)), 3) if 0 < y.sum() < len(y) else None,
                    "logloss": round(float(log_loss(y, q, labels=[0, 1])), 4)}
        rows.append({"cutoff": int(cp), "positives": int(y.sum()), "sensors_only": sc_(naive.to_numpy()), "physics_only": sc_(te[phcol].to_numpy()), "fireline": sc_(p)})
    mean = lambda k, metric: round(float(np.mean([r[k][metric] for r in rows if r[k][metric] is not None])), 4)
    scores["targets"][pcol] = {"by_checkpoint": rows, "mean": {k: {mt: mean(k, mt) for mt in ("brier", "auc", "logloss")} for k in ("sensors_only", "physics_only", "fireline")}}
    print(pcol, scores["targets"][pcol]["mean"])
json.dump(scores, open(f"{OUT}/calibration_scores.json", "w"), indent=2)

models = {pcol: mk().fit(D[FEAT], D[tcol]) for pcol, tcol, _ in TARGETS}
burnable = flt.T.burnable.ravel()

# ---------------- forecasts for every scenario / checkpoint ----------------
out_rows, maps = [], {}
for (sc, cp) in ens:
    X = build(sc, cp)
    pr = {pcol: models[pcol].predict_proba(X[FEAT])[:, 1] for pcol, _, _ in TARGETS}
    # make the four probabilities consistent with each other
    pr["p_affected_now"] = np.maximum(pr["p_affected_now"], pr["p_burning_now"])
    pr["p_new_affected_6"] = np.minimum(np.maximum(pr["p_new_affected_6"], pr["p_new_affected_3"]), 1 - pr["p_affected_now"])
    pr["p_new_affected_3"] = np.minimum(pr["p_new_affected_3"], pr["p_new_affected_6"])
    for k in pr:
        pr[k] = np.where(burnable, np.clip(pr[k], 0, 1), 0.0)
    maps[(sc, cp)] = pr
    out_rows.append(pd.DataFrame({"scenario_id": sc, "cutoff_step": cp, "cell_id": [f"C{i:04d}" for i in range(N * N)],
                                  **{k: np.round(v, 5) for k, v in pr.items()}, "burnable": burnable.astype(int)}))
F = pd.concat(out_rows)
F.to_csv(f"{OUT}/forecasts.csv", index=False)
for sc in ["BLIND01", "BLIND02"]:
    F[F.scenario_id == sc].to_csv(f"{OUT}/forecasts_{sc}.csv", index=False)
print(f"forecasts written ({time.time() - t0:.0f}s)")

# ---------------- containment under uncertainty ----------------
plans = {}
for (sc, cp), pr in maps.items():
    X = build(sc, cp)
    ws, wd, _ = wind_series(we[we.scenario_id == sc], cp, cp + 6)
    plans[f"{sc}@{cp}"] = planner.compare(flt, ens_seed=cp, scenario=sc, cutoff=cp, probs=pr, features=X,
                                          resources=res, wind=(ws, wd), thermal=th, weather=we, sensors=sm)
    pl = plans[f"{sc}@{cp}"]
    print(f"plan {sc}@{cp}: expected new cells in 60 min  none {pl['expected_new_60']['no_action']:.0f}  "
          f"baseline {pl['expected_new_60']['baseline']:.0f}  AI {pl['expected_new_60']['ai']:.0f}")
json.dump(plans, open(f"{OUT}/containment_plans.json", "w"), indent=1)

# ---------------- export for the website ----------------
r3 = lambda a: [round(float(x), 3) for x in np.asarray(a).ravel()]
wind = {}
for sc in cat.scenario_id:
    ws, wd, _ = wind_series(we[we.scenario_id == sc], 72, 72)
    wind[sc] = {"speed": r3(ws), "from": r3(wd)}
obs = {}
for (sc, cp) in maps:
    q = th[(th.scenario_id == sc) & (th.available_step <= cp) & (th.event_step > cp - 6) & (th.event_step <= cp)]
    obs[f"{sc}@{cp}"] = q[["cell", "source_id", "thermal", "event_step", "available_step"]].values.tolist()
late = th.assign(lat=th.available_step - th.event_step)
data = {
    "checkpoints": sorted(cps.cutoff_step.unique().tolist()), "scenarios": cat.scenario_id.tolist(),
    "maps": {f"{sc}@{cp}": {k: r3(v) for k, v in pr.items()} for (sc, cp), pr in maps.items()},
    "truth": {f"CAL01@{cp}": {c: truth[truth.cutoff_step == cp].sort_values("n")[c].astype(int).tolist() for c in ["burning_now", "affected_now", "new_affected_3", "new_affected_6"]}
              for cp in sorted(truth.cutoff_step.unique())},
    "burnable": burnable.astype(int).tolist(), "elevation": r3(flt.T.elev), "fuel": r3(flt.T.fuel),
    "land": flt.T.land.ravel().tolist(), "wind": wind, "obs": obs, "plans": plans, "scores": scores,
    "sensors": sensor_report, "reliability": {k: round(v, 3) for k, v in reliability.items()},
    "resources": res.to_dict("records"),
    "cleaning": open(f"{C}/cleaning_report.txt").read().splitlines(),
    "latency": {s: int(g.lat.max()) for s, g in late.groupby("source_id")},
}
os.makedirs("viewer", exist_ok=True)
with open("viewer/blackout_data.js", "w") as fh:
    fh.write("// generated by blackout/run.py\nvar BLACKOUT = " + json.dumps(data, separators=(",", ":")) + ";\n")
print(f"done in {time.time() - t0:.0f}s -> {OUT}/ and viewer/blackout_data.js")
