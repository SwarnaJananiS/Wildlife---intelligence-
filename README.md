# 🔥 The Fireline

### Predict the fire. Send the right crews.

*OotyHacks 2026 · Mission 01 · Wildfire Simulation & Containment Intelligence*

---

## Why we built this

When a forest fire starts, the people fighting it have very little time and even less certainty. Where will it spread next? Which of our few crews should go where? Is that sensor reading real, or is the drone wrong again?

Most tools either *detect* a fire or *simulate* one. We wanted something that does the whole job, the way a fire chief actually thinks:

> **Where could a fire start → how will it spread → where should each crew go → did that actually help?**

That's The Fireline. It runs entirely offline, in a browser, on a laptop. No server, no internet, no setup beyond Python.

---

## What it does, in plain words

| | |
|---|---|
| 🗺️ **Knows the land** | Reads the official 64 × 64 terrain grid (100 m squares): elevation, fuel, moisture, land cover. |
| 🧠 **Learned how fire spreads** | An ML model trained on **11,700 real spread records from 120 past fires** predicts whether a burning square will set its neighbour alight in the next 10 minutes. |
| 🔥 **Simulates the fire** | Every 10 minutes the fire grows according to that model: faster uphill, faster downwind, faster through dry, dense fuel. Rock never burns. |
| 🔮 **Looks an hour ahead** | It runs the fire forward 12 times and shows which squares are likely to burn in the next hour. |
| 🚒 **Plans the crews** | It dispatches the **6 official units**, each with its own speed, water capacity and cooldown, and explains every decision in plain English. |
| 📍 **Decides where crews should wait** | Before any fire starts, it picks the 6 spots that put every risky square within the shortest drive. |
| ⚖️ **Proves it, fairly** | It runs the same fire twice, side by side (same terrain, same weather, same random luck), once the simple way and once with AI, and compares the outcomes. |
| 🕵️ **Works when sensors fail** | Our bonus mission, *The Blackout*: with drones and satellites going dark, lying and arriving late, it still estimates where the fire really is. |

---

## The results

### Main mission: official data, 30 test fires, identical conditions

| | Status quo<br>*(units at official start cells, go to nearest fire)* | **Full AI system**<br>*(AI staging + AI dispatch)* |
|---|---|---|
| 🔥 Forest burned | 557 ha | **9 ha** (−98%) |
| ⏱️ Time to put the fire out | 315 min | **48 min** (−85%) |
| 💧 Water used | 51 cells' worth | **8** (−85%) |
| 🚗 Distance driven | 49 km | **12.5 km** (−74%) |
| ✅ Fires out within 24 h | 93% | **100%** |

**What we learned.** The biggest win isn't clever targeting. It's **where the crews wait**. The official start cells are in the corners and on the edges, too far from where fires actually start. When the AI also chooses the waiting spots, most fires are caught while they're still tiny.

We want to be upfront: with crews at the official corners, the AI's *targeting alone* is only a modest gain. It burns 5% less and finishes 11% faster, winning 13 of 30 fires, tying 7 and losing 10. We tested a fancier look-ahead planner too; it looked great on our tuning fires but didn't hold up on new ones, so we switched it off. We'd rather show you an honest 5% than a lucky 30%.

### The ML model

| What it predicts | How we tested it | Score |
|---|---|---|
| Will this square catch fire in the next 10 min? | Trained on official historical transitions; **whole past fires held out** | **ROC-AUC 0.833** (Logistic Regression), vs 0.827 (Gradient Boosting) |
| Which squares will burn in the next hour? | 30 fires the model never saw | **ROC-AUC 0.965**, vs 0.824 for "the fire grows 2 squares in every direction" |

The model learned what you'd expect a firefighter to say. **Dense fuel, a wind pushing toward the target, an uphill slope and dry vegetation** each make spread more likely, and in that order of strength.

### Bonus mission: The Blackout

Four sensor sources (two drones, a satellite and ground heat sensors) report the fire, but badly. We found and handled:

- **1,354 duplicate packets** and readings in two different units
- **3,972** missing or `-999` values, plus sign errors and saturated sensors
- sensors **going dark** for hours, and packets arriving **up to 2 hours late**
- a drone whose calibration **drifts** (it reads unburnt land as warm)
- a **wind shift** that's different in every scenario

For every square at every checkpoint, using **only the data that had actually arrived by then**, the system estimates the chance it's **burning now**, has **already burned**, or will **newly catch fire within 30 and 60 minutes**.

On the labelled scenario (CAL01), each checkpoint was scored by a model that **never saw that checkpoint's answers**:

| | Trust the sensors | Trust the simulator | **The Fireline (both)** |
|---|---|---|---|
| Burning now (AUC) | 0.54 | 0.87 | **0.92** |
| Already burned | 0.61 | 0.97 | **0.98** |
| New fire within 30 min | 0.55 | 0.84 | **0.89** |
| New fire within 60 min | 0.58 | 0.86 | **0.90** |

The answers for the blind scenarios are in `output/blackout/forecasts_BLIND01.csv` and `forecasts_BLIND02.csv`.

---

## Try it yourself (5 minutes)

You need **Python 3.9+** and **Node.js 18+**.

```bash
pip3 install -r requirements.txt

# put the organisers' data pack in data/blackout/raw/   (it contains core_reference/)
bash run_all.sh          # cleans the data, trains the model, runs the fair test (~20 s)
bash run_blackout.sh     # the bonus mission (~5-7 min)

open viewer/index.html   # the simulator: works offline
```

**On the simulator page:**
1. Press **▶ Play** and watch both sides fight the same fire.
2. **Click anywhere on a map** to start a new fire there.
3. Press **▶ Run test** (top right) to run 30 fires and see the real averages.
4. **Hover over any square** to see what it is and how risky it is.
5. Use the **wind override** to throw a curveball and watch the AI re-plan.

> XGBoost is optional. On a Mac it needs `brew install libomp`; without it, everything switches to scikit-learn's Gradient Boosting automatically.

---

## How it works

```
 official data ──► clean ──► ML spread model ──► fire simulation ──► AI dispatch ──► fair comparison
 (terrain,        (dups,     (11,700 real        (10-min steps,      (6 units,        (same fire,
  weather,         units,     transitions)        64 × 64 grid)       staging +        same luck,
  past fires,      -999s)                                             targeting)       30 fires)
  units)
```

1. **Cleaning.** The data had duplicate cells, elevations in feet, `-999` placeholders, km/h mixed with m/s, and wind directions of 721°. Every fix is counted and logged in a cleaning report.
2. **Learning.** A Logistic Regression learns from real fire behaviour. We picked it over Gradient Boosting because it scored slightly higher, is easy to explain, and runs instantly in a browser.
3. **Simulating.** Each burning square tries to ignite its 8 neighbours, using the learned probabilities. Each square burns for an hour; that burn time, and a small spread adjustment, were calibrated on the one labelled fire (CAL01).
4. **Dispatching.** The AI scores every burning or threatened square by how much it would spread, divides by how long a crew takes to get there, and gives each crew a different area so they don't pile up.
5. **Comparing.** All randomness comes from a fixed formula of the seed, the time and the squares involved, so both sides get exactly the same "luck". Only the strategy differs.

The full technical write-up, with every number, assumption and test, is in **[docs/TECHNICAL.md](docs/TECHNICAL.md)**.

---

## What's in the box

```
run_all.sh            main pipeline (official data)
run_blackout.sh       bonus mission pipeline
core_grid.py          loads the official Mission 01 datasets
preprocess.py         cleaning + feature engineering
train_model.py        ML model training and validation
evaluate.js           the fair 30-fire comparison
viewer/index.html     the simulator (open in any browser)
viewer/blackout.html  the Blackout dashboard
viewer/sim.js         fire physics + crew AI (runs in browser and Node)
blackout/             sensor cleaning, physics ensemble, fusion model, crew planner
output/               results: evaluation.md, forecasts, model reports
docs/TECHNICAL.md     the detailed technical documentation
```

---

## Honest limitations

- **No fire-start records.** The official data shows how fires *spread*, not where they *start*. So our risk map shows how easily each square catches fire from a neighbour, not a true ignition forecast.
- **One labelled fire.** CAL01 is the only scenario with answers, so our calibration comes from a single fire. We used the fairest test we could: hiding each checkpoint in turn.
- **Few crews, big fires.** In the Blackout scenarios, 6 crews treating about 60 squares can't stop a front of hundreds of squares within an hour. There, the early forecast matters more than the dispatch.
- **Steady wind after a checkpoint.** Forecasts assume the wind stays as it was last measured, so a wind shift *during* the forecast hour isn't anticipated.
- **Simulated outcomes.** All containment results come from our simulator, not real fires.

## Other data we looked at

- **Real Ooty grid** (team-collected, 2 PDFs): the town, Ooty Lake, farmland and shola forest, plus a risk score. Fully supported: run `FIRELINE_MAP=ooty bash run_all.sh`. On it, the AI protects Ooty town and 4 settlements, and it can **warn when fire is about to reach them**.
- **Supplemental synthetic dataset** (team file): checked and **not used**. It's marked `SYNTHETIC_DEVELOPMENT_ONLY`, and its fire reports turned out to be unrelated to its features (a model scored 0.49, the same as random guessing). Training on it would only have added noise.

---

*Built by Swarna Janani & team for OotyHacks 2026.* 🌲
