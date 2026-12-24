# 🔥 The Fireline — Wildfire Simulation & Containment Intelligence

**OotyHacks 2026 · Mission 01**

A decision-support platform that **predicts** where wildfires are likely to start, **simulates** how they spread across a 64 × 64 terrain grid (100 m cells, 10-minute steps), **coordinates** firefighting units, and **measures** how much an AI-optimised strategy beats a simple baseline under identical conditions. The core simulation runs fully offline in the browser.

## ⭐ Official Mission 01 core datasets (default)

When the organisers' pack is in `data/blackout/raw/` (it contains `core_reference/`), FIRELINE runs on the **official core datasets**:
- `terrain.csv`: 64 × 64 cells with elevation, fuel density, fuel moisture and land cover
- `weather.csv`: 64 stations × 24 hours
- `historical_transitions.csv`: 12,120 real burning→neighbour spread outcomes from 120 past fires
- `resources.csv`: the 6 firefighting units

They are cleaned by `blackout/clean.py` (90 duplicate cells, 180 elevations in feet, 70 fuel values of −999, 130 missing moistures, mixed km/h and m/s, impossible wind/humidity/temperature values) and loaded by `core_grid.py`.

**What changes with the official data**
- **ML model 1 = real spread model.** A Logistic Regression is trained on the 11,700 cleaned historical transitions: fuel, moisture, slope, wind toward target and distance → ignition in the next 10 minutes. Grouped cross-validation, with whole past fires held out, gives **ROC-AUC 0.833** (Gradient Boosting: 0.827). The simulator uses this model **directly** as its spread rule. Burn time is 60 minutes, and the spread offset was calibrated on the labelled CAL01 fire.
- **Risk map:** each cell's susceptibility, i.e. its average chance of igniting from a burning neighbour, from the same model. The official data has no fire-start records, so a true ignition model cannot be trained.
- **The 6 official units:** each has its own start cell, speed (6–10 cells per 10 minutes), capacity (6–14 cells) and cooldown (2–5 steps), and refills at its own start cell.
- **Weather:** official hourly station medians, interpolated to 10-minute steps.
- **Grid orientation:** official row 0 is the south edge (confirmed on CAL01), so rows are flipped on screen to put north up. Hovering a cell shows its official id.
- **Embers:** off, because the official transitions contain no ember jumps. The 1-hour forecast runs the real-data model forward (12 runs).

**Results on the official data** (`output/evaluation.md`: 30 fires, identical conditions; the optimised strategy's travel penalty was chosen on 16 *different* tuning fires)

| Metric | No action | Baseline | AI-optimised | AI-optimised + AI staging |
|---|---|---|---|---|
| Burned area (ha) | 3107 | 557 | 528 (−5%) | **9 (−98%)** |
| Containment time (min) | 1385 | 315 | 279 (−11%) | **48 (−85%)** |
| Water used (cells treated) | 0 | 51 | 41 (−20%) | **8 (−85%)** |
| Unit travel (km) | 0 | 49 | 47 (−5%) | **12.5 (−74%)** |
| Fire out within 24 h | 20% | 93% | 97% | **100%** |

- **AI staging** means the 6 units wait at 6 points chosen by a greedy p-median on the risk map, instead of the official start cells at the corners and edges. Response distance matters far more than target choice here.
- The AI strategy alone beat the baseline in 13 fires, tied 7 and lost 10, so on its own it is a modest gain. A look-ahead planner (simulate both plans 2 h ahead with different random luck, keep the better one, every 30 min) was also tried. It helped on the tuning fires (521 → 458 ha) but not on the test fires (528 → 532 ha), so it is **off** (`lookahead: 0`; code kept in `sim.js`).
- **Website default = full AI system vs status quo:** the baseline keeps the official start cells and the nearest-fire rule, while the AI side also chooses where the units wait. On the page's "Test 30 fires" (intensity 0.6), the AI side burned 99% less (835 → 10 ha), was 86% faster and won 24 of 30 fires. The station menu can put both sides on the same stations to compare the targeting alone. The 1-hour spread forecast scored **ROC-AUC 0.965 / IoU 0.61** vs 0.824 / 0.49 for "grow 2 cells all around" (`output/forecast_evaluation.md`).
- **Not used:** `THE_FIRELINE_supplemental_synthetic_dataset.csv` (team file). It is marked `SYNTHETIC_DEVELOPMENT_ONLY`, and its 5-year fire reports are unrelated to its features (spatial-CV ROC-AUC 0.49, the same as random), so training on it would only add noise.

**Other maps:** `FIRELINE_MAP=ooty bash run_all.sh` uses the team's real Ooty grid (below). Removing the pack and the Ooty CSV falls back to the practice data.

---

**Data (Ooty mode):** a **real 64 × 64 grid of Ooty town** (centre 11.41°N, 76.70°E, 100 m cells) collected by the team: elevation, slope, vegetation fraction, ESA WorldCover land cover, moisture, a 1 Jan 2024 weather snapshot, and a relative risk score. See *Data sources* below. The organisers did not provide datasets, so the team gathered public multi-source data.

**What makes it different**
- 🧠 **Explainable AI:** every truck's decision is explained in plain English on screen.
- 🏘️ **People first:** villages, the school and the tea estate are protected first, with live **evacuation warnings** ("fire reaches Kurinji Village in ~40 min").
- 📍 **AI fire-station placement:** the risk map picks the best place to park trucks *before* a fire starts.
- 🔥 **Flying embers:** sparks jump 2–5 cells downwind in strong wind, as in real hill fires.
- 🗺️ **Real Ooty terrain:** the town, Ooty Lake, farms and shola/plantation forest come from real data. Hover any square for its land cover, elevation, risk and coordinates.

## Quick start

XGBoost is optional. On a Mac it needs `brew install libomp`. Without it, the scripts automatically use scikit-learn's Gradient Boosting instead.

## Install & run

```bash
pip3 install -r requirements.txt
bash run_all.sh               # clean data → train model → evaluate
open viewer/index.html        # interactive simulator (no internet needed)
```

Needs Python 3.9+ and Node.js 18+ (Node runs the simulator for training data and evaluation).

## Data sources

| File | What it contains | How it is used |
|---|---|---|
| `ooty_multisource_proxies_20240101.pdf` → `data/raw/ooty_grid_20240101.csv` | 4,096 cells: row, col, elevation, slope, vegetation fraction, moisture, wind, lat/lon, WorldCover code, temperature, humidity, rain | Terrain, fuel and weather for the simulator |
| `risk_scores.pdf` (same grid) | + `relative_risk_score` (0–0.77) and `risk_band` (Low/Medium/High) | Reference risk layer, and the risk map until fire records are added |
| NASA FIRMS VIIRS 375 m (optional, `data/raw/*.csv` with latitude/longitude/acq_date) | Real satellite fire detections | Labels for ML model 1 (`ml_ignition_real.py`) |

The files were shared as spreadsheets printed to PDF. `scripts/pdf_to_csv.py` rebuilds the table from character positions. Long numbers overlap on the page, so cells are split where characters jump back or overlap; one glued cell (row 39, col 39) is split automatically. All 4,096 rows were recovered, and the slope column matches slope recomputed from elevation (correlation 1.000), which confirms the rows line up.

**What the data says, and what we assumed**
- The weather is a **single-day snapshot** (1 Jan 2024: 21.7 °C, 75% humidity, 1.7 m/s wind, no rain), the same for every cell. Under it, fires die out by themselves. The simulator therefore also offers a **dry-season stress test** (assumed, not observed: 23–29 °C, 24–40% humidity, 5.5–7.5 m/s wind from the observed direction, shifting 45° after 5 hours, fuel moisture × 0.55). Strategies are evaluated on this stress test.
- `wind_to_deg` is the direction the wind blows **towards** (293°), so the wind comes **from** 113°.
- WorldCover → fuel (assumed): tree cover 1.0, shrub 0.7, grassland 0.6, cropland 0.35, built-up 0.15, bare 0.05, water 0 (cannot burn).
- **Places to protect** are the connected built-up areas from WorldCover: the largest is Ooty town (535 cells), plus 4 smaller settlements, named by their coordinates.
- The default fire station is **assumed** at the centre of the town's built-up area; the real station location was not in the data.
- The team's risk score correlates 0.98 with vegetation fraction, so it is a calculated index, not a record of past fires.

## Pipeline

| Step | File | What it does |
|---|---|---|
| 1 | `make_demo_data.py` | Practice data with realistic problems, plus `assets.csv` (places to protect). **Replace it with the official datasets.** |
| 2 | `preprocess.py` + `ooty_grid.py` | Cleans the real Ooty grid (or the practice data) → `data/clean/`, writes `cleaning_report.txt` |
| 3 | `train_model.py` (+ `ml_ignition_real.py`) | ML model 1: on the real grid, learns from NASA FIRMS fires with spatial cross-validation; on practice data, Random Forest vs XGBoost. Builds the risk map → `viewer/data.js` |
| 3a | `scripts/check_eta.js` | Calibrates and tests the evacuation-warning times for the loaded map |
| 3b | `spread_data.js` + `train_spread_model.py` | ML model 2: predicts fire spread → `viewer/spread_model.js` |
| 4–5 | `viewer/sim.js` | Cellular-automaton fire spread + multi-agent firefighting units |
| 6 | `viewer/index.html` | Interactive side-by-side baseline vs optimised simulator |
| 7 | `evaluate.js` | 30 scenarios, baseline vs optimised → `output/evaluation.md` |
| 7b | `forecast_eval.js` | Accuracy of the ML 1-hour forecast → `output/forecast_evaluation.md` |
| – | `tune.js` | Tunes the optimised strategy's settings (on different fires from evaluation) |

## 1. Data preprocessing
- **Duplicates:** removed duplicate cells, days and history records.
- **Dates:** each format is parsed explicitly, so results are the same on every pandas version.
- **Units:** feet → metres, °F → °C, km/h → m/s, vegetation % → 0–1.
- **Formats:** two date formats unified, fuel-type text normalised.
- **Errors:** impossible humidity values (e.g. −999 sensor codes) removed.
- **Missing values:** terrain gaps filled from the 8 neighbouring cells (spatial interpolation). Weather gaps filled by time interpolation.
- **Feature engineering:** slope and aspect from elevation, fuel load per fuel type, 3-day rainfall, dryness index.
- **Spatial-temporal join:** each history record is joined to its cell's terrain (by x, y) and that day's weather (by date).

## 2. Predictive model
- **Target:** whether a cell ignited on a given day.
- **Features:** elevation, slope, vegetation, moisture, fuel load, temperature, humidity, wind speed, rainfall, 3-day rain, dryness.
- **Models compared:** Random Forest and XGBoost, both with class weighting because fires are rare (~7%).
- **Validation:** split **by day**: 60% of days train, 20% tune the decision cut-off, 20% test. The model is scored only on whole days it never saw.
- **Output:** the chosen model's ignition probability for every cell on the simulation day (the **risk map**). The simulator uses this map both for spread and for unit prioritisation.

Results on the practice data:

| Model | ROC-AUC | Recall | F1 |
|---|---|---|---|
| **Random Forest** ✓ | 0.826 | 0.307 | 0.310 |
| XGBoost | 0.823 | 0.161 | 0.227 |

Top drivers: dryness index, humidity, vegetation density, temperature.

## 2b. ML spread model (propagation)
- **Question:** for an unburnt cell touching the fire, will it catch fire in the next 10 minutes?
- **Features:** number of burning neighbours, how downwind the cell is, uphill angle, wind speed, humidity, temperature, vegetation, moisture, fuel load, ML-1 risk, slope.
- **Training data:** 147,000 examples from 160 simulated fires with varied winds (`spread_data.js`). When official historical spread records are available, the same table can be built from them.
- **Models compared:** Logistic Regression, Gradient Boosting (scikit-learn) and XGBoost, tested on 32 whole fires the model never saw.
- **Offline use:** the Gradient Boosting trees are exported to JavaScript, so the browser makes the purple 1-hour forecast with no server. The browser's predictions match Python's exactly.

| Model | ROC-AUC | Accuracy |
|---|---|---|
| Logistic Regression | 0.807 | 0.809 |
| **Gradient Boosting** ✓ (exported) | 0.814 | 0.810 |
| XGBoost | 0.813 | 0.810 |

**1-hour forecast accuracy** (`output/forecast_evaluation.md`, 28 unseen fires):

| Method | ROC-AUC | IoU |
|---|---|---|
| Simple guess (grow 2 cells all around) | 0.839 | 0.470 |
| **ML spread model** | **0.968** | **0.618** |

Top spread drivers: downwind direction, uphill slope, number of burning neighbours.

**Limitation:** because this model learns from the simulator, it acts as a fast stand-in for the physics model. Retraining it on real fire-spread records would make it learn real-world behaviour.

## 3. Physics-based simulation (Cellular Automaton)
Each burning cell can ignite each of its 8 neighbours every 10 minutes with probability:

```
p = base × fuel × dryness × slope × wind × ML-risk   (capped at 0.95)
slope = exp(0.069 × slope angle)                      fire runs faster uphill
wind  = exp(0.045·V) × exp(0.131·V·(cos θ − 1))       (Alexandridis et al., 2008)
fuel  = fuel_load × (0.4 + 0.6 × vegetation)
dryness = (1 − moisture)² × humidity and temperature factors
```

- A cell burns for 20–60 minutes, depending on its fuel, then becomes burnt. Rivers never burn.
- The weather changes every step. In the practice data the wind swings from the west to the south-west at 4 pm.
- **Fair comparison:** every random number is `hash(seed, step, from-cell, to-cell)`. Baseline and optimised runs get exactly the same "luck", so only the strategy differs.

## 4. Multi-agent firefighting units
Each unit has these constraints:
- **Movement:** 4 cells per step. Steep slopes cost more, crossing a river costs +2, and driving through fire costs +1.
- **Capacity:** 8 water loads. Each action uses 1 load and suppresses up to 3 cells within reach.
- **Cooldown:** 1 step after each action. When empty, the unit drives back to the station and needs 3 steps to refill.

**Strategies**
- **Baseline:** each unit drives to the nearest burning cell. No coordination.
- **AI-optimised** (re-plans every 10 minutes, so it adapts to wind changes):
  1. Score each burning cell by its *spread potential*: the sum of its neighbours' ignition probabilities, weighted by ML risk and remaining burn time.
  2. Score threatened unburnt cells as possible firebreaks.
  3. Assign units greedily by `value ÷ (1 + travel time)`. Each assignment reserves a 5 × 5 area, so units spread out instead of crowding one spot. Spare units still head for the best remaining spot.
  4. Cells near villages, the school and the tea estate get extra weight (see Innovations).

## 5. Innovations

**🧠 Explainable decisions.** Each AI truck shows why it chose its target, for example: *"put out fire · 61% chance to spread in 10 min · wind is pushing it this way, it would run uphill, high ML risk (93%), protects Kurinji Village (300 m away)"*.

**🏘️ Protecting people first.** Places to protect come from `data/raw/assets.csv` (name, type, cell rectangle). Each place adds a protection weight that fades with distance (school 12, village 10, tea estate 4), so the optimiser defends them first.

**🚨 Evacuation warnings.** A fastest-path search (Dijkstra) from the fire, where crossing a cell costs about 1/p steps, estimates when fire reaches each place. Because fire reaches a place from several sides at once, the raw estimate was about 4× too slow. It was calibrated (× 0.25) on 80 fires, then tested on 80 **different** fires: median error 27%, and every place the fire reached within 1 hour had been warned at least 90 minutes ahead. A place shows **EVACUATE** when the fire is under 60 minutes away and **prepare** when it is under 3 hours away.

**📍 AI station placement.** Before any fire, the planner picks the land cell (slope under 12°) with the lowest risk-weighted travel distance to every cell. Risk is squared, and cells near villages count extra.

**🔥 Flying embers (spotting).** When wind is over 4 m/s, a burning cell has a chance of `0.012 × (V/8)² × fuel load` per step to throw a spark 2–5 cells downwind (±20°). The spark ignites if the landing cell is dry enough. Embers can jump rivers.

**Fixes found during testing**
- Early in a fire, only one truck had a job and the rest waited at the station. Spare trucks are now sent to the best remaining spot, which cut burned area by a further ~20%.
- Making trucks stick with their current target gave mixed results on the tuning fires vs the test fires, so it is off by default (`commitment: 1`).

## 6. Results (Ooty mode): real Ooty grid, dry-season stress test (30 fires, identical starting conditions)

See `output/evaluation.md` (regenerate with `node evaluate.js`). Fires start in cells with risk over 0.5; flying embers are on.

| Metric | No action | Baseline | AI-optimised | Improvement | AI-optimised + AI station | Improvement |
|---|---|---|---|---|---|---|
| Burned area (ha) | 1202 | 274 | 109 | **60.2% lower** | 113 | 58.7% lower |
| Containment time (min) | 1097 | 374 | 188 | **49.6% lower** | 198 | 47.1% lower |
| Water loads used | 0 | 32.4 | 13.9 | **57.2% lower** | 15.4 | 52.3% lower |
| Unit travel (km) | 0 | 34.0 | 17.5 | **48.7% lower** | 17.9 | 47.5% lower |
| Places reached by fire (per fire) | 2.50 | 0.50 | 0.13 | **73.3% lower** | 0.17 | 66.7% lower |

- The AI-optimised strategy burned less than baseline in 19 of 30 fires; most of the rest were small fires that both strategies stopped equally fast.
- **AI station placement gave no extra gain on the real map.** The default town-centre station is already central (cell 38, 32 vs the AI's 33, 32). On the practice map, with the station in a far corner, it cut burned area by a further 72%. So the tool is most useful where stations are badly placed.
- Under the **observed** 1 Jan 2024 weather (humid, calm), fires stop by themselves at a few hectares: a realistic result for a humid winter day.
- **Evacuation warnings** (`output/eta_check.json`): calibrated on 80 fires and tested on 80 others. Fire came sooner than warned in 9 of 82 cases, and 8 of the 9 places the fire reached within 1 hour got a warning (ETA ≤ 90 min). A cautious 25th-percentile calibration was chosen on purpose, because a late warning costs more than an early one.
- **ML spread model** on the real terrain: Gradient Boosting ROC-AUC 0.843 vs Logistic Regression 0.836. The 1-hour forecast scored ROC-AUC 0.965 / IoU 0.63, against 0.824 / 0.39 for "grow 2 cells all around".
- **ML model 1:** waiting for NASA FIRMS fire records. Until then the risk map is the team's risk score. With FIRMS, the model is scored by spatial cross-validation (whole 1.6 km blocks held out) and compared against the team's score on the same fires.

## 7. Assumptions
- 1 cell = 1 ha. Units move on the grid in 8 directions.
- Suppression is instant once a unit is in reach.
- Spread coefficients come from published cellular-automaton studies and were then scaled to the dataset.
- Ember spotting is simplified (one possible spark per burning cell per step). The ML spread model learns from these runs but does not predict ember jumps separately.

## 8. Limitations & future work
- Weather is a single-day snapshot. A real weather time series (e.g. hourly ERA5 or IMD) would replace the assumed dry-season stress test.
- ML model 1 needs NASA FIRMS fire records to be trained on real fires (code ready: `ml_ignition_real.py`).
- Add night-time humidity recovery and road networks for truck routing.
- Place several stations at once (p-median) instead of one.
- Try CNN or LSTM models once satellite imagery or long time series are available.
- Try a Genetic Algorithm or MILP for unit allocation, and compare it with the greedy planner.
- Add aerial units with different speed and capacity.

## 9. Adding data
- **New grid PDF:** `python3 scripts/pdf_to_csv.py file.pdf data/raw/ooty_grid_YYYYMMDD.csv`, then `bash run_all.sh`.
- **NASA FIRMS fire records:** download VIIRS S-NPP CSV for N 11.44, S 11.38, W 76.66, E 76.73 from firms.modaps.eosdis.nasa.gov (Archive Download), put it in `data/raw/`, then run `bash run_all.sh`.
- **Practice mode:** delete `data/raw/ooty_grid_*.csv` to go back to the practice data.

## 10. Bonus mission: THE BLACKOUT (resilient intelligence under partial observability)

`bash run_blackout.sh`, then open `viewer/blackout.html` (also linked from the main page). Runs offline in about 5–7 minutes.

**Data used** (organisers' pack in `data/blackout/raw/`): thermal packets from 4 sources (DRONE_A, DRONE_B, SAT_A, GROUND_A), weather-station packets, checkpoints, the labelled **CAL01** scenario, and the **core reference datasets**: terrain, hourly weather, **12,120 historical spread transitions from 120 past fires** and the **6 firefighting units**. The grid is the original 64 × 64, 100 m cells, 10-minute steps.

**Rule followed at every checkpoint:** only packets with `available_step <= checkpoint` are used, each one applied at its `event_step` (when it was measured), never at its arrival time.

### Unreliable data found and handled (`blackout/clean.py` → `data/blackout/clean/cleaning_report.txt`)
- **Thermal:** 1,354 duplicate packets; readings in two units (fraction and %); 3,972 missing or −999 readings; 356 sign errors (−0.35, −35); 340 "fraction" readings above 1 (really percent); 344 saturated readings above 100% (capped).
- **Weather:** duplicates; km/h mixed with m/s; impossible speeds (> 40 m/s); directions of 400° and 721°; humidity below 0% or above 100%; −999 temperatures.
- **Terrain:** 90 duplicate cells, 180 elevations in feet, 70 fuel densities of −999, 130 missing moistures (filled from neighbours). Rock is treated as non-burnable.
- **Sensor behaviour learned on CAL01** (`output/blackout/sensor_report.json`):
  - Each source goes dark for part of the day (SAT_A steps 24–35, DRONE_A 12–35, DRONE_B 36–59).
  - Delays reach up to 12 steps (2 hours).
  - Calibration drifts: around step 42, DRONE_B reads unburnt land at 0.37 instead of about 0.2. This is the "conflict" with DRONE_A.
  - Reliability for spotting burning cells (ROC-AUC): GROUND_A 0.949, DRONE_B 0.916, SAT_A 0.911, DRONE_A 0.887. These values weight each source's readings.
- **Wind shift:** every scenario starts with wind from about 70°, then shifts, differently in each: CAL01 → 190° → 30°, BLIND01 → 240° → 150°, BLIND02 → 320° → 170°. The wind is estimated live (robust median of all stations that have reported); after a checkpoint the forecast holds the last estimate. The wind was found to be nearly uniform across the area.

### How the hidden fire is reconstructed
1. **Spread physics from real data.** A logistic-regression ML model is trained on the 12,120 historical transitions: fuel, moisture, slope, wind toward target and distance → ignition in the next step. Grouped cross-validation over the 120 past fires gives ROC-AUC 0.833 (Gradient Boosting: 0.827).
2. **Physics ensemble.** 200 possible fires are run from the ignition cell with the live wind estimate. Each one has its own wind and spread error. Burn time (6 steps) and spread offset were calibrated on CAL01, and the grid orientation (north = +y) and wind convention were checked against CAL01: the other three conventions were 2–4× worse.
3. **Sensor fusion (ML).** A Gradient Boosting model per target combines the ensemble's probabilities with the evidence that has arrived: each cell's latest reading and its age, recent max and reliability-weighted mean, number of readings, the spread between conflicting readings, whether the cell was ever seen hot (and when), and the same in the 3 × 3 and 5 × 5 neighbourhood. It is trained on CAL01's labelled checkpoints.
4. **Consistent outputs.** P(affected) ≥ P(burning); P(new in 60) ≥ P(new in 30); P(new) ≤ 1 − P(affected); rock = 0.

A first version that corrected the ensemble directly with each packet (a local particle filter) created fake fires from false alarms. Limiting new fire to plausible areas fixed that, but it was still less accurate than the fusion model, so the fusion model is used. That filter code is kept in `blackout/filter.py`.

### Accuracy on CAL01 (leave-one-checkpoint-out: each checkpoint is scored by a model that never saw its labels)

| Target | Sensors only (Brier / AUC) | Physics only | **FIRELINE (fusion)** |
|---|---|---|---|
| Burning now | 0.0804 / 0.536 | 0.0599 / 0.867 | **0.0511 / 0.923** |
| Affected so far | 0.2932 / 0.612 | 0.0643 / 0.972 | **0.0406 / 0.984** |
| Newly affected within 30 min | 0.1216 / 0.552 | 0.0414 / 0.842 | **0.0405 / 0.887** |
| Newly affected within 60 min | 0.2502 / 0.581 | 0.0702 / 0.855 | **0.0635 / 0.901** |

Brier score: lower is better. "Sensors only" trusts the latest readings; "physics only" is the simulator with live wind. Note that the physics' burn time and spread offset were themselves calibrated on CAL01, so "physics only" is if anything flattered here.

### Deliverables
- `output/blackout/forecasts_BLIND01.csv` and `forecasts_BLIND02.csv` (and `forecasts.csv` with CAL01 too). One row per scenario × checkpoint × cell, with columns `p_burning_now`, `p_affected_now`, `p_new_affected_3` (30 min), `p_new_affected_6` (60 min) and `burnable`.
- `output/blackout/calibration_scores.json`, `sensor_report.json`, `containment_plans.json`.

### Containment under uncertainty (`blackout/plan.py`)
The 6 units keep their speeds, capacities and cooldowns from `resources.csv`. At each checkpoint two plans are compared on the **same 200 possible fires**:
- **Baseline:** each unit goes to the nearest raw hot reading.
- **AI:** units treat the cells with the highest *expected* preventable loss, P(burns within 60 min after arrival) × fuel, with fast units choosing first and no overlapping areas.

Averaged over all 15 checkpoints, expected newly affected cells in 60 minutes are **321** with no action, **316** with the baseline and **311** with the AI plan. The AI plan was at least as good as the baseline at 13 of 15 checkpoints. The honest finding: 6 units treating about 60 cells cannot stop a fire front of several hundred cells within an hour, so suppression matters much less than **early warning** here. Every plan's reasoning is shown on the page.

### Limitations
- Only one labelled scenario (CAL01), so the fusion model and the physics calibration come from a single fire. Leave-one-checkpoint-out is the fairest test available.
- After a checkpoint, the forecast assumes the wind stays as last estimated, so a wind shift inside the forecast hour is not foreseen.
- The truth scenarios appear to have no suppression; the containment comparison is therefore made in the simulator.
