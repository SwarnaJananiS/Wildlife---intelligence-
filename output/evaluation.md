# Baseline vs Optimised — 30 scenarios, identical starting conditions

| Metric | No action | Baseline | Optimised | Improvement | Optimised + AI station | Improvement |
|---|---|---|---|---|---|---|
| Burned area (ha) | 3107 | 557 | 528 | 5.3% lower | 9 | 98.4% lower |
| Containment time (min) | 1385 | 315 | 279 | 11.3% lower | 48 | 84.6% lower |
| Water loads used | 0.0 | 51.3 | 41.2 | 19.7% lower | 7.7 | 85.1% lower |
| Unit travel (km) | 0.0 | 49.0 | 46.7 | 4.8% lower | 12.5 | 74.4% lower |
| Places reached by fire (per fire) | 0.00 | 0.00 | 0.00 | — | 0.00 | — |
| Fire out within 24 h (%) | 20 | 93 | 97 | +3 pts | 100 | +7 pts |

Optimised burned less area than baseline in **13 of 30** scenarios.

Official core data: 6 official units (resources.csv); "AI station" = AI staging points for the 6 units ([[32,30],[18,46],[18,12],[50,46],[48,14],[10,32]]) instead of the official start cells. Weather: official hourly station data. Flying embers off (not in the official spread records). Fires not contained within 24 h are counted as 1440 min. 1 cell = 1 ha.
