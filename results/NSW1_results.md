Region NSW1, out-of-sample from 01 December 2025 to 30 November 2026, 365 complete days. Prices in $/MWh.

**Forecast accuracy**

| Model | MAE | RMSE | sMAPE (%) | Pinball | 90% interval coverage (%) |
|---|---:|---:|---:|---:|---:|
| Naive (yesterday) | 34.3 | 211.9 | 45.4 | 12.8 | 94.7 |
| Naive (last week) | 45.7 | 229.1 | 58.3 | 17.5 | 93.7 |
| Ridge | 25.2 | 152.6 | 37.7 | 8.8 | 93.3 |
| LightGBM | 24.3 | 152.8 | 37.3 | 8.3 | 89.5 |

**Battery value**

| Schedule based on | Revenue ($) | % of oracle | % of oracle, excl. top 10 days | Loss-making days |
|---|---:|---:|---:|---:|
| Naive (yesterday) | 34,962 | 42.0 | 58.9 | 49 |
| Naive (last week) | 32,683 | 39.3 | 57.1 | 51 |
| Ridge | 47,614 | 57.3 | 70.8 | 30 |
| LightGBM | 47,274 | 56.8 | 70.3 | 26 |
| Perfect foresight | 83,158 | 100.0 | 100.0 | 0 |

Extra revenue in $ from LightGBM over each rival, with a 95% weekly block-bootstrap interval. Naive (yesterday): 12,312 (2,017 to 27,053); Naive (last week): 14,591 (5,939 to 25,619); Ridge: -340 (-1,593 to 795).

**MAE by actual price regime**

| Model | Negative | Normal | Spike |
|---|---:|---:|---:|
| Naive (yesterday) | 24.4 | 28.2 | 1,817.3 |
| Naive (last week) | 65.4 | 39.2 | 1,551.5 |
| Ridge | 30.3 | 19.4 | 1,515.1 |
| LightGBM | 23.9 | 18.8 | 1,518.7 |
| Number of hours | 406 | 8,323 | 31 |

Diebold-Mariano statistic on daily MAE, LightGBM against each rival (negative favours LightGBM). Naive (yesterday): -4.00 (p < 0.001); Naive (last week): -6.74 (p < 0.001); Ridge: -2.74 (p = 0.006).
