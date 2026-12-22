Region SA1, out-of-sample from 01 December 2025 to 30 November 2026, 365 complete days. Prices in $/MWh.

**Forecast accuracy**

| Model | MAE | RMSE | sMAPE (%) | Pinball | 90% interval coverage (%) |
|---|---:|---:|---:|---:|---:|
| Naive (yesterday) | 79.2 | 556.2 | 96.3 | 29.0 | 93.2 |
| Naive (last week) | 95.8 | 564.9 | 111.9 | 36.6 | 93.7 |
| Ridge | 52.9 | 394.3 | 81.1 | 18.8 | 91.6 |
| LightGBM | 51.7 | 394.2 | 80.2 | 18.3 | 85.1 |

**Battery value**

| Schedule based on | Revenue ($) | % of oracle | % of oracle, excl. top 10 days | Loss-making days |
|---|---:|---:|---:|---:|
| Naive (yesterday) | 59,180 | 36.5 | 48.6 | 73 |
| Naive (last week) | 65,410 | 40.4 | 44.0 | 70 |
| Ridge | 85,730 | 52.9 | 63.0 | 32 |
| LightGBM | 91,141 | 56.3 | 61.0 | 40 |
| Perfect foresight | 161,939 | 100.0 | 100.0 | 0 |

Extra revenue in $ from LightGBM over each rival, with a 95% weekly block-bootstrap interval. Naive (yesterday): 31,961 (8,820 to 74,443); Naive (last week): 25,732 (13,943 to 40,511); Ridge: 5,412 (-2,290 to 16,130).

**MAE by actual price regime**

| Model | Negative | Normal | Spike |
|---|---:|---:|---:|
| Naive (yesterday) | 49.0 | 64.0 | 1,429.7 |
| Naive (last week) | 66.2 | 84.1 | 1,250.6 |
| Ridge | 43.0 | 36.0 | 1,126.3 |
| LightGBM | 38.1 | 35.9 | 1,131.5 |
| Number of hours | 2,217 | 6,421 | 122 |

Diebold-Mariano statistic on daily MAE, LightGBM against each rival (negative favours LightGBM). Naive (yesterday): -3.52 (p < 0.001); Naive (last week): -4.91 (p < 0.001); Ridge: -2.03 (p = 0.042).
