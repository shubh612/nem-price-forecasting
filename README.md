# Decision-Focused Day-Ahead Electricity Price Forecasting for Australia's National Electricity Market

**Author:** Shubham Dubey ([shubham30992@gmail.com](mailto:shubham30992@gmail.com))

**Executive summary.** This project forecasts next-day hourly electricity prices in South Australia from three years of public AEMO data and tests each forecast by the money a 1 MW / 2 MWh battery would earn from it. Over 12 months out-of-sample, LightGBM had the lowest average error (MAE $51.7/MWh, against $52.9 for ridge regression and $79.2 for a same-hour-yesterday forecast) and captured 56% of perfect-foresight revenue, against 53% and 37%. LightGBM's accuracy gain over ridge is statistically significant but its revenue gain is not, and ten days produced 49% of the revenue available in the year, which suggests that forecasts for storage should be judged and trained on decision value as well as average error.

## Results

<!-- results:start -->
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
<!-- results:end -->

![Battery revenue captured by each forecast](figures/SA1_battery_value.png)
![Forecast error by hour of day](figures/SA1_error_by_hour.png)
![Example forecast with 90% interval](figures/SA1_forecast_example.png)

**Does it hold elsewhere?** The same code on New South Wales gives the same pattern. LightGBM is significantly more accurate than ridge (MAE $24.3 against $25.2/MWh), yet both capture 57% of perfect-foresight revenue. Full tables: [results/NSW1_results.md](results/NSW1_results.md).

## Question

The NEM has no day-ahead market. Prices are set every five minutes in real time, so a battery owner who plans a day in advance has to rely on a forecast. Forecasts are usually ranked by average error, but a battery only needs the cheap and expensive hours in the right order. This project asks how much better accuracy is worth once a battery acts on it.

South Australia is the test region because high wind and solar output makes its prices volatile and often negative.

## Method

| Step | Choice |
|---|---|
| Data | AEMO aggregated price and demand files, 5-minute, December 2023 to November 2026, averaged to hours |
| Time | AEST (UTC+10, no daylight saving). AEMO stamps mark the end of an interval and are shifted to the start |
| Forecast origin | 00:00 AEST on day D, for all 24 hours of day D |
| Features | Calendar and public holidays, 24/48/168 h lags of price and demand, previous-day and 7-day level and volatility, negative-price and spike indicators |
| Models | Same hour yesterday, same hour last week, 24 hourly ridge regressions, LightGBM quantile regression |
| Target transform | asinh, scaled by the training median and MAD, because prices can be negative and very large |
| Evaluation | Rolling 730-day training window, refitted every 28 days, 12 months out-of-sample, no shuffling |
| Metrics | MAE, RMSE, sMAPE, average pinball loss over 7 quantiles, 90% interval coverage, Diebold-Mariano test |
| Decision test | 1 MW / 2 MWh battery, 85% round-trip efficiency, at most one cycle a day, compared with perfect foresight under the same rule |

**Leakage control.** Rolling statistics are built per day and shifted by a full day. The tests replace all prices from the forecast day onward with false values and check that no feature or forecast changes. Hyperparameters were fixed in advance, and the ridge penalty is chosen on time-ordered folds inside each training window.

## Limitations

- "Decision-focused" here means the forecasts are *evaluated* by decision value. The models are not yet *trained* on it.
- There are no weather, generation or outage inputs, and no comparison with AEMO's own pre-dispatch forecast, which is the benchmark that matters in practice.
- LightGBM's 90% interval is too narrow in South Australia: it contains the actual price 85% of the time. Conformal calibration would be a natural fix.
- One test year with a few extreme days gives wide uncertainty on revenue, as the bootstrap intervals show.
- The battery is a price taker, trades energy only (no FCAS), and has no degradation cost.
- sMAPE is unstable when prices are near zero, so MAE and pinball loss should carry more weight.

**Next steps:** add AEMO pre-dispatch and weather forecasts, train the model directly on battery regret, and use the quantiles for risk-aware bidding.

## Run it

```bash
git clone https://github.com/shubh612/nem-price-forecasting.git && cd nem-price-forecasting
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest                                    # checks timestamps, leakage and battery limits
python -m src.run_pipeline                          # downloads data, runs everything, updates Results
python -m src.run_pipeline --region NSW1            # same study for New South Wales
```

`notebooks/walkthrough.ipynb` explains each step with output.

```
data/        raw and processed AEMO data (downloaded, not committed)
notebooks/   walkthrough.ipynb
src/         config, data, features, models, evaluate, battery, plots, run_pipeline
figures/     charts used above
results/     metrics, forecasts and data-quality report
tests/       timestamp, leakage, metric and battery tests
```

## References

- Cornell, C., Dinh, N. T. and Pourmousavi, S. A. (2023). *A probabilistic forecast methodology for volatile electricity prices in the Australian National Electricity Market.* [arXiv:2311.07289](https://arxiv.org/abs/2311.07289)
- Lago, J., Marcjasz, G., De Schutter, B. and Weron, R. (2021). *Forecasting day-ahead electricity prices: A review of state-of-the-art algorithms, best practices and an open-access benchmark.* Applied Energy, 293, 116983.
- Uniejewski, B., Weron, R. and Ziel, F. (2018). *Variance stabilizing transformations for electricity spot price forecasting.* IEEE Transactions on Power Systems, 33(2), 2219-2229.

Data: © AEMO, [aggregated price and demand data](https://aemo.com.au/en/energy-systems/electricity/national-electricity-market-nem/data-nem/aggregated-data). Raw files are downloaded from AEMO and are not redistributed here.
