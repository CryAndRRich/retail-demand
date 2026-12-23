# Business Analysis

**Forecasts how many units of each product category every store will sell in the next 14 days, and turns the forecast into a weekly order.** A global LightGBM model halves the error of the current 28-day-average rule (WAPE 9.9% vs 20.1%). Ordering from it at a 95% service level cuts stockouts from 1.38% to 1.22% and holding cost by 5%.

- Live dashboard: https://retail-demand-introba-group19.streamlit.app
- Live API: https://retail-demand-api-0ohw.onrender.com/docs

## Data and layout

- **Real:** Kaggle Rossmann Store Sales, daily sales of 1,115 German stores, 2013-01-01 to 2015-07-31.
- **Synthetic:** 6 FMCG categories, discounts, weather, suppliers, daily stock and stockouts, generated on top of the real sales. Every column is in [docs/DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md).

```
retail-demand/
├── retail_demand/           the package
│   ├── config.py            settings and the category table
│   ├── series.py            store x category index, next open day
│   ├── features.py          model features
│   ├── inventory.py         replay of the ordering policies
│   ├── monitoring.py        weekly metrics, triggers, shock test
│   ├── plots.py             colours and figure style
│   ├── data/                generate and clean the data
│   ├── eda/                 real-data analysis, realism check
│   └── modeling/            backtest, LightGBM, classical models, intervals
├── app/
│   ├── api.py               FastAPI service
│   ├── dashboard.py         Streamlit entry point
│   ├── views/               one file per dashboard page
│   ├── forecast.py          forecast and order logic shared by both
│   ├── build_assets.py      copies the model and tables the app reads
│   └── data/                that copy (16 MB)
├── notebooks/               one per stage, show the results only
├── data/                    raw/, interim/ (synthetic), processed/ (clean tables, features)
├── reports/                 figures/, tables/, monitoring/ (Evidently)
├── docs/                    business understanding, data dictionary, project brief
├── assets/                  detailed report and slides (PDF)
├── run_pipeline.py          runs every stage in order
├── render.yaml              Render blueprint for the API
├── requirements.txt         full install; app/requirements.txt is the light one
├── LICENSE
└── README.md
```

| Not in git | How to get it |
|---|---|
| `train.csv`, `test.csv`, `store.csv` | download from the [Kaggle competition](https://www.kaggle.com/c/rossmann-store-sales/data) into `data/raw/` |
| `models/`, `*.parquet` in `data/` and `reports/tables/` | rebuilt by `run_pipeline.py` |

## Setup and run

Python 3.9 to 3.12. Run from the repo root.

```bash
pip install -r requirements.txt         # all stages, API and dashboard
python run_pipeline.py                  # every stage, about 2 hours on a 4-core laptop
python run_pipeline.py --from modeling  # this stage and the ones after it
python run_pipeline.py --only eda       # one stage
python run_pipeline.py --check          # runs twice and compares the hashes of all outputs
uvicorn app.api:app --reload            # API at http://127.0.0.1:8000/docs
streamlit run app/dashboard.py          # dashboard at http://localhost:8501
```

The seed is 42 everywhere. All results below are from the full run of 2026-12-17.

## Synthetic data

| Part | How it is made |
|---|---|
| Categories | store sales split into 6 categories by share, season, noise and promo boost; they add up to the real sales exactly |
| Discounts | only on real promo days: 20-30%, 10-20% or 5-10% by promo sensitivity |
| Weather | 12 states, seasonal temperature with AR(1) noise, more rain in autumn |
| Stock | weekly order by the current rule, lead time +/- 1 day, 5% of orders 3 days late |
| Errors | 4,700 rows damaged on purpose to test the cleaning |

The current rule orders up to the 28-day mean x (L + 7) + 1.65 x 28-day std x sqrt(L), where L is the lead time in days. It fails where a forecast should help: stockouts are 8.4% in December (1.8% in other months) and 2.9% on promo days (1.7% otherwise).

## EDA

| Finding | Number | Use in the forecast |
|---|---|---|
| Weekly pattern | Monday 1.18x, Saturday 0.84x the average | day of week, lags in whole weeks |
| Autocorrelation | lag 7: 0.55, lag 14: 0.73, lag 364: 0.46 | lags 14, 28 and 364 |
| December | 1.24x the average month | days to Christmas |
| Promotions | +38.8% sales | promo plan and discount |
| Reopening after a long closure | 1.42-1.71x for 5 days | days since reopening |

The synthetic data is compared with the real data in 43 checks: 40 PASS, 3 WARN, 0 FAIL ([realism_checks.csv](reports/tables/realism_checks.csv)). The warnings:

- The monthly share of skin care moves slightly more than the limit (std 0.025, limit 0.02).
- Stockouts of health_vitamins are 1.5%, below the 2-8% band.
- Deeper discounts do not bring more units, because the discount was drawn at random.

## Data cleaning

Every step is one row in [cleaning_log.csv](reports/tables/cleaning_log.csv). All injected errors were found:

| Error | Found / injected | Repair |
|---|---|---|
| Duplicate row | 1,000 / 1,000 | drop exact copies |
| Category label | 2,000 / 2,000 | trim, lower case, underscores |
| Missing day | 500 / 500 | demand = store sales - the other 5 categories; stock left empty and flagged |
| Missing discount | 1,000 / 1,000 | median of the same store and category on promo days |
| Negative units | 200 / 200 | flip the sign if the stock balance then holds |

Stockout days are kept and flagged (112,877 rows). Sales are capped by stock on these days, so they are never used as training targets or lag history.

## Features

One row per store x category x open day: 5,066,352 rows, 49 features.

| Group | Features |
|---|---|
| Calendar | day of week, day of month, week, month, days to Christmas |
| Promo plan | promo, discount, day in the promo run, promo last and next week |
| Holidays and opening | holidays and closures around the day, days since reopening |
| Store and category | type, assortment, state, competition, price, shelf life, lead time |
| Weather | state x month normals from the training years |
| Demand history | lags 14 to 364, rolling means and std, same-weekday mean, promo ratio |

Every demand feature ends at least 14 days before the target day, so one model serves all 14 days without leakage.

## Models

Rolling backtest with 8 origins from 2015-02-08 to 2015-05-17, 14 days each: 611,628 forecasts.

| Model | MAE | RMSE | MAPE (%) | WAPE (%) | Bias (%) |
|---|---|---|---|---|---|
| Current rule: 28-day mean | 57.1 | 83.6 | 22.4 | 20.1 | 0.1 |
| Last same weekday | 70.9 | 104.5 | 27.6 | 25.0 | 9.5 |
| Same day last year | 44.9 | 69.9 | 16.2 | 15.8 | -3.5 |
| **LightGBM (Tweedie)** | **28.0** | **43.4** | **10.3** | **9.9** | **-1.1** |

LightGBM is the best model in every fold (9.1-11.1%) and every category (9.5-10.4%). The current rule looks unbiased only on average: +14.9% on normal days, -15.4% on promo days.

![WAPE by horizon](reports/figures/modeling_01_wape_by_horizon.png)

Classical models are too slow for all 6,690 series, so they are compared on a subset (WAPE, %):

| Series | Current rule | ETS | SARIMAX | LightGBM |
|---|---|---|---|---|
| 6 category totals | 16.9 | 22.4 | 10.6 | 4.2 |
| 30 store x category series | 19.5 | 17.1 | 12.3 | 9.6 |

Prediction intervals are split-conformal, calibrated on folds 1-6 and checked on folds 7-8:

| Interval | Target | Coverage |
|---|---|---|
| Daily band, P5-P95 | 90% | 91.3% |
| Total over lead time + 7 days | 90% / 95% / 99% | 87.3% / 94.1% / 98.8% |

## Ordering policy

Replay of 2015-06-15 to 2015-07-31 for all stores. The forecast policy orders up to the forecast of the next L + 7 days x a safety factor from the intervals.

| Policy | Stockout rate (%) | Fill rate (%) | Days of cover | Holding cost (EUR) | Lost sales (EUR) |
|---|---|---|---|---|---|
| Current rule | 1.38 | 99.16 | 4.8 | 1,089,066 | 2,601,916 |
| Forecast, 90% | 1.64 | 99.11 | 4.4 | 984,089 | 2,840,500 |
| **Forecast, 95%** | **1.22** | **99.30** | **4.6** | **1,032,597** | **2,244,206** |
| Forecast, 99% | 0.71 | 99.58 | 5.1 | 1,147,564 | 1,338,733 |

- Use the forecast at 95% for 5 of the 6 categories.
- Keep the current rule for health_vitamins: 0.57% stockouts, against 1.55% with the forecast at 95%.
- Move to 99% when the margin is above about 13% of the price: it adds 115 k EUR of holding cost and saves 906 k EUR of lost sales.

## Deployment

| Endpoint | Returns |
|---|---|
| `GET /health` | status, number of stores, forecast start |
| `GET /forecast?store=1&category=food_drinks&days=14` | daily forecast with the P5-P95 band |
| `GET /reorder?store=1&category=food_drinks&stock_on_hand=500&service_level=0.95` | expected demand, safety stock, order quantity |

The model runs on every request, for the 856 stores in `test.csv` and the 14 days from 2015-08-01. The dashboard has four pages: Overview, Store forecast, Ordering policy and Monitoring. It calls the API, and runs the same code locally when the API does not answer.

- **API on Render:** a Blueprint from `render.yaml`. The free instance sleeps after 15 minutes, so the first call takes about 1 minute. Until it answers, the dashboard uses the model file in `app/data/`.
- **Dashboard on Streamlit Community Cloud:** entry point `app/dashboard.py`, secret `API_URL` set to the API address.

## Monitoring

June and July 2015 are treated as production. Each week is checked per category:

| Trigger | Rule | Action |
|---|---|---|
| T1 accuracy | WAPE of the last 2 weeks > 1.25 x backtest WAPE | retrain |
| T2 bias | absolute bias > 10% in each of the last 2 weeks | retrain |
| T3 drift | Evidently finds drift in > 50% of 8 key inputs | look at it |
| T4 schedule | every 4 weeks | planned retrain |

On the real stream weekly WAPE stays between 9.1% and 10.9%, and neither T1 nor T2 fires. In a shock test, food_drinks demand drops 25% from week 3 and T1 fires in the same week:

| Response | WAPE in week 4 (%) | WAPE in weeks 4-9 (%) |
|---|---|---|
| Nothing | 33.8 | 12.9-33.8 |
| Retrain | 32.7 | 12.8-32.7 |
| Retrain + level correction | 9.4 | 9.4-12.1 |

Retraining alone is slow to help, because every demand feature is at least 14 days old. Scaling the forecast by actual / forecast of the week before closes the gap at once.

## Team

Group 19. Each code file names its authors in the docstring at the top.

| Member | Email | Main parts |
|---|---|---|
| Ngo Nguyen Ngoc | ngoc.nn235538@sis.hust.edu.vn | business understanding, weather data, backtest, intervals, policy page |
| Tran Mai Duong | duong.tm235493@sis.hust.edu.vn | data dictionary, category data, classical models, ordering policy, realism checks |
| Tran Nam Hai | hai.tn2400103@sis.hust.edu.vn | stock simulation, data merge, monitoring, API, store page, deployment |
| Le Minh Duc | duc.lm2416677@sis.hust.edu.vn | EDA, realism analysis, figures |
| Pham Trung Hieu | hieu.pt2416691@sis.hust.edu.vn | data cleaning, features, LightGBM, overview page |

## Data rules and limitations

- `data/raw/` is never edited.
- Splits follow time: development up to 2015-05-31, production from 2015-06-01.
- Rossmann publishes no product data: category shares, seasons, weather effects and stock are assumptions.
- The model cannot learn how discount depth changes demand, because the synthetic discount has no such effect.
- The replay covers 7 summer weeks. December and Easter, where the current rule fails most, are not tested.
- No backorders, minimum order quantities, case packs or expiry dates.

## License

MIT, see `LICENSE`.