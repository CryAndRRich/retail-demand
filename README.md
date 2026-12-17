# retail-demand

Retail demand forecasting for inventory optimization (FMCG). Group project for Introduction to Business Analytics.

**Business question:** how many units of each product category will each store sell over the next 14 days, and how much should each store order every Monday?

**Answer in one line:** a global LightGBM model halves the forecast error of the current 28-day-average rule (WAPE 9.9% vs 20.1%). Ordering from it at a 95% service level cuts stockouts (1.38% → 1.22%) and holding cost (−5%) at the same time.

| Link | What |
|:---|:---|
| API (Render) | *add the link after the first deploy* |
| Dashboard (Streamlit Cloud) | *add the link after the first deploy* |

**Contents**
1. Data and setup
2. Module 1: business understanding and data generation
3. Module 2: EDA
4. Module 3: data cleaning
5. Module 4: feature engineering
6. Module 5: models
7. Prescriptive: forecast-driven reordering
8. Module 6: deployment
9. Module 7: monitoring
10. Limitations and next steps

---

**1. Data and setup**

**Data**
- **Real:** Kaggle Rossmann Store Sales. Daily sales of 1,115 German stores, 2013-01-01 to 2015-07-31 (`data/raw/`, never edited).
- **Synthetic:** 6 FMCG categories, promotions and discounts, weather, suppliers, daily stock and stockouts. Built on top of the real sales with seed 42 (`retail_demand/data/`).

**Repo layout.** Code lives in one package, `retail_demand/`. Notebooks only show the results.

```
data/              raw/ (Kaggle, never edited), interim/ (synthetic), processed/ (clean + features)
docs/              BUSINESS_UNDERSTANDING.md, DATA_DICTIONARY.md, WORK_SPLIT.md, project brief
models/            final LightGBM model
notebooks/         eda, cleaning, features, modeling, inventory, monitoring
reports/           figures/, tables/, monitoring/ (Evidently)
app/               api.py (FastAPI), dashboard.py (Streamlit), forecast.py, build_assets.py, data/
retail_demand/     config.py, plots.py
  data/            products.py, weather.py, supply_chain.py, merge.py, clean_kaggle.py, clean_synthetic.py
  eda/             kaggle.py, realism.py
  features.py
  modeling/        metrics.py, lgbm.py, backtest.py, intervals.py, classical.py, predict.py
  inventory.py
  monitoring.py
```

**How to run.** Python 3.9 or later, from the repo root:

```bash
pip install -r requirements.txt
python run_pipeline.py                 # every stage, about 2 hours on a 4-core laptop
python run_pipeline.py --from modeling # start at a stage
python run_pipeline.py --check         # run twice and compare the hashes of all outputs
uvicorn app.api:app --reload           # API at http://127.0.0.1:8000/docs
streamlit run app/dashboard.py         # dashboard
```

Large tables (`*.parquet` in `data/` and `reports/tables/`) and `models/` are not in git. The pipeline rebuilds them. Seed 42 is used everywhere, so a rerun gives the same files. The app ships its own small copy of the model and data in `app/data/` (13 MB).

**Team**

| Member | Name | Owns |
|:---:|:---|:---|
| 1 | Ngoc | Business understanding; `data/weather.py`, `modeling/metrics.py`, `modeling/backtest.py`, `modeling/intervals.py` |
| 2 | Duong | Data dictionary; `data/products.py`, `modeling/classical.py`, `inventory.py`, inventory notebook |
| 3 | Hai | `data/supply_chain.py`, `data/merge.py`, `monitoring.py`, `app/api.py`, `app/forecast.py`, `app/build_assets.py`, deployment, monitoring notebook |
| 4 | Duc | `eda/kaggle.py`, `eda/realism.py`, `plots.py`, EDA notebook |
| 5 | Hieu | `data/clean_kaggle.py`, `data/clean_synthetic.py`, `features.py`, `modeling/lgbm.py`, `modeling/predict.py`, cleaning and features notebooks |

Shared files: `config.py` (all), `run_pipeline.py` (Hai, Hieu), `app/dashboard.py` (Hai, Duc), modeling notebook (Ngoc, Hieu, Duong).

Each code file names its owner(s) in the first line.

---

**2. Module 1: business understanding and data generation**

**Decision.** Every Monday a store orders each category from its supplier. Order = order-up-to level − stock on hand − units on order. KPIs, the KPI tree and the current rule are in [docs/BUSINESS_UNDERSTANDING.md](docs/BUSINESS_UNDERSTANDING.md).

| Setting | Value |
|:---|:---|
| Forecast horizon | 14 days (lead time up to 7 days + 7-day review period) |
| Grain | store × category × day |
| Service level target | 95% (z = 1.65) |
| Current rule | order up to 28-day mean × (L + 7) + 1.65 × 28-day std × √L |

**How the synthetic data is made.** Every column is in [docs/DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md).

| Step | Rule | Main check |
|:---|:---|:---|
| Categories (`products.py`) | Kaggle `Sales` split into 6 categories by share × season × noise × promo boost, in whole euros; units = euros / unit price | 6 categories add up to `Sales` exactly; shares within 0.005 of the table |
| Promotions | Discount only on Kaggle promo days: high 20-30%, medium 10-20%, low 5-10% sensitivity | all discounts in range |
| Weather (`weather.py`) | 12 states, seasonal temperature + AR(1) noise, rain more likely in autumn | January 0.3 °C, July 19.4 °C; 37.7% rainy days |
| Stock (`supply_chain.py`) | Weekly order with the current rule; real lead time L ± 1 day, 5% of orders 3 days late; sales = min(demand, stock) | stock balance holds on every row; stockout rate 2.2% |
| Errors (`merge.py`) | 1,000 duplicates, 2,000 bad labels, 500 missing days, 1,000 missing discounts, 200 negative units | counted again from the output file |

The current rule fails exactly where a forecast should help. Stockouts are 8.4% in December (1.8% in other months) and 2.9% on promo days (1.7% otherwise).

| Category | Lead time (days) | Stockout rate (%) | Units lost (%) |
|:---|:---:|:---:|:---:|
| baby_care | 4 | 2.1 | 1.3 |
| hair_body_care | 3 | 2.4 | 1.5 |
| skin_care_cosmetics | 5 | 2.3 | 1.4 |
| household_cleaning | 3 | 2.4 | 1.5 |
| food_drinks | 2 | 2.7 | 1.7 |
| health_vitamins | 6 | 1.5 | 1.1 |

![stockout rate](reports/figures/data_08_stockout_rate.png)

---

**3. Module 2: EDA**

`eda/kaggle.py` explores the real data in 7 steps (lecture 3.2). `eda/realism.py` checks that the synthetic data behaves like it.

**What the real data says**

| Finding | Number | What it means for the forecast |
|:---|:---:|:---|
| Weekly pattern | Monday 1.18×, Saturday 0.84× the average | day of week is a must; lags in whole weeks |
| Autocorrelation | lag 7: 0.55, lag 14: 0.73, lag 364: 0.46 | lags 14, 28 and 364 carry signal |
| December | 1.24× the average month, 18-23 Dec 1.54× | days-to-Christmas feature |
| Promotions | +38.8% sales on promo days | promo plan and discount depth |
| Reopening after a long closure | 1.42-1.71× for 5 days | days since reopening |
| Store type b | 10,112 € per day vs about 6,900 € for a, c, d | store type and assortment |
| Seasonal strength (STL) | 0.68 weekly, 0.82 yearly | strong, stable seasons |

![decomposition](reports/figures/eda_07_decomposition_total_weekly.png)

**Realism check:** 40 PASS, 3 WARN, 0 FAIL ([reports/tables/realism_checks.csv](reports/tables/realism_checks.csv)). The weekly shape, promo uplift (38.8%), December peak and autocorrelation of the synthetic total match Kaggle. The 3 warnings are known limits of the generator:
- skin care monthly share moves a bit more than the 0.02 limit (std 0.025);
- health_vitamins stockouts are 1.5%, below the 2-8% band (long lead time gives a large safety stock);
- deeper discounts do not bring more units (corr −0.001), because discount depth was drawn at random.

![realism scorecard](reports/figures/eda_22_realism_scorecard.png)

---

**4. Module 3: data cleaning**

`data/clean_kaggle.py` (steps A01-A12) and `data/clean_synthetic.py` (B01-B06). Every step is one row in [reports/tables/cleaning_log.csv](reports/tables/cleaning_log.csv): problem, rule, rows affected, before, after, reason. Each synthetic error is repaired only from information a real analyst would have:

| Error | Found / injected | Repair |
|:---|:---:|:---|
| duplicate_row | 1,000 / 1,000 | drop exact copies |
| category_label | 2,000 / 2,000 | trim, lower case, `_`; no fuzzy matching |
| missing_day | 500 / 500 | re-insert the row; demand = Kaggle Sales − the other 5 categories (exact); stock left empty + flag |
| missing_discount | 1,000 / 1,000 | median discount of the same store and category on promo days + flag (2.3 points off on average) |
| negative_units | 200 / 200 | sign flipped only when the stock balance then holds |

Kaggle side:
- 172,817 closed days are kept but marked as "demand not observed".
- 180 stores have no records for the second half of 2014. The gap is audited, not filled.
- 3 missing competition distances get the median (2,325 m).

**Stockout days are not zero demand.** On 112,877 rows, sales are capped by stock. These rows are kept and flagged. They are never used as training targets or as lag history (see Module 4).

![errors before and after](reports/figures/cleaning_04_errors_before_after.png)

---

**5. Module 4: feature engineering**

`features.py` builds one row per store × category × open day: 5,066,352 rows, 49 features.

| Group | Features |
|:---|:---|
| Calendar | day of week, day of month, week, month, day of year, days to Christmas |
| Promo plan | promo, discount, day in the promo run, promo last / next week, Promo2 month |
| Holidays and opening | holiday yesterday / tomorrow, holidays this week, closed yesterday / tomorrow, days since reopening, days before a closure |
| Store and category | store, state, type, assortment, competition distance and age, price, shelf life, sensitivities, lead time |
| Weather | state × month normals from the training years (real weather is not known 14 days ahead) |
| Demand history | lags 14, 21, 28, 35, 364; rolling mean 7 / 28 / 91 and std 28; same-weekday mean of 8 weeks; promo ratio of 91 days |

**No leakage.**
- The model forecasts 14 days ahead, so every demand feature ends at least 14 days before the target day. This is one direct model for all horizons (the Rossmann winner's "month ahead" idea).
- A leakage test changes future demand and checks that no feature up to origin + 14 days changes.
- Weather normals use the training period only.

**Censored demand.** The target is `units_demand`. Training uses only rows without a stockout (`train_ok`, 97.8% of rows). Stockout days are also skipped in the lag history.

**Encoding.** LightGBM uses the text columns as native categoricals. The store id stays a number; the store level comes from the demand history. Trees need no scaling. The classical models use raw series.

**Splits** (time order only):
- Development: up to 2015-05-31.
- Production stream for policy and monitoring: 2015-06-01 to 2015-07-31.
- Inside development, a rolling-origin backtest (Module 5).

---

**6. Module 5: models**

**Backtest design.** 8 origins (Sundays, every 14 days, 2015-02-08 to 2015-05-17). Each fold refits on all data before the origin and forecasts the next 14 days for every store and category: 611,628 forecasts. Metrics: MAE, RMSE, MAPE (days with demand > 0), WAPE and bias. MAPE is unstable for small series, so the main metric is WAPE.

| Model | MAE | RMSE | MAPE (%) | WAPE (%) | Bias (%) |
|:---|:---:|:---:|:---:|:---:|:---:|
| Current rule: 28-day mean | 57.1 | 83.6 | 22.4 | 20.1 | 0.1 |
| Seasonal naive: last same weekday | 70.9 | 104.5 | 27.6 | 25.0 | 9.5 |
| Same day last year | 44.9 | 69.9 | 16.2 | 15.8 | −3.5 |
| **LightGBM (Tweedie)** | **28.0** | **43.4** | **10.3** | **9.9** | **−1.1** |

LightGBM is the best model in every fold (WAPE 9.1-11.1%) and in every category (9.5-10.4%).

![WAPE by horizon](reports/figures/modeling_01_wape_by_horizon.png)

**Why the current rule fails.** Its bias is +14.9% on normal days and −15.4% on promo days. It orders too much in normal weeks and too little in promo weeks. LightGBM has a bias of −1.3% and −0.9% on the same days.

**Classical vs ML** on the same series (`modeling/classical.py`). ETS (damped trend, weekly season) and SARIMAX(1,0,1)(1,1,1,7) with promo, open and holiday as inputs. Fitting per series is too slow for 6,690 series, so they run on the 6 category totals and on 30 sampled store × category series:

| Series | Current rule | ETS | SARIMAX | LightGBM |
|:---|:---:|:---:|:---:|:---:|
| Category totals, WAPE (%) | 16.9 | 22.4 | 10.6 | 4.2 |
| 30 store × category series, WAPE (%) | 19.5 | 17.1 | 12.3 | 9.6 |

SARIMAX is a good second because it sees the promo plan. ETS cannot use the promo or opening plan.

**Choices checked on the last folds**

| Choice | Option A | Option B | Result |
|:---|:---:|:---:|:---|
| Objective (last 3 folds, WAPE %) | Tweedie 9.31 | L2 on log(units) 9.35 | Tweedie kept (M5 winners' choice) |
| Target (last 2 folds, WAPE %) | true demand 9.30 | units sold incl. stockouts 9.73 | training on sold units adds bias (−3.1% vs −2.0%) |

The strongest features are the same-weekday mean of 8 weeks, the rolling means of 91 and 28 days, lag 14 and the discount ([reports/figures/modeling_03_feature_importance.png](reports/figures/modeling_03_feature_importance.png)).

**Prediction intervals** (`modeling/intervals.py`). These are split-conformal intervals built from the backtest errors (actual / forecast), per category and horizon week. Coverage was calibrated on folds 1-6 and checked on folds 7-8:

| Interval | Target | Coverage on folds 7-8 |
|:---|:---:|:---:|
| Daily P5-P95 band | 90% | 91.3% |
| Order period total (lead time + 7 days) | 90% | 87.3% |
| | 95% | 94.1% |
| | 99% | 98.8% |

The order-period quantile gives the safety factor: order up to forecast × 1.09-1.11 at 95% ([reports/tables/interval_order.csv](reports/tables/interval_order.csv)).

The final model is trained on all development data (`models/lgbm_final.txt`).

---

**7. Prescriptive: forecast-driven reordering**

`inventory.py` replays June-July 2015 for every store and category. The KPIs are counted from 2015-06-15, after a 2-week warm-up. Every policy sees the same demand, starting stock and random lead times. Only the order-up-to level changes:
- **Current rule:** 28-day mean and std.
- **Forecast policy:** forecast over the next L + 7 days × the safety factor for 90%, 95% or 99%.

| Policy | Stockout rate (%) | Fill rate (%) | Days of cover | Holding cost (€) | Lost sales (€) |
|:---|:---:|:---:|:---:|:---:|:---:|
| Current rule | 1.38 | 99.16 | 4.8 | 1,089,066 | 2,601,916 |
| Forecast, 90% | 1.64 | 99.11 | 4.4 | 984,089 | 2,840,500 |
| **Forecast, 95%** | **1.22** | **99.30** | **4.6** | **1,032,597** | **2,244,206** |
| Forecast, 99% | 0.71 | 99.58 | 5.1 | 1,147,564 | 1,338,733 |

Holding cost is 25% of the stock value per year. Lost sales are counted at the retail price.

![policy KPIs](reports/figures/inventory_01_policy_kpis.png)

**Recommendations**
- **Replace the 28-day rule with the forecast policy at 95%** for 5 of the 6 categories. It gives fewer stockouts and 5% less stock at the same time, because the forecast knows the promo weeks.
- **Use 99% when the profit lost with a sale is above about 13% of the price.** Going from 95% to 99% adds 115 k€ of holding cost and saves 906 k€ of lost sales at retail price (115 / 906 = 13%). Counted at the retail price, 99% has the lowest total cost (2.49 M€ vs 3.69 M€ today).
- **Keep the current rule for health_vitamins.** With a 6-day lead time it already holds a large buffer: 0.57% stockouts vs 1.55% with the forecast at 95%. It is also the only category where the forecast policy costs more in total.

---

**8. Module 6: deployment**

**API** (`app/api.py`, FastAPI). It runs the saved LightGBM model on the feature rows of the 14 days after the data ends (2015-08-01 to 08-14). The opening and promo plan come from Kaggle `test.csv` (856 stores). These are not cached answers.

| Endpoint | Returns |
|:---|:---|
| `GET /health` | status, number of stores, forecast start |
| `GET /forecast?store=1&category=food_drinks&days=14` | daily forecast with P5-P95 band; closed days = 0 |
| `GET /reorder?store=1&category=food_drinks&stock_on_hand=500&service_level=0.95` | expected demand over L + 7 days, safety stock, order-up-to level, order quantity |

Inputs are checked: store 1-1115, a known category, days 1-14, service level 0.90 / 0.95 / 0.99.

**Dashboard** (`app/dashboard.py`, Streamlit).
- **Page 1:** pick a store and category, then see the last 120 days of demand and sales, the forecast with its band, stock on hand and the suggested order.
- **Page 2:** policy KPIs, backtest accuracy and the monitoring results.

The dashboard calls the API. If the free Render instance is asleep or not set, it runs the same code locally, so the demo always works.

**Deploy**
- **API on Render:** new Blueprint from this repo; [render.yaml](render.yaml) installs `app/requirements.txt` and starts uvicorn. The free instance sleeps after 15 minutes, so the first call takes about 1 minute.
- **Dashboard on Streamlit Community Cloud:** new app with entry point `app/dashboard.py`. Set the secret `API_URL = "https://<render-app>.onrender.com"`.

---

**9. Module 7: monitoring**

`monitoring.py` treats June-July 2015 as production. The model trained up to May is not changed. Each week the actual demand arrives and is compared with the forecast, overall, by category and by store type. Evidently compares the inputs and errors of each week with the last 8 weeks of development (`reports/monitoring/`: HTML examples, plus pass/fail tests and drift scores per feature for every week).

**Retraining triggers**, checked per category every week:

| Trigger | Rule | Role |
|:---|:---|:---|
| T1 accuracy | WAPE of the last 2 weeks > 1.25 × backtest WAPE | retrain |
| T2 bias | \|bias\| > 10% in each of the last 2 weeks | retrain |
| T3 drift | Evidently finds drift in > 50% of 8 key inputs | warning, look at it |
| T4 schedule | every 4 weeks | planned retrain |

**Real stream: no retrain needed.** Weekly WAPE stays between 9.1% and 10.9% (backtest 9.9%) and bias between −3.3% and +5.6%. No category passes T1 or T2. T3 fires in weeks 5-6, because the promo calendar of those weeks differs from the reference (drift score of the discount 0.73). That is a planned input, not a change in customers. This is why drift alone is only a warning.

![weekly WAPE](reports/figures/monitoring_01_weekly_wape.png)

**Shock test.** food_drinks demand drops 25% in every store from 2015-06-15 (week 3), for example after a discounter's campaign.

| Response | WAPE week 4 (%) | WAPE weeks 4-9 (%) | Bias weeks 4-9 (%) |
|:---|:---:|:---:|:---:|
| Nothing | 33.8 | 12.9-33.8 | +8.9 to +33.4 |
| Retrain after the trigger | 32.7 | 12.8-32.7 | +8.7 to +32.3 |
| Retrain + level correction | 9.4 | 9.4-12.1 | −7.6 to +1.8 |

- T1 fires in week 3, the first week of the shock, and T2 follows in week 4.
- **Retraining alone does not help quickly.** Every demand feature is at least 14 days old, and one shocked week is a tiny part of 2.5 years of training data.
- **A level correction fixes the gap right away.** The forecast is multiplied by actual / forecast of the week before. So the trigger should start both actions: a level correction at once, and a retrain.

![shock test](reports/figures/monitoring_03_shock_retrain.png)

---

**10. Limitations and next steps**

- **Category data is synthetic.** Rossmann has no product data. Shares, seasons, the weather effect and stock are assumptions; the realism check limits, but does not remove, this risk.
- **Discount depth has no effect on demand in the data** (realism WARN), so the model cannot learn price elasticity within promo days.
- **Lost sales assume no backorders.** The simulation also has no minimum order quantity, no case packs and no expiry tracking (see [docs/BUSINESS_UNDERSTANDING.md](docs/BUSINESS_UNDERSTANDING.md)).
- **The forecast policy was replayed on 7 weeks of summer only.** December and Easter, where the current rule fails most, are not in the replay window.
- **Next steps:**
  - service levels per category (cost of a lost sale vs holding cost);
  - a store × category level correction in production;
  - quantile LightGBM as a second interval method;
  - a scheduled retrain job.
