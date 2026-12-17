# Work Split

This covers the first checkpoint: **data generation + EDA + cleaning**.

**All 5 members start and work at the same time.**
- If your work uses another member's file, make a small fake sample with the same columns (see **Files and columns** below) and build with it.
- When the real file arrives, run your code on it.

| Member | Name | Email | Main job | Module |
|:---:|:---|:---|:---|:---:|
| 1 | Ngoc | ngoc.nn235538@sis.hust.edu.vn | Business understanding + weather data | 1 |
| 2 | Duong | duong.tm235493@sis.hust.edu.vn | Category sales and promotions + data dictionary | 1 |
| 3 | Hai | hai.tn2400103@sis.hust.edu.vn | Suppliers, stock simulation, final merge + repo setup | 1 |
| 4 | Duc | duc.lm2416677@sis.hust.edu.vn | EDA + realism check | 2 |
| 5 | Hieu | hieu.pt2416691@sis.hust.edu.vn | Data quality + cleaning | 3 |

**Code owners (all modules).** Paths are inside `retail_demand/` unless they start with `app/` or `notebooks/`.

| Member | Files |
|:---|:---|
| Ngoc | data/weather.py, modeling/metrics.py, modeling/backtest.py, modeling/intervals.py |
| Duong | data/products.py, modeling/classical.py, inventory.py, notebooks/inventory.ipynb |
| Hai | data/supply_chain.py, data/merge.py, monitoring.py, app/api.py, app/forecast.py, app/build_assets.py, notebooks/monitoring.ipynb |
| Duc | eda/kaggle.py, eda/realism.py, plots.py, notebooks/eda.ipynb |
| Hieu | data/clean_kaggle.py, data/clean_synthetic.py, features.py, modeling/lgbm.py, modeling/predict.py, notebooks/cleaning.ipynb, notebooks/features.ipynb |
| Shared | config.py (all 5), run_pipeline.py (Hai, Hieu), app/dashboard.py (Hai, Duc), notebooks/modeling.ipynb (Ngoc, Hieu, Duong) |

---

## Repo layout

All paths in this file are relative to the repo root.

```
retail-demand/
├── README.md, requirements.txt, run_pipeline.py
├── data/
│   ├── raw/            Kaggle files + store_states.csv (never edit)
│   ├── interim/        generated synthetic data
│   └── processed/      cleaned data and model features
├── docs/               WORK_SPLIT.md, BUSINESS_UNDERSTANDING.md, DATA_DICTIONARY.md
├── notebooks/          one notebook per stage, lowercase names
├── reports/            figures/, tables/, monitoring/
├── models/             trained model
├── app/                API and dashboard
└── retail_demand/      all code: data/ (Members 1, 2, 3, 5), eda/ (Member 4), features.py,
                        modeling/, inventory.py, monitoring.py
```

**Files in `data/raw/`**

| File | Rows | Content |
|:---|:---:|:---|
| train.csv | 1,017,209 | Daily sales of 1,115 stores, 2013-01-01 to 2015-07-31 |
| test.csv | 41,088 | 856 stores, 2015-08-01 to 2015-09-17, no Sales |
| store.csv | 1,115 | Store type, assortment, competition, Promo2 |
| sample_submission.csv | 41,088 | Kaggle submission format |
| store_states.csv | 1,115 | Store → German state (12 codes, including "HB,NI"), from [entity-embedding-rossmann](https://github.com/entron/entity-embedding-rossmann) |

## Shared rules

- Never edit files in `data/raw/`
- Column names in `snake_case`, dates as `YYYY-MM-DD`, random seed `42`
- Scripts and notebooks must run from top to bottom without errors
- One `README.md` for the whole repo, in simple English: objective, data, results with numbers, decisions
- All code is written by the team. No AutoML or no-code tools
- Work on branch `curr`. Only edit your own files to avoid merge conflicts

---

## Fixed settings

Everyone must follow it exactly.

### Fixed decisions

| Decision | Value |
|:---|:---|
| Grain | One row = store × category × day |
| Date range | 2013-01-01 to 2015-07-31 (all rows of `train.csv`, open and closed days) |
| Stores | All 1,115 |
| Forecast horizon | 14 days |
| Ordering | Every Monday (review period 7 days) |
| Service level target | 95% (z = 1.65) |
| Money / units | € and whole units |

### Categories

| category_id | sales_share | avg_unit_price_eur | shelf_life_days | is_perishable | weather_sensitivity | promo_sensitivity | lead_time_mean_days |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| baby_care | 0.15 | 6.0 | 365 | 0 | low | medium | 4 |
| hair_body_care | 0.20 | 3.5 | 730 | 0 | low | high | 3 |
| skin_care_cosmetics | 0.25 | 7.0 | 540 | 0 | high | high | 5 |
| household_cleaning | 0.15 | 3.0 | 1095 | 0 | low | medium | 3 |
| food_drinks | 0.15 | 2.5 | 120 | 1 | medium | medium | 2 |
| health_vitamins | 0.10 | 8.0 | 365 | 0 | high | low | 6 |

- `is_perishable` = 1 when shelf life is under 180 days
- Weather sensitivity:
  - skin care sells more when it is hot (sun cream)
  - health and vitamins sell more when it is cold or rainy (cold season)

### Simulation rule for stock

This rule is only for generating the data. The real forecast model comes in Module 5.

- Start stock = 14 days of average demand
- Every Monday, order up to: expected demand over (lead time + 7 days) + safety stock
  - Expected demand = average daily demand of the last 28 days
  - Safety stock = 1.65 × std of daily demand over the last 28 days × √(lead time)
- Lead time = `lead_time_mean_days` ± 1 day. 5% of orders arrive 3 days late
- When stock < demand: units_sold = stock and is_stockout = 1

### Data errors added on purpose

Member 3 adds these errors. Member 5 must find and fix them.

| error_type | Rows | Example |
|:---|:---:|:---|
| duplicate_row | 1,000 | Exact copy of a row |
| category_label | 2,000 | "Baby Care", "baby care ", "BABY_CARE" instead of `baby_care` |
| missing_day | 500 | Store × category × day row removed |
| missing_discount | 1,000 | `discount_pct` empty on a promo day |
| negative_units | 200 | `units_sold` below 0 |

### Files and columns

| File | Owner | Columns |
|:---|:---:|:---|
| `data/interim/category_master.csv` | 2 | The categories table above |
| `data/interim/sales_category_daily.parquet` | 2 | store, date, open, category_id, promo, discount_pct, demand_eur, units_demand |
| `data/interim/weather_daily.parquet` | 1 | state, date, temp_c, rain_mm, is_rainy |
| `data/interim/supplier.csv` | 3 | supplier_id, category_id, lead_time_mean_days, lead_time_std_days, late_delivery_prob |
| `data/interim/inventory_daily.parquet` | 3 | store, date, category_id, stock_start, units_delivered, units_demand, units_sold, stock_end, is_stockout |
| `data/interim/sales_synthetic_raw.parquet` | 3 | All columns of the sales, inventory and weather files joined on store / date / category / state, with the errors added |
| `data/interim/injected_errors.csv` | 3 | error_type, rows_affected, description |
| `data/processed/rossmann_clean.parquet` | 5 | Clean Kaggle sales joined with store info |
| `data/processed/sales_clean.parquet` | 5 | Clean version of `sales_synthetic_raw.parquet` |
| `reports/tables/cleaning_log.csv` | 5 | step, problem, rule, rows_affected, value_before, value_after, reason |

---

## Member 1 — Business understanding + weather data

**Goal:** explain the business problem and how success is measured, and generate daily weather for each state.

**Input**

| What | Where |
|:---|:---|
| Project announcement | `docs/Retail_FMCG_Demand_Forecasting_Project_Announcement.pdf` |
| Fixed decisions, categories, stock rule | Fixed settings above |
| Store → state | `data/raw/store_states.csv` |
| Lectures: CRISP-DM, KPI tree | Course slides |

**Tasks**

1. **Write `docs/BUSINESS_UNDERSTANDING.md`:**
   - **Problem:** the store manager must decide how much to reorder for each category. Too little means stockouts and lost sales; too much means cash tied up and expired goods
   - **Decision owner and users:** who uses the forecast, and how often
   - **KPIs with formula and target:**
     - stockout rate
     - service level / fill rate
     - holding cost
     - forecast error (MAE, RMSE, MAPE)
   - **KPI tree:** 3 levels (outcome → drivers → leading indicators)
   - **Reorder rule:** explain the stock rule above in business words, and how the real forecast will replace the 28-day average later
   - **CRISP-DM:** a table mapping the 6 phases to our 8 modules
   - **Assumptions and limits:** for example, Kaggle sales are in € and the categories are synthetic
2. **Generate weather** for the 12 states and every day:
   - `temp_c`: a yearly seasonal curve (cold in January, warm in July) + noise, with small differences between states
   - `rain_mm`: random daily rainfall, with more rainy days in autumn
   - `is_rainy` = 1 when `rain_mm` > 1
3. **Write your rows in `docs/DATA_DICTIONARY.md`** for the weather columns

**Output (must have)**

| File | Content |
|:---|:---|
| `docs/BUSINESS_UNDERSTANDING.md` | Problem, users, KPIs, KPI tree, reorder rule, CRISP-DM table, assumptions |
| `reports/figures/business_kpi_tree.png` | KPI tree picture |
| `retail_demand/data/weather.py` | Weather generator |
| `data/interim/weather_daily.parquet` | state, date, temp_c, rain_mm, is_rainy |
| Weather section in `README.md` | Rules, the reason for each, 1–2 check plots |

**Hand-off:** `weather_daily.parquet` → Member 3 (merge) and Member 4 (weather effect)

**Done when:**
- [ ] Every KPI has a formula and a target value
- [ ] Weather covers 12 states × 942 days with no gaps
- [ ] Temperatures look realistic for Germany (about −10 to 35 °C)

---

## Member 2 — Category sales and promotions + data dictionary

**Goal:** split each store's daily sales into the 6 categories, in both € and units, and add the promotion discount.

**Input**

| What | Where |
|:---|:---|
| Daily store sales | `data/raw/train.csv` |
| Store info | `data/raw/store.csv` |
| Categories table | Fixed settings above |

**Tasks**

1. **Save the categories table** → `category_master.csv`
2. **Split `Sales` into categories** for each row of `train.csv`:
   - Multiply `sales_share` by a small seasonal factor and by random noise. For example, skin care is higher in summer and baby care is stable
   - Rescale so the 6 categories always add up to the real `Sales`
   - Closed days → all values 0
3. **Turn € into units:** `units_demand = demand_eur / avg_unit_price_eur`, rounded
4. **Promotion discount:**
   - On `Promo = 1` days, give each category a `discount_pct`: high promo sensitivity 20–30%, medium 10–20%, low 5–10%
   - On promo days, high promo sensitivity categories get a slightly bigger share
   - On other days `discount_pct` = 0
5. **Checks:**
   - The 6 categories add up to `Sales`
   - No negative values
   - The average shares stay close to the table
   - One plot per category
6. **Data dictionary:**
   - Write the rows for your columns
   - At the end, check that every synthetic column from Members 1 and 3 is in the dictionary with name, type, unit, valid range and how it is generated

**First version:** within 2–3 days, push a simple version that uses fixed shares, no seasonality and the real column names. Member 3 can then test on real data early.

**Output (must have)**

| File | Content |
|:---|:---|
| `retail_demand/data/products.py` | Code for tasks 1–4 |
| `data/interim/category_master.csv` | Categories table |
| `data/interim/sales_category_daily.parquet` | store, date, open, category_id, promo, discount_pct, demand_eur, units_demand |
| `docs/DATA_DICTIONARY.md` | Every synthetic column (final check by Member 2) |
| Products section in `README.md` | Rules, the reason for each, check plots |

**Hand-off:** `sales_category_daily.parquet` → Member 3 (stock simulation and merge)

**Done when:**
- [ ] The script runs and creates both files
- [ ] Category sums match `Sales` exactly
- [ ] The data dictionary covers every synthetic column

---

## Member 3 — Suppliers, stock simulation, final merge + repo setup

**Goal:** simulate daily stock and stockouts, join all synthetic data into one table, and add the planned errors.

**Input**

| What | Where |
|:---|:---|
| Stock rule, lead times, error list, file formats | Fixed settings above |
| Category sales | `data/interim/sales_category_daily.parquet` (Member 2). Until it arrives, build with a fake sample |
| Weather | `data/interim/weather_daily.parquet` (Member 1). Until it arrives, build with a fake sample |
| Store → state | `data/raw/store_states.csv` |

**Tasks**

1. **Repo setup (day 1):**
   - Write the top-level `README.md`: project goal, how to run, team
   - Add `requirements.txt`
   - Add all members to the repo
2. **Supplier table:** one supplier per category, with the lead times from the categories table
3. **Stock simulation:**
   - Write a function that takes any table with store, date, category_id, units_demand and applies the stock rule above
   - Test it on a fake sample first, then run it on Member 2's file
4. **Merge:** join sales + inventory + weather (via store → state) into one table
5. **Add errors:**
   - Add exactly the errors in the error table above, with seed 42
   - Save `injected_errors.csv`
6. **Data dictionary:** write the rows for your columns

**Output (must have)**

| File | Content |
|:---|:---|
| `README.md`, `requirements.txt` | Repo front page and package list |
| `retail_demand/data/supply_chain.py` | Supplier table and stock simulation |
| `retail_demand/data/merge.py` | Merge and error injection |
| `data/interim/supplier.csv` | supplier_id, category_id, lead_time_mean_days, lead_time_std_days, late_delivery_prob |
| `data/interim/inventory_daily.parquet` | store, date, category_id, stock_start, units_delivered, units_demand, units_sold, stock_end, is_stockout |
| `data/interim/sales_synthetic_raw.parquet` | Final synthetic table with errors (the file Member 5 cleans) |
| `data/interim/injected_errors.csv` | List of added errors |
| Supply-chain section in `README.md` | Rules, the reason for each, stockout rate per category |

**Hand-off:**
- `sales_synthetic_raw.parquet` → Members 4 and 5
- `injected_errors.csv` → Member 5 (to compare after cleaning)

**Done when:**
- [ ] Every member can clone the repo and run the scripts
- [ ] Stock is never negative before the errors are added
- [ ] The stockout rate looks realistic, for example 2–8% of open days, not 0

---

## Member 4 — EDA + realism check

**Goal:** find the patterns a forecast must capture, and check that the synthetic data behaves like the real data.

**Input**

| What | Where |
|:---|:---|
| Kaggle data | `data/raw/train.csv`, `data/raw/store.csv`, `data/raw/store_states.csv` |
| Synthetic data (part B) | `data/interim/sales_synthetic_raw.parquet`. Until it arrives, build the checks with a fake sample |
| Categories table | Fixed settings above |

**Tasks** (follow the 7-step EDA process from lecture 3.2)

**Part A — Kaggle data**

1. Write 2–4 questions the EDA should answer, linked to the business problem
2. Overview: number of rows, stores and dates, and what one row means
3. Trend: total daily sales, 30-day average, each year compared with the year before
4. Seasonality: day of week, month, day of month, December peak
5. Autocorrelation: ACF/PACF plots (lags 7, 14, 365)
6. Decomposition: trend / seasonal / residual for total sales and for 2–3 example stores
7. Spikes: promo days, holidays, days before Christmas, reopening after a closure
8. Comparisons: store type, assortment, Promo2, state

**Part B — Realism check (this is graded)**

- Write the check code from day 1 with a fake sample; run it when the real file arrives
- Compare the synthetic data with the Kaggle data on:
  - weekly shape
  - promo uplift
  - December peak
- Also check:
  - category shares stay stable
  - weather effect (skin care vs temperature, vitamins vs cold)
  - stockout rate per category

**Output (must have)**

| File | Content |
|:---|:---|
| `notebooks/eda.ipynb` | Parts A and B |
| `reports/figures/` | All plots, numbered (`eda_01_...png`) |
| `README.md` | Questions, key results with numbers, realism check, findings list |

The findings list must have: facts (with numbers), data problems found, what each means for the business, and feature ideas.

**Hand-off:**
- Data problems → Member 5
- Realism problems → Members 1, 2, 3
- Feature ideas → whole team

**Done when:**
- [ ] The notebook runs
- [ ] Every plot answers one of the questions
- [ ] The README includes the decomposition, the ACF and the realism check

> Decomposition and ACF need `statsmodels`. Ask Member 3 to add it to `requirements.txt`.

---

## Member 5 — Data quality + cleaning

**Goal:** make both datasets contain only real, valid demand, and record every change.

**Input**

| What | Where |
|:---|:---|
| Kaggle data | `data/raw/train.csv`, `data/raw/test.csv`, `data/raw/store.csv` |
| Synthetic data (part B) | `data/interim/sales_synthetic_raw.parquet`. Until it arrives, build the cleaning code with a fake sample that has the same errors |
| Error list | Fixed settings above |

**Tasks**

**Part A — Kaggle data**

1. Check quality on the 7 dimensions from lecture 4.1: accuracy, completeness, consistency, timeliness, validity, uniqueness, integrity
2. Fix the known problems:

| Problem | Size |
|:---|:---:|
| `StateHoliday` mixes number 0 and text "0"; `Date` is read as text | 131,072 rows |
| Closed days with Sales = 0 (not real demand) | 172,817 rows |
| Open days with Sales = 0 | 54 rows |
| No records from 2014-07-01 to 2014-12-31 | 180 stores |
| `CompetitionDistance` missing | 3 stores |
| `CompetitionOpenSince` missing | 354 stores |
| `CompetitionOpenSinceYear` = 1900 or 1961 | 2 stores |
| Promo2 fields empty when Promo2 = 0 | 544 stores |
| "Sept" instead of "Sep" in `PromoInterval` | 106 stores |
| `Open` missing in test.csv (store 622) | 11 rows |

**Part B — Synthetic data**

1. Write one cleaning function per error type in the error table, and test them on a fake sample first
2. Run them on the real file:
   - duplicates
   - category labels
   - missing days
   - missing discount
   - negative units
3. Stockout days:
   - sales are low because there was no stock, not because nobody wanted to buy
   - keep the flag `is_stockout`
   - choose one treatment: remove these days from training, or estimate the real demand (for example from a rolling average), and explain why
4. Compare what you found with `injected_errors.csv`

**For every step:** write one row in the cleaning log and show at least one before/after chart.

**Output (must have)**

| File | Content |
|:---|:---|
| `notebooks/cleaning.ipynb` | Parts A and B |
| `reports/figures/` | Quality and before/after charts |
| `README.md` | Quality results, a table of decisions with the reason for each, feature ideas for Module 4 |
| `data/processed/rossmann_clean.parquet` | Clean Kaggle sales joined with store info |
| `data/processed/sales_clean.parquet` | Clean version of `sales_synthetic_raw.parquet` |
| `reports/tables/cleaning_log.csv` | step, problem, rule, rows_affected, value_before, value_after, reason |

**Hand-off:** clean files → whole team (Module 4)

**Done when:**
- [ ] Both clean files are saved
- [ ] No duplicates or invalid values are left
- [ ] Every change is in the log
- [ ] Every injected error was found, or the reason it was missed is explained

---

## Checkpoint 1 checklist

- [ ] `docs/BUSINESS_UNDERSTANDING.md` + `reports/figures/business_kpi_tree.png`
- [ ] `docs/DATA_DICTIONARY.md` (every synthetic column)
- [ ] `retail_demand/data/`: 4 scripts; all files in `data/interim/`
- [ ] `retail_demand/eda/` + `notebooks/eda.ipynb` (incl. decomposition, ACF, realism check)
- [ ] `retail_demand/data/clean_*.py` + `notebooks/cleaning.ipynb`; all files in `data/processed/`
- [ ] Everything pushed to branch `curr`

## Later phases (planned roles)

| Member | Role | Modules 4–8 |
|:---:|:---|:---|
| 1 | ML Engineer – Evaluation | Backtesting, metrics, prediction intervals, reorder quantities, final report lead |
| 2 | Data Engineer | Data pipeline for new data, monitoring data, data dictionary updates |
| 3 | MLOps Lead | API (FastAPI), Streamlit dashboard, cloud deployment, monitoring (Evidently) |
| 4 | Data Analyst | Dashboard charts, insight slides, presentation |
| 5 | ML Engineer – Modeling | Feature engineering, ARIMA/ETS vs LightGBM/XGBoost |
