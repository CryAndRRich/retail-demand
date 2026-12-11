# EDA + Realism Check (Member 4)

**Objective:** find the patterns a 14-day store × category forecast must capture (Part A, Kaggle data), and check that the synthetic FMCG data behaves like real retail data (Part B, realism check).

## How to run

One command runs everything: data quality, Part A, Part B, figures and report.

```bash
# from the repo root
pip install -r eda/requirements.txt

python -m eda.run_eda            # real run: uses data/raw, data/synthetic, data/processed
```

**When the upstream files are ready** (`data/synthetic/sales_synthetic_raw.parquet` from Member 3 and `data/processed/sales_clean.parquet` from Member 5), run the same command again. Part B starts automatically. A full-size run (1,115 stores, ~6.1 M rows per file) takes about 1.5 minutes and needs about 2 GB of RAM.

| Command | What it does |
|---|---|
| `python -m eda.run_eda` | Full run. Part B runs on any upstream files it finds and is skipped (with a warning) if none are there |
| `python -m eda.run_eda --dry-run` | Builds mock upstream data in `eda/.mock_upstream/` and writes everything to `eda/_dryrun/` (both git-ignored). It never touches `data/` |
| `python -m eda.run_eda --strict` | Exit code 1 if any realism check FAILs (useful before a push) |
| `python -m eda.run_eda --sample-stores 100` | Faster run on 100 random stores (seed 42) |
| `python -m pytest eda/tests -q` | 17 tests: the checks PASS on good data and FAIL on broken data |
| `jupyter nbconvert --execute --to notebook --inplace eda/EDA.ipynb` | Runs the notebook (dry run is automatic while Member 3's file is missing) |

All paths are options: `--raw-dir --processed-dir --synthetic-dir --figures-dir --report-path`.

Part B also starts early. If only Member 2's `sales_category_daily.parquet` exists, it is joined with `inventory_daily` / `weather_daily` when those exist, and checked.

## Files

| File | Content |
|---|---|
| `EDA.ipynb` | Parts A and B with all figures and tables (calls the modules below) |
| `run_eda.py` | Command-line runner |
| `quality.py` | Data quality checks (lecture 4.1 dimensions), schema checks, injected errors vs detected |
| `kaggle_eda.py` | Part A: overview, trend, seasonality, ACF/PACF, decomposition, spikes, comparisons |
| `realism.py` | Part B: about 43 realism checks, graded PASS / WARN / FAIL |
| `report.py` | Writes `REALISM_REPORT.md` + `.json` (+ `_checks.csv`, `_quality.csv`, git-ignored by the `*.csv` rule) |
| `mock_data.py` | Mock upstream files with the exact WORK_SPLIT names and columns (dry run only) |
| `config.py` | Fixed settings, file schemas, frozen Kaggle benchmarks, all thresholds |
| `figures/` | `fig01_...png` to `figNN_...png`, numbered in run order |

## Data

| Input | Rows | Used for |
|---|---|---|
| `data/raw/train.csv` + `store.csv` + `store_states.csv` | 1,017,209 | Part A, and benchmarks for Part B |
| `data/synthetic/sales_synthetic_raw.parquet` (Member 3) | ~6.1 M expected | Part B (with injected errors) |
| `data/processed/sales_clean.parquet` (Member 5) | ~6.1 M expected | Part B on clean data, plus a check that no errors are left |
| `data/synthetic/weather_daily.parquet`, `category_master.csv`, `injected_errors.csv` | – | weather checks, table checks, error comparison |

One Kaggle row = **one store on one day** (open or closed). There are 1,115 stores and 942 days (2013-01-01 to 2015-07-31). 844,392 rows are open days and 172,817 are closed days.

## Questions

| # | Question | Business link |
|---|---|---|
| Q1 | Which weekly and yearly patterns must a 14-day store forecast capture? | Orders go out every Monday for lead time + 7 days |
| Q2 | How large are promotion, holiday and Christmas effects, and what causes spikes? | Unforecast spikes cause stockouts |
| Q3 | How different are stores (type, assortment, Promo2, state, competition)? | One model for all stores, or store features? |
| Q4 | Which data problems would break a forecast or the reorder rule? | Hand-off to cleaning (Member 5) |
| Q5 | Does the synthetic category data behave like real retail data? | The graded realism check |

## Part A: key results (Kaggle, real data)

All numbers use open days with sales > 0 unless stated otherwise.

**Trend (Q1), fig02–03**
- Same-store sales (934 stores with complete data) grow slowly: **+2.9 %** in 2014 vs 2013, and **+3.2 %** in Jan–Jul 2015 vs Jan–Jul 2014.
- Total sales drop in 2014-H2 **only because 180 stores have no records** from 2014-07-01 to 2014-12-31. Mean sales per reporting store do not drop.

**Seasonality (Q1, Q2), fig04–05**
- Day of week index: Mon **1.18**, Tue 1.02, Wed 0.97, Thu 0.97, Fri 1.02, Sat **0.84**. Only **2.5 %** of store-days on Sunday are open (33 stores). Those stores sell 1.18× the average.
- December index **1.24**. The days of 18–23 Dec run at **1.54×** the average day. The other months stay within 0.94–1.03.
- Day of month: peaks at the start of the month (day 1 ≈ 1.16) and end of the month (day 30 = **1.20**); the low point is day 24 (**0.85**). This looks like a payday effect.

**Autocorrelation (Q1), fig06**
- Over all days (closed = 0): ACF lag 7 = **0.55**, lag 14 = **0.73**, lag 28 = 0.70, lag 1 = −0.03.
- **Lag 14 > lag 7** because `Promo` runs every other week. A 14-day forecast needs the promo calendar, not only lag 7.
- Yearly memory is at lag **364 = 0.46** (same weekday last year). Lag 365 = 0.01, so a yearly feature must be aligned on weekday.
- PACF: significant spikes at 7, 14, 21, 28. Negative at lags 5–10.

**Decomposition (Q1, Q3), fig07–09**
- STL (period 7) of mean daily sales per store: seasonal strength **0.68**, trend strength 0.17.
- Weekly data, 52-week classical decomposition: yearly seasonal strength **0.82**, trend strength **0.03** (almost no trend).
- Example stores: store 260 (type a) is dominated by the weekly cycle (seasonal strength 0.78). Store 769 (type b, open on Sundays) has a strong upward trend (trend strength 0.66, ~€7.5k → €12k/day). Store 613 (type c) has sharp December trend peaks.

**Spikes (Q2), fig10–11**
- Promo uplift **+38.8 %** (median store +40.6 %). Uplift is largest on Monday (**+57 %**) and smallest on Friday (+22 %).
- The few stores open on state holidays sell more: public holiday 1.22×, Easter 1.42×, Christmas 1.40×. School holidays add **+4.4 %**.
- The day before and the day after a public holiday sell **1.11×** and **1.13×** the store mean.
- **Reopening after a closure of 3+ days:** day 1 = **1.42×**, peak on day 3 = **1.71×**, still 1.29× on day 7 (97 events). This is catch-up demand.
- 2,763 store-days are robust outliers (robust z > 5 vs the same store and weekday). **63 %** of them are explained by promo, December or reopening.

**Comparisons (Q3), fig12–14**
- Store type b: **€10,112/day** (17 stores). Types a, c and d: €6,824–6,918. Type b has the smallest basket (**€4.9 per customer**); type d has the largest (€11.5).
- Assortment: b (extra) €8,558, c (extended) €7,296, a (basic) €6,597.
- Promo2 stores sell **−11 %** vs non-Promo2 stores (€6,551 vs €7,338).
- State: BE **€8,343** vs RP **€5,777** per store-day, a 44 % gap.
- Competition distance has almost no link to sales (Spearman **−0.03**). Stores < 0.5 km from a competitor even sell the most (€7,583, city centres).
- Day-to-day variability (median CV per store) is 0.26 overall and 0.23–0.27 by type.

**Distribution (Q4), fig01:** right-skewed (skew **1.59**, kurtosis 4.85, p99/p50 = **2.79**).

## Part B: realism check (Q5)

The suite compares the synthetic data with the Kaggle data **of the same stores**. The three required comparisons are weekly shape, promo uplift and December peak. It also checks category shares, the weather effect, stockout rate per category, ACF, distribution shape, synthetic artifacts (flatlines, impossible spikes, series that are too smooth) and discount elasticity. Every check has a written rule and a threshold, all in `config.py`.

| Group | Main checks | Rule for PASS |
|---|---|---|
| consistency | 6 categories add up to Kaggle `Sales`; zero demand when `open = 0` | ≥ 99.9 % of store-days within €1; 0 rows |
| temporal | weekly shape; promo uplift total, per category and ordered by sensitivity; December peak; ACF lags 1/7/14/28; Sat/weekday ratio | max index diff ≤ 0.08; uplift within ±25 % of Kaggle; Dec diff ≤ 0.05; ACF diff ≤ 0.15 |
| distribution | zero-inflation; CV vs Kaggle; skew and p99/p50 | ≤ 1 % zeros on open days; CV ratio 0.8–2.0 |
| artifacts | flatlines ≥ 7 days; robust z > 10 spikes; diff-std / level-std; constant series | ≤ 0.1 %; ≤ 0.1 %; ≥ 50 % of Kaggle's 1.04 |
| category | shares vs table; monthly stability; skin care summer > winter, vitamins winter > summer | max diff ≤ 0.02; std ≤ 0.02 |
| weather | skin care vs temperature (also within the same month); vitamins vs cold and rain; 12 states × 942 days; −10 to 35 °C | corr ≥ 0.10 in the right direction |
| inventory | stockout rate per category; lost sales; stock never negative; stock cover | 2–8 % of open days |
| price | discount ranges by sensitivity; no discount off-promo; negative elasticity; deeper discount → more units | elasticity between −6 and −0.5 |

**Status: waiting for the real files.** Results will be written to [`REALISM_REPORT.md`](REALISM_REPORT.md) and `REALISM_REPORT.json`, with the scorecard figure in `figures/`. The report has a hand-off table that names the member who owns each WARN/FAIL.

**Dry run on mock data:** with 40 stores, 39 PASS, 4 WARN and 0 FAIL on each of `sales_synthetic_raw` and `sales_clean`. With all 1,115 stores and the exact WORK_SPLIT error counts, 40 PASS, 3 WARN and 0 FAIL, and all 5 error types were detected with the exact count (1,000 / 2,000 / 500 / 1,000 / 200). The WARNs come from how the mock was built (for example, the mock's discount depth is random), which shows the checks catch these issues. The tests check that flat series, demand on closed days, negative promo effects, reversed weather effects and missing stockouts each give a FAIL.

## Findings list

### Facts (with numbers)
1. Weekly cycle is the strongest pattern: Mon 1.18 → Sat 0.84; ACF lag 7 = 0.55, lag 14 = 0.73.
2. Promotions add +39 % (+57 % on Mondays). Promo runs every other week, so lag 14 > lag 7.
3. December: +24 % for the month, +54 % on 18–23 Dec.
4. Almost no long-term trend (+3 % per year, trend strength 0.03 on weekly data).
5. Reopening after a closure of 3+ days gives 1.4–1.7× sales for about a week.
6. Store type b and state BE are the high-volume segments; Promo2 stores sell 11 % less.

### Data problems (hand-off to Member 5)
| Problem | Size | Suggested treatment |
|---|---|---|
| No records 2014-07-01..2014-12-31 | 180 stores (33,120 store-days) + store 988 missing 2013-01-01 | Do not treat as zero sales; keep as missing or train on complete periods. Totals over time must be per store |
| Closed days with Sales = 0 | 172,817 rows | Not demand: exclude from error metrics or flag |
| Open days with Sales = 0 | 54 rows | Likely data errors, treat as missing |
| `StateHoliday` mixes `0` and `"0"` | whole column | Read as text |
| `CompetitionDistance` missing | 3 stores | Impute (e.g. median) and add a missing flag |
| `CompetitionOpenSince*` missing | 354 stores | Missing flag; 1900 and 1961 values (2 stores) are suspicious |
| `PromoInterval` uses "Sept" | 106 stores | Normalise to "Sep" |
| `Open` missing in test.csv | 11 rows (store 622, all Mon–Sat) | Assume open: every other Mon–Sat day of store 622 in test.csv is open |

### What it means for the business
- **Order quantities must follow the weekday mix and the promo calendar.** A 28-day average (the current reorder rule) under-orders before promo weeks and before Christmas, which causes stockouts exactly when demand is highest.
- **December needs its own safety stock.** Demand is +24 % for the month and +54 % in the last week before Christmas.
- **After a closure (e.g. a renovation), plan extra stock** for about a week.
- Segment-level planning (store type b, state) matters more than competition distance.

### Feature ideas (for Module 4)
- Calendar: `day_of_week`, `day_of_month` (payday effect), `week_of_year`, `is_december`, `days_to_christmas`
- Promo: `promo`, `promo_lag_7`, `promo_lead_7` (promo next week), `promo2_active` (from `PromoInterval` + month), `discount_pct`
- Holidays: `state_holiday`, `school_holiday`, `days_before_holiday`, `days_after_holiday`
- Closure: `days_since_reopen` (capped at 7), `closed_yesterday`, `closed_tomorrow`
- Lags: lag 7, 14, 28 and **lag 364** (same weekday last year); rolling mean/std over 7 and 28 days
- Store: `store_type`, `assortment`, `state`, `competition_distance` (log + missing flag), `opens_sunday`
- Category (synthetic): `category_id`, `temp_c` (skin care, vitamins), `is_rainy` (vitamins), `is_stockout` (exclude or correct, see Member 5)

## Decisions

| Decision | Reason |
|---|---|
| Benchmarks use Kaggle **for the same stores** as the synthetic file | a fair comparison when the synthetic file covers a subset |
| Realism signal checks run after dropping exact duplicates, bad labels and negative units | injected errors are counted separately in data quality; they should not hide the generated behaviour |
| ACF uses the full calendar (missing days = NaN) | dropping Sundays would make "lag 7" mean 8 days |
| Category ACF is graded WARN at most | a category with its own seasonality (vitamins in winter) may legitimately differ from store totals |
| Weather is tested both raw and **within the same store-month** | separates a real weather effect from normal seasonality |
| Stock balance accepts `stock_start` before or after the delivery | WORK_SPLIT does not fix this convention; the report says which one the data uses |
| Frozen benchmarks in `config.py` | the realism check still works if `train.csv` is not present |
| Figures go to `eda/figures/` | as required by WORK_SPLIT; use `--figures-dir docs/figures` for the shared folder |
