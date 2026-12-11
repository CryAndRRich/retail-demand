# Realism Check Report

Generated 2026-11-10 11:33 by `python -m eda.run_eda `

| Input | Path |
|---|---|
| raw_dir | `/Users/minhduc/PycharmProjects/PythonProject/retail-demand/data/raw` |
| synthetic_dir | `/Users/minhduc/PycharmProjects/PythonProject/retail-demand/data/synthetic` |
| processed_dir | `/Users/minhduc/PycharmProjects/PythonProject/retail-demand/data/processed` |
| figures_dir | `/Users/minhduc/PycharmProjects/PythonProject/retail-demand/eda/figures` |

Benchmarks: –

Grades: **PASS** = realistic, **WARN** = check by hand / small gap, **FAIL** = must be fixed by the data owner.

## 1. Summary

_No synthetic data found - realism checks were skipped._

## 3. Data quality

38 checks run, 14 not PASS (full list in `REALISM_REPORT_quality.csv`).

| dataset | dimension | check | rows_affected | pct | status | detail |
|---|---|---|---|---|---|---|
| store.csv | completeness | missing `competition_distance` | 3 | 0.2691 | ⚠️ WARN |  |
| store.csv | completeness | missing `competition_open_since_month` | 354 | 31.75 | ⚠️ WARN |  |
| store.csv | completeness | missing `competition_open_since_year` | 354 | 31.75 | ⚠️ WARN |  |
| store.csv | completeness | missing `promo2_since_week` | 544 | 48.79 | ℹ️ INFO |  |
| store.csv | completeness | missing `promo2_since_year` | 544 | 48.79 | ℹ️ INFO |  |
| store.csv | completeness | missing `promo_interval` | 544 | 48.79 | ℹ️ INFO |  |
| store.csv | consistency | Promo2 fields empty when promo2 = 0 (expected, not an error) | 544 | 48.79 | ℹ️ INFO |  |
| store.csv | validity | competition_open_since_year < 1990 | 2 | 0.1794 | ⚠️ WARN | 1961, 1900 |
| store.csv | consistency | 'Sept' instead of 'Sep' in promo_interval | 106 | 9.507 | ⚠️ WARN |  |
| train.csv | consistency | closed days with sales = 0 (not real demand) | 172817 | 16.99 | ℹ️ INFO |  |
| train.csv | accuracy | open (open = 1) but sales = 0 | 54 | 0.0053 | ⚠️ WARN |  |
| train.csv | completeness | stores with missing dates (timeliness/continuity) | 181 | 16.23 | ⚠️ WARN | 2014-07-01..2014-12-31: 180 stores; 2013-01-01..2013-01-01: 1 stores |
| train.csv | completeness | missing store-days in total | 33121 | 3.153 | ⚠️ WARN |  |
| test.csv | completeness | missing `open` | 11 | 0.0268 | ⚠️ WARN | stores: [622] |

## 4. Figures

| # | File | Question | What it shows |
|---|---|---|---|
| 1 | [fig01_sales_distribution.png](figures/fig01_sales_distribution.png) | Q4 | Open-day sales are right-skewed (skew 1.59, p99/p50 2.79); median store CV 0.26. |
| 2 | [fig02_trend_daily_sales.png](figures/fig02_trend_daily_sales.png) | Q1 | Total sales drop in 2014-H2 only because 180 stores have no records; per-store sales grow slowly and peak every December. |
| 3 | [fig03_trend_year_over_year.png](figures/fig03_trend_year_over_year.png) | Q1 | Same-store sales: 2014 vs 2013 = +2.9%; 2015 vs 2014 (Jan-Jul) = +3.2%. |
| 4 | [fig04_seasonality_dow_month_dom.png](figures/fig04_seasonality_dow_month_dom.png) | Q1 | Monday is the strongest open day (1.18), Saturday the weakest (0.84); only 2.5% of stores open on Sunday. December index 1.24. |
| 5 | [fig05_december_peak.png](figures/fig05_december_peak.png) | Q2 | Sales climb through December; 18-23 Dec runs at 1.54x the average day. |
| 6 | [fig06_acf_pacf_total_sales.png](figures/fig06_acf_pacf_total_sales.png) | Q1 | Strong weekly memory: ACF lag 7 = 0.55, lag 14 = 0.73; yearly memory sits at lag 364 = 0.46 (same weekday last year), not lag 365 = 0.01. |
| 7 | [fig07_decomposition_total_weekly.png](figures/fig07_decomposition_total_weekly.png) | Q1 | Weekly seasonal strength 0.68; residual spikes line up with holidays and Christmas. |
| 8 | [fig08_decomposition_total_yearly.png](figures/fig08_decomposition_total_yearly.png) | Q1 | Yearly seasonal component: December peak and a summer dip; trend is flat. |
| 9 | [fig09_decomposition_example_stores.png](figures/fig09_decomposition_example_stores.png) | Q3 | Each store keeps the weekly cycle, but levels and Sunday behaviour differ by type. |
| 10 | [fig10_promo_and_holiday_effects.png](figures/fig10_promo_and_holiday_effects.png) | Q2 | Promo days sell +39% more (median store +41%). The few stores open on holidays sell more than usual. |
| 11 | [fig11_holiday_window_and_reopening.png](figures/fig11_holiday_window_and_reopening.png) | Q2 | Sales jump the day before a holiday and on the first days after a long closure (catch-up demand). |
| 12 | [fig12_store_comparisons.png](figures/fig12_store_comparisons.png) | Q3 | Type b sells most (€10,112/day vs €6,824); Promo2 stores sell -11% vs non-Promo2. |
| 13 | [fig13_state_comparison.png](figures/fig13_state_comparison.png) | Q3 | BE stores sell most (€8,343/day), RP least (€5,777): a 44% gap. |
| 14 | [fig14_store_variance_and_basket.png](figures/fig14_store_variance_and_basket.png) | Q3 | Basket value: type b lowest (€4.9/customer), type d highest (€11.5). Median CV ranges 0.23-0.27 by type. |
