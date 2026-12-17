# Data Dictionary

## category_master.csv - one row per category, 6 rows

| Column | Type | Unit | Valid range | How it is generated |
|:---|:---|:---|:---|:---|
| category_id | text | - | 6 values: baby_care, hair_body_care, skin_care_cosmetics, household_cleaning, food_drinks, health_vitamins | Fixed table in `docs/WORK_SPLIT.md` |
| sales_share | float | share of Sales | 0.10 - 0.25, sums to 1 | Fixed table |
| avg_unit_price_eur | float | € per unit | 2.5 - 8.0 | Fixed table |
| shelf_life_days | int | days | 120 - 1095 | Fixed table |
| is_perishable | int (0/1) | - | 0 or 1 | 1 when shelf life is under 180 days (only food_drinks) |
| weather_sensitivity | text | - | low / medium / high | Fixed table |
| promo_sensitivity | text | - | low / medium / high | Fixed table |
| lead_time_mean_days | int | days | 2 - 6 | Fixed table |

## sales_category_daily.parquet - one row per store x date x category, 6,103,254 rows

| Column | Type | Unit | Valid range | How it is generated |
|:---|:---|:---|:---|:---|
| store | int | store id | 1 - 1115 | From `train.csv` `Store` |
| date | text | `YYYY-MM-DD` | 2013-01-01 - 2015-07-31 | From `train.csv` `Date` |
| open | int (0/1) | - | 0 or 1 | From `train.csv` `Open`. 0 = closed |
| category_id | text | - | the 6 values of `category_master.csv` | One row per category for each store-day |
| promo | int (0/1) | - | 0 or 1 | From `train.csv` `Promo` |
| discount_pct | float | % of price | 0 when promo = 0; with promo = 1: high 20-30, medium 10-20, low 5-10 | Random uniform in the range of the category's `promo_sensitivity` (seed 42), 1 decimal |
| demand_eur | int | € | >= 0; 0 on closed days; the 6 categories sum to `Sales` | `Sales` split by `sales_share` x seasonal factor x noise x promo boost, whole euros (see `retail_demand/data/products.py`) |
| units_demand | int | units | >= 0; 0 on closed days | `round(demand_eur / avg_unit_price_eur)`. Real demand: not limited by stock |

## weather_daily.parquet - one row per state x date, 11,304 rows

| Column | Type | Unit | Valid range | How it is generated |
|:---|:---|:---|:---|:---|
| state | text | state code | 12 German state codes from `store_states.csv` (`BE`, `BW`, `BY`, `HB,NI`, `HE`, `HH`, `NW`, `RP`, `SH`, `SN`, `ST`, `TH`) | Sorted unique values of `data/raw/store_states.csv` `State` |
| date | text | `YYYY-MM-DD` | 2013-01-01 - 2015-07-31 (942 calendar days, no gaps) | Daily calendar range covering all dates in `train.csv` |
| temp_c | float | °C | -10.0 - 35.0 (generated range: -10.0 to 27.5 °C) | Seasonal cosine curve (mean 9.5 °C, amplitude 9.5 °C, peak mid-July, trough mid-January) + state climate offset + shared national & local AR(1) weather noise (seed 42), clipped to [-10, 35] °C, 1 decimal |
| rain_mm | float | mm | 0.0 - 60.0 (generated range: 0.0 to 38.8 mm) | Bernoulli rainy-day draw with autumn-peaking probability (base 39% ± 10%, peak Nov 1 + state offset); rainy days draw `1.1 + Gamma(1.3, 4.5)` mm; non-rainy days are 0.0 mm (85%) or light drizzle 0.1–0.9 mm (15%), seed 42, 1 decimal |
| is_rainy | int (0/1) | - | 0 or 1 | `1` when `rain_mm > 1.0`, else `0` |

## supplier.csv - one row per category, 6 rows

| Column | Type | Unit | Valid range | How it is generated |
|:---|:---|:---|:---|:---|
| supplier_id | text | - | SUP01 - SUP06 | One supplier per category, in the order of `category_master.csv` |
| category_id | text | - | the 6 values of `category_master.csv` | Copied from `category_master.csv` |
| lead_time_mean_days | int | days | 2 - 6 | Copied from `category_master.csv` |
| lead_time_std_days | float | days | 0.82 | Std of the +/- 1 day jitter (L - 1, L, L + 1 with equal chance) |
| late_delivery_prob | float | share of orders | 0.05 | Fixed: 5% of orders arrive 3 days late |

## inventory_daily.parquet - one row per store x date x category, 6,103,254 rows

| Column | Type | Unit | Valid range | How it is generated |
|:---|:---|:---|:---|:---|
| store | int | store id | 1 - 1115 | Same rows as `sales_category_daily.parquet` |
| date | text | `YYYY-MM-DD` | 2013-01-01 - 2015-07-31 | Same rows as `sales_category_daily.parquet` |
| category_id | text | - | the 6 values of `category_master.csv` | Same rows as `sales_category_daily.parquet` |
| stock_start | int | units | >= 0 | Stock in the morning, before the delivery = `stock_end` of the previous day with records. First day: 14 x average daily demand of the first 28 days |
| units_delivered | int | units | >= 0; 0 on closed days | Monday order (order-up-to rule, see `retail_demand/data/supply_chain.py`) arriving after the real lead time; moved to the next open day if it falls on a closed day |
| units_demand | int | units | >= 0 | Copied from `sales_category_daily.parquet`. Real demand, not limited by stock |
| units_sold | int | units | 0 - `units_demand` | `min(units_demand, stock_start + units_delivered)` |
| stock_end | int | units | >= 0 | `stock_start + units_delivered - units_sold` |
| is_stockout | int (0/1) | - | 0 or 1 | 1 when `units_sold < units_demand` |

## sales_synthetic_raw.parquet - final synthetic table with errors, 6,103,754 rows

All columns of `sales_category_daily.parquet`, `inventory_daily.parquet` and `weather_daily.parquet`, joined on store / date / category_id / state, plus:

| Column | Type | Unit | Valid range | How it is generated |
|:---|:---|:---|:---|:---|
| state | text | state code | 12 codes, including "HB,NI" | From `data/raw/store_states.csv` by store |

Planned errors are in this file on purpose (see `injected_errors.csv`): `discount_pct` can be empty, `units_sold` can be negative, `category_id` can have other spellings, some rows are copied and some are missing.

## injected_errors.csv - one row per error type, 5 rows

| Column | Type | Unit | Valid range | How it is generated |
|:---|:---|:---|:---|:---|
| error_type | text | - | duplicate_row, category_label, missing_day, missing_discount, negative_units | Error table in `docs/WORK_SPLIT.md` |
| rows_affected | int | rows | 200 - 2,000 | Rows changed, added (duplicate_row) or removed (missing_day) by `retail_demand/data/merge.py` |
| description | text | - | - | How the error was made |

## rossmann_clean.parquet - cleaned Kaggle train.csv joined with store.csv, 1,017,209 rows

Columns of `train.csv` and `store.csv` in snake_case (`store`, `date`, `sales`, `customers`, `open`, `promo`, `state_holiday`, `school_holiday`, `store_type`, `assortment`, `competition_*`, `promo2*`, `promo_interval`), plus `state` and these flags. Steps A01-A12 in `cleaning_log.csv`.

| Column | Type | Unit | Valid range | How it is made |
|:---|:---|:---|:---|:---|
| demand_not_observed | int (0/1) | - | 0 or 1 | 1 on closed days: Sales 0 is not demand |
| open_zero_sales | int (0/1) | - | 0 or 1 | 1 when the store is open but Sales = 0 (54 rows) |
| days_missing | int | days | 0 - 184 | Days without a record for the store (180 stores miss 2014-07-01..12-31, 1 store misses 1 day) |
| competition_distance_imputed | int (0/1) | - | 0 or 1 | 1 when the distance was empty and filled with the median |
| competition_open_unknown | int (0/1) | - | 0 or 1 | 1 when the competitor opening date is empty |

## sales_clean.parquet - cleaned synthetic table, 6,103,254 rows

The 17 columns of `sales_synthetic_raw.parquet` after steps B01-B06 in `cleaning_log.csv`, plus these flags:

| Column | Type | Unit | Valid range | How it is made |
|:---|:---|:---|:---|:---|
| inventory_missing | int (0/1) | - | 0 or 1 | 1 on rows rebuilt for a missing day: demand from Kaggle Sales minus the other 5 categories, stock columns left empty |
| discount_imputed | int (0/1) | - | 0 or 1 | 1 when an empty discount was filled with the store-category median of promo-day discounts |
| units_sold_fixed | int (0/1) | - | 0 or 1 | 1 when a negative `units_sold` was turned positive and the stock balance then held |
| label_fixed | int (0/1) | - | 0 or 1 | 1 when the category label was trimmed / lower-cased back to one of the 6 ids |

## features.parquet - model table, one row per store x category x open day, 5,066,352 rows

Built by `retail_demand/features.py` (`data/processed/`, not in git). `future.parquet` has the same columns for the 14 days after 2015-07-31 (856 stores in Kaggle `test.csv`, demand empty).
All demand features use only days up to t - 14 (forecast horizon 14 days) and skip stockout days (censored demand).

| Column | Type | Unit | Valid range | How it is made |
|:---|:---|:---|:---|:---|
| target | float | units | >= 0 | `units_demand` of the day |
| train_ok | int (0/1) | - | 0 or 1 | 1 when the row can be a training target: no stockout and demand > 0 |
| store, category, state, store_type, assortment, state_holiday | category | - | Kaggle / category values | Native LightGBM categoricals |
| dow, day_of_month, week_of_year, month, day_of_year | float | - | calendar | From `date` |
| days_to_christmas | float | days | 0 - 31 | Days until 25 December when 0-30, else 31 |
| promo, discount_pct | float | -, % | 0/1, 0 - 30 | Promo plan (known in advance) |
| promo_day_in_run | float | days | 0 - 5 | Day number inside the current promo run, 0 without promo |
| promo_last_week, promo_next_week | float | - | 0 or 1 | Promo on the same weekday 7 days before / after |
| school_holiday, holiday_yesterday, holiday_tomorrow | float | - | 0 or 1 | Holiday calendar |
| holidays_this_week | float | days | 0 - 2 | Public holidays in the same calendar week |
| closed_yesterday, closed_tomorrow | float | - | 0 or 1 | Opening plan |
| days_since_reopen, days_before_closure | float | days | 0 - 14 (capped) | Distance to a closure of 3+ days (refurbishment) |
| promo2_month | float | - | 0 or 1 | 1 when the month is in the store's `promo_interval` and Promo2 has started |
| promo2_weeks | float | weeks | >= 0 | Weeks since Promo2 started |
| log_competition_distance, competition_known, competition_open_months | float | log m, -, months | - | From store.csv |
| price, is_perishable, shelf_life_days, weather_sensitivity, promo_sensitivity, lead_time | float | - | category table | Category attributes (sensitivity low/medium/high = 0/1/2) |
| temp_normal, rain_normal | float | °C, share | - | State x month mean of temperature and rainy days, development period only (weather is not known 14 days ahead) |
| lag_14, lag_21, lag_28, lag_35, lag_364 | float | units | >= 0 | Demand k days before (same weekday) |
| roll_mean_7, roll_mean_28, roll_mean_91 | float | units | >= 0 | Mean demand of the window ending at t - 14 |
| roll_std_28 | float | units | >= 0 | Std of demand, same 28-day window |
| dow_mean_8w | float | units | >= 0 | Mean demand of the same weekday over 8 weeks ending at t - 14 |
| promo_ratio_91 | float | ratio | > 0 | Mean promo-day demand / mean non-promo demand over 91 days ending at t - 14 |
