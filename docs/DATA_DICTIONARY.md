# Data dictionary

Every table the pipeline builds, with the type, unit, valid range and origin of each column. Row counts and ranges are from the full run of 2026-12-17, seed 42.

| File | Folder | Content | Rows | In git |
|---|---|---|---|---|
| `category_master.csv` | `data/interim/` | category attributes | 6 | yes |
| `sales_category_daily.parquet` | `data/interim/` | demand per category, promo and discount | 6,103,254 | no |
| `weather_daily.parquet` | `data/interim/` | weather per state | 11,304 | no |
| `supplier.csv` | `data/interim/` | lead time per category | 6 | yes |
| `inventory_daily.parquet` | `data/interim/` | simulated stock, deliveries and stockouts | 6,103,254 | no |
| `sales_synthetic_raw.parquet` | `data/interim/` | all of the above joined, with injected errors | 6,103,754 | no |
| `injected_errors.csv` | `data/interim/` | list of the injected errors | 5 | yes |
| `rossmann_clean.parquet` | `data/processed/` | cleaned real sales with store attributes | 1,017,209 | no |
| `sales_clean.parquet` | `data/processed/` | cleaned synthetic table | 6,103,254 | no |
| `features.parquet` | `data/processed/` | model features and target | 5,066,352 | no |

The files that are not in git are rebuilt by `python run_pipeline.py`. The fixed category table and the error list are in `retail_demand/config.py`.

## category_master.csv - one row per category, 6 rows

| Column | Type | Unit | Valid range | How it is made |
|---|---|---|---|---|
| category_id | text | - | baby_care, hair_body_care, skin_care_cosmetics, household_cleaning, food_drinks, health_vitamins | Fixed table |
| sales_share | float | share of sales | 0.10 - 0.25, sums to 1 | Fixed table |
| avg_unit_price_eur | float | EUR per unit | 2.5 - 8.0 | Fixed table |
| shelf_life_days | int | days | 120 - 1095 | Fixed table |
| is_perishable | int | - | 0 or 1 | 1 when the shelf life is under 180 days (only food_drinks) |
| weather_sensitivity | text | - | low, medium, high | Fixed table |
| promo_sensitivity | text | - | low, medium, high | Fixed table |
| lead_time_mean_days | int | days | 2 - 6 | Fixed table |

## sales_category_daily.parquet - one row per store x date x category, 6,103,254 rows

| Column | Type | Unit | Valid range | How it is made |
|---|---|---|---|---|
| store | int | store id | 1 - 1115 | `Store` in `train.csv` |
| date | text | `YYYY-MM-DD` | 2013-01-01 - 2015-07-31 | `Date` in `train.csv` |
| open | int | - | 0 or 1 | `Open` in `train.csv`, 0 when the store is closed |
| category_id | text | - | the 6 categories | One row per category for each store and day |
| promo | int | - | 0 or 1 | `Promo` in `train.csv` |
| discount_pct | float | % of price | high 20 - 30, medium 10 - 20, low 5 - 10, and 0 without promo | Uniform random draw in the range of the promo sensitivity, 1 decimal |
| demand_eur | int | EUR | >= 0, 0 on closed days | `Sales` split by share x season x noise x promo boost, the 6 categories add up to `Sales` |
| units_demand | int | units | >= 0, 0 on closed days | `demand_eur / avg_unit_price_eur`, rounded. True demand, not limited by stock |

## weather_daily.parquet - one row per state x date, 11,304 rows

| Column | Type | Unit | Valid range | How it is made |
|---|---|---|---|---|
| state | text | state code | 12 codes, `HB,NI` is one code | `State` in `store_states.csv` |
| date | text | `YYYY-MM-DD` | 2013-01-01 - 2015-07-31 | All 942 days, no gaps |
| temp_c | float | C | -10.0 - 35.0 | Yearly cosine (mean 9.5, amplitude 9.5, peak in mid-July) + state offset + AR(1) noise, 1 decimal. Highest value 27.5 |
| rain_mm | float | mm | 0.0 - 60.0 | Rainy days drawn with a probability of 39% +/- 10%, highest in autumn, amount `1.1 + Gamma(1.3, 4.5)`. Other days are 0 or a drizzle under 1 mm. Highest value 38.8 |
| is_rainy | int | - | 0 or 1 | 1 when `rain_mm` > 1.0 |

## supplier.csv - one row per category, 6 rows

| Column | Type | Unit | Valid range | How it is made |
|---|---|---|---|---|
| supplier_id | text | - | SUP01 - SUP06 | One supplier per category |
| category_id | text | - | the 6 categories | From `category_master.csv` |
| lead_time_mean_days | int | days | 2 - 6 | From `category_master.csv` |
| lead_time_std_days | float | days | 0.82 | Std of a lead time that is one day shorter, equal or one day longer with equal chance |
| late_delivery_prob | float | share of orders | 0.05 | Fixed. A late order arrives 3 days later |

## inventory_daily.parquet - one row per store x date x category, 6,103,254 rows

Same rows as `sales_category_daily.parquet`. Stock follows the current ordering rule in `BUSINESS_UNDERSTANDING.md`.

| Column | Type | Unit | Valid range | How it is made |
|---|---|---|---|---|
| store, date, category_id | key | - | as in `sales_category_daily.parquet` | Copied |
| stock_start | int | units | >= 0 | `stock_end` of the previous record. First day: 14 days of average demand |
| units_delivered | int | units | >= 0, 0 on closed days | Monday order that arrives after the real lead time, moved to the next open day if needed |
| units_demand | int | units | >= 0 | Copied, not limited by stock |
| units_sold | int | units | 0 up to `units_demand` | The smaller of `units_demand` and `stock_start + units_delivered` |
| stock_end | int | units | >= 0 | `stock_start + units_delivered` minus `units_sold` |
| is_stockout | int | - | 0 or 1 | 1 when `units_sold` < `units_demand` |

## sales_synthetic_raw.parquet - one row per store x date x category plus errors, 6,103,754 rows

The columns of the sales, inventory and weather tables, 17 in total, joined on store, date, category and state. The table holds the errors of `injected_errors.csv` on purpose: some discounts are empty, some `units_sold` are negative, some category names are misspelled, some rows are copied and some are missing.

| Column | Type | Unit | Valid range | How it is made |
|---|---|---|---|---|
| state | text | state code | 12 codes | From `store_states.csv` by store |

## injected_errors.csv - one row per error type, 5 rows

| Column | Type | Unit | Valid range | How it is made |
|---|---|---|---|---|
| error_type | text | - | duplicate_row, category_label, missing_day, missing_discount, negative_units | Fixed list |
| rows_affected | int | rows | 200 - 2000 | Rows changed, added or removed |
| description | text | - | - | How the error was made |

## rossmann_clean.parquet - one row per store x date, 1,017,209 rows

Columns of `train.csv` and `store.csv` in snake_case, plus `state` and the flags below. Steps A01-A12 in `reports/tables/cleaning_log.csv`.

| Column | Type | Unit | Valid range | How it is made |
|---|---|---|---|---|
| demand_not_observed | int | - | 0 or 1 | 1 on closed days, where sales of 0 say nothing about demand |
| open_zero_sales | int | - | 0 or 1 | 1 when the store is open but sells nothing (54 rows) |
| days_missing | int | days | 0 - 184 | Days without a record. 180 stores miss 2014-07-01 to 2014-12-31, 1 store misses 1 day |
| competition_distance_imputed | int | - | 0 or 1 | 1 when an empty distance was filled with the median |
| competition_open_unknown | int | - | 0 or 1 | 1 when the opening date of the competitor is unknown |

## sales_clean.parquet - one row per store x date x category, 6,103,254 rows

The 17 columns of `sales_synthetic_raw.parquet` after steps B01-B06 in `reports/tables/cleaning_log.csv`, plus these flags:

| Column | Type | Unit | Valid range | How it is made |
|---|---|---|---|---|
| inventory_missing | int | - | 0 or 1 | 1 on the 500 rebuilt rows. Demand is store sales minus the other 5 categories, stock columns are empty |
| discount_imputed | int | - | 0 or 1 | 1 when an empty discount was filled with the promo-day median of the store and category |
| units_sold_fixed | int | - | 0 or 1 | 1 when a negative value was made positive and the stock balance then held |
| label_fixed | int | - | 0 or 1 | 1 when the category name was repaired |

## features.parquet - one row per store x category x open day, 5,066,352 rows

`future.parquet` has the same columns for 2015-08-01 to 2015-08-14 and the 856 stores in `test.csv`, with empty demand. Demand features use only days up to t - 14 and skip stockout days.

| Column | Type | Unit | Valid range | How it is made |
|---|---|---|---|---|
| target | float | units | >= 0 | `units_demand` of the day |
| train_ok | int | - | 0 or 1 | 1 when the row can be a training target: no stockout and demand > 0 |
| date, category_id, units_demand, units_sold, is_stockout | - | - | as in `sales_clean.parquet` | Copied for scoring, not model inputs |
| store, category, state, store_type, assortment, state_holiday | category | - | - | Native LightGBM categoricals |
| dow, day_of_month, week_of_year, month, day_of_year | float | - | dow is 0 (Monday) - 6 | From `date` |
| days_to_christmas | float | days | 0 - 31 | Days until 25 December, 31 when further away |
| promo, discount_pct | float | flag, % | 0 or 1, 0 - 30 | Promo plan, known in advance |
| promo_day_in_run | float | days | 0 - 5 | Day number in the current promo, 0 without promo |
| promo_last_week, promo_next_week | float | - | 0 or 1 | Promo 7 days before and after |
| school_holiday, holiday_yesterday, holiday_tomorrow | float | - | 0 or 1 | Holiday calendar |
| holidays_this_week | float | days | 0 - 2 | Public holidays in the calendar week |
| closed_yesterday, closed_tomorrow | float | - | 0 or 1 | Opening plan |
| days_since_reopen, days_before_closure | float | days | 0 - 14, capped | Distance to a closure of 3 or more days |
| promo2_month | float | - | 0 or 1 | 1 when the long-running promotion Promo2 restarts in this month |
| promo2_weeks | float | weeks | 0 - 313 | Weeks since Promo2 started |
| competition_known | float | - | 0 or 1 | 1 when the opening date of the competitor is known |
| log_competition_distance | float | log of metres | 3.0 - 11.2 | `log(1 + competition_distance)` |
| competition_open_months | float | months | 0 - 302 | Months since the competitor opened |
| price, is_perishable, shelf_life_days, lead_time | float | mixed | as in `category_master.csv` | Category attributes |
| weather_sensitivity, promo_sensitivity | float | - | 0, 1 or 2 | low, medium, high |
| temp_normal, rain_normal | float | C, share of days | -1.5 - 20.1, 0.22 - 0.65 | State x month mean up to 2015-05-31, because the weather is not known 14 days ahead |
| lag_14, lag_21, lag_28, lag_35, lag_364 | float | units | >= 0 | Demand that many days before, on the same weekday |
| roll_mean_7, roll_mean_28, roll_mean_91 | float | units | >= 0 | Mean demand of the window that ends at t - 14 |
| roll_std_28 | float | units | >= 0 | Std of demand in the same 28-day window |
| dow_mean_8w | float | units | >= 0 | Mean demand of the same weekday in the 8 weeks that end at t - 14 |
| promo_ratio_91 | float | ratio | 0.16 - 6.71 | Mean demand on promo days / mean demand on other days, 91 days that end at t - 14 |
