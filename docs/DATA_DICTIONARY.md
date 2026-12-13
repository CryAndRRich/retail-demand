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
| demand_eur | int | € | >= 0; 0 on closed days; the 6 categories sum to `Sales` | `Sales` split by `sales_share` x seasonal factor x noise x promo boost, whole euros (see `data_generation/README.md`) |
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
| units_delivered | int | units | >= 0; 0 on closed days | Monday order (order-up-to rule, see `data_generation/README.md`) arriving after the real lead time; moved to the next open day if it falls on a closed day |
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
| rows_affected | int | rows | 200 - 2,000 | Rows changed, added (duplicate_row) or removed (missing_day) by `data_generation/merge.py` |
| description | text | - | - | How the error was made |
