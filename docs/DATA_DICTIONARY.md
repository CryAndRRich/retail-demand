# Data Dictionary

Synthetic columns. Rows for Member 1 (weather) and Member 3 (supply chain, merge) are added by them. Member 2 does the final completeness check at the end.

## category_master.csv (Member 2) - one row per category, 6 rows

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

## sales_category_daily.parquet (Member 2) - one row per store x date x category, 6,103,254 rows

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
