# data_generation

## Products

**Objective.** Split the real daily `Sales` of every store into 6 product categories (in € and in units) and add a promotion discount. This is the base table for the stock simulation.

**Code and output**

| File | Content |
|:---|:---|
| `products.py` | Run from the repo root: `python data_generation/products.py` (about 2 minutes) |
| `data/synthetic/category_master.csv` | The 6 categories (fixed table from `docs/WORK_SPLIT.md`) |
| `data/synthetic/sales_category_daily.parquet` | store, date, open, category_id, promo, discount_pct, demand_eur, units_demand. 6,103,254 rows = 1,017,209 store-days x 6 categories |
| `data_generation/figures/fig1..fig6_*.png` | One check plot per category |

**Data**: `data/raw/train.csv` (Store, Date, Sales, Open, Promo). Seed 42, so every run gives the same file.

### Rules and the reason for each

| Rule | Why |
|:---|:---|
| Weight of a category = `sales_share` x seasonal factor x random noise x promo boost. | Shares follow the table but are not constant, like real life. |
| Seasonal factor = `1 + amplitude x cos(2 pi (day_of_year - peak) / 365.25)`. skin care: 15%, peak mid July (sun cream). health_vitamins: 12%, peak January (cold season). household_cleaning: 4%, peak April. food_drinks: 4% and hair_body_care: 3%, peak December. baby_care: 0 (stable). | Small amplitudes keep the yearly average near the table. The sensitive categories match the weather rule, so Member 4's weather check can find the effect. |
| Noise: log-normal, sigma 0.08, per store x day x category. | A store's mix changes a little every day. |
| Promo boost on the weight: high promo sensitivity x1.10, medium x1.03, low x1.00. | "High promo sensitivity categories get a slightly bigger share on promo days." |
| `demand_eur` = Sales split by the weights into **whole euros** (largest remainder method). | The 6 categories add up to `Sales` exactly, with no rounding gap. |
| `units_demand = round(demand_eur / avg_unit_price_eur)` | Rule from the work split. Rounding error is at most 0.5 unit per row. |
| Closed days (`Open = 0`) -> `demand_eur = units_demand = 0`. | Sales are 0 and closed days are not real demand. |
| `discount_pct` only when `Promo = 1`. High 20-30%, medium 10-20%, low 5-10% (uniform, 1 decimal). Otherwise 0. | Rule from the work split. `discount_pct > 0` exactly when `promo = 1`, so Member 3 can inject `missing_discount` on a clear set of rows. |

### Results

All checks in `check()` pass (the script stops with an error if one fails):

| Check | Result |
|:---|:---|
| Rows | 6,103,254, no duplicate (store, date, category_id), no missing values |
| Sum of 6 categories = `Sales` | exact for all 1,017,209 store-days |
| Negative values | 0 |
| `open` and `promo` equal to `train.csv` | yes |
| Discount range per sensitivity | all inside the range; mean 25.0 / 15.0 / 7.5 % |
| Units vs euros | difference at most 0.5 unit |
| Same seed twice | identical file (same hash) |

Average share of total sales (table -> data):

| category | table | data | share on promo days |
|:---|:---:|:---:|:---:|
| baby_care | 0.150 | 0.148 | 0.146 (no promo: 0.150) |
| hair_body_care | 0.200 | 0.204 | 0.208 (0.200) |
| skin_care_cosmetics | 0.250 | 0.255 | 0.260 (0.250) |
| household_cleaning | 0.150 | 0.149 | 0.147 (0.151) |
| food_drinks | 0.150 | 0.148 | 0.146 (0.150) |
| health_vitamins | 0.100 | 0.097 | 0.095 (0.100) |

All within 0.005 of the table. In the plots, skin care swings between 0.22 (winter) and 0.29 (summer). Baby care is "stable" but moves between 0.146 and 0.150, because the shares are rescaled to add up to 1 when other categories change.

### Decisions and limits

- **54 open days with Sales = 0** keep `open = 1` and all values 0.
- **11,184 closed days have `Promo = 1`** in `train.csv`. We keep `promo` as it is, so these rows have a discount but no sales.
- Weekly plots look jagged because Sundays are closed and 180 stores have no records from 2014-07 to 2014-12.
- `date` is stored as text `YYYY-MM-DD` (same as the raw file). Convert it with `pd.to_datetime` when merging with the weather.
- The split is synthetic: there is no real category information in Rossmann. Seasonal amplitudes are assumptions, not estimated from data.

## Weather

**Objective.** Generate realistic daily weather (temperature and rainfall) for the 12 German states across the full 942-day training window (`2013-01-01` to `2015-07-31`), providing external climate signals for weather-sensitive categories (`skin_care_cosmetics`, `health_vitamins`, `food_drinks`).

**Code and output**

| File | Content |
|:---|:---|
| `weather.py` | Run from the repo root: `python data_generation/weather.py` (about 2 seconds) |
| `data/synthetic/weather_daily.parquet` | state, date, temp_c, rain_mm, is_rainy. 11,304 rows = 12 states x 942 days |
| `data_generation/figures/fig9_weather_temperature.png`, `fig10_weather_rainfall.png` | Temperature time series / regional curve and rainfall seasonality / state profile |

**Data**: `data/raw/store_states.csv` (12 unique German state codes, including `"HB,NI"`). Seed 42, so every run produces an identical file.

### Rules and the reason for each

| Rule | Why |
|:---|:---|
| Complete calendar grid: 12 states x 942 days (`2013-01-01` to `2015-07-31`) | Ensures `merge.py` joins every store-day cleanly with zero missing weather values |
| Seasonal temperature curve: `(9.5 + state_offset) + (9.5 + amp_offset) x cos(2 pi (day_of_year - 196) / 365.25)` | Matches German climate normals (~0 °C in January, ~19 °C in mid-July) and aligns with the seasonal demand peaks of `skin_care_cosmetics` (July) and `health_vitamins` (January) |
| Regional offsets per state (e.g., warmer southwest `BW`/`RP`, maritime north `SH`/`HH` with smaller annual swing and more rain, alpine/continental `BY`/`SN` with colder winters) | Captures realistic north–south and maritime–continental climate variation across German states |
| Shared national AR(1) synoptic noise (`phi = 0.72, sigma = 2.0 °C`) + state-local AR(1) noise (`phi = 0.60, sigma = 1.0 °C`), clipped to `[-10, 35] °C` | Real weather persists over multi-day cold snaps and heatwaves and co-moves across Germany, while staying strictly within realistic German daily-mean bounds |
| Rainy-day probability: `0.39 + 0.10 x cos(2 pi (day_of_year - 305) / 365.25) + state_rain_offset` | Peaks in autumn (Sep–Nov, around Nov 1) and dips in spring (Apr–Jun), matching the WORK_SPLIT rule |
| Rainy days draw `1.1 + Gamma(1.3, 4.5)` mm (capped at 60 mm); non-rainy days are `0.0` mm (85%) or light trace `0.1–0.9` mm (15%) | Produces realistic right-skewed daily rainfall totals with zero ambiguity around the `1.0` mm threshold |
| `is_rainy = 1` when `rain_mm > 1.0`, else `0` | Exact rule from `docs/WORK_SPLIT.md` |

### Results

All checks in `check()` pass:

| Check | Result |
|:---|:---|
| Rows & coverage | 11,304 rows (12 states x 942 days), no duplicates, no gaps, no missing values |
| `temp_c` range & mean | min −10.0 °C, mean 9.3 °C, max 27.5 °C (0% outside `[-10, 35] °C`) |
| Seasonal temperature swing | January mean **0.3 °C** → July mean **19.4 °C** (+19.1 °C swing) |
| State mean temperature range | **8.56 °C** (`BY`) to **10.07 °C** (`BW`) |
| `rain_mm` & `is_rainy` | mean 2.62 mm/day, max 38.8 mm; overall rainy days **37.7%** (autumn **46.3%** vs. spring **29.8%**, +16.5 pp) |
| Reproducibility | Identical DataFrame across repeated runs (seed 42) |

![weather temperature](figures/fig9_weather_temperature.png)

![weather rainfall](figures/fig10_weather_rainfall.png)

### Decisions and limits

- `date` is stored as text `YYYY-MM-DD` (matching `sales_category_daily.parquet` and `inventory_daily.parquet`). Both `data_generation/merge.py` and `eda/loaders.py` parse it cleanly.
- Weather is simulated at state level (12 states) rather than exact store postcodes, and represents daily mean temperatures rather than hourly highs/lows.
- Because `products.py` already generated category demand before weather existed, Member 3 only needs to re-run `python data_generation/merge.py` to replace the temporary placeholder weather in `sales_synthetic_raw.parquet` with this file.

## Supply chain

**Objective.** Simulate daily stock, deliveries and stockouts for every store x category, using the stock rule in `docs/WORK_SPLIT.md`.

**Code and output**

| File | Content |
|:---|:---|
| `supply_chain.py` | Run from the repo root after `products.py`: `python data_generation/supply_chain.py` (about 15 seconds) |
| `data/synthetic/supplier.csv` | One supplier per category: supplier_id, category_id, lead_time_mean_days, lead_time_std_days, late_delivery_prob |
| `data/synthetic/inventory_daily.parquet` | store, date, category_id, stock_start, units_delivered, units_demand, units_sold, stock_end, is_stockout. 6,103,254 rows, same rows and order as `sales_category_daily.parquet` |
| `data_generation/figures/fig7_stock_example.png`, `fig8_stockout_rate.png` | Stock trace of one series, stockout rate per category |

**Data**: `sales_category_daily.parquet` (units_demand, open) and `category_master.csv` (lead_time_mean_days). Seed 42.

### Rules and the reason for each

| Rule | Why |
|:---|:---|
| Start stock = 14 x average daily demand of the first 28 days | Rule from the work split |
| Every Monday, order up to `mu x (L + 7) + 1.65 x sd x sqrt(L)`. `mu` and `sd` = mean and std of daily units over the last 28 calendar days (closed days count as 0). `L` = `lead_time_mean_days` | Rule from the work split. The planner only knows the mean lead time, not the real one |
| Order quantity = target - stock on hand - units already on order, rounded up, never below 0 | Units already on the way must not be ordered twice |
| Real lead time = L - 1, L or L + 1 days (equal chance). 5% of orders arrive 3 days later | Rule from the work split. `lead_time_std_days` = 0.82, the std of the +/- 1 day jitter |
| A day: `stock_start` (morning) + `units_delivered` -> sell -> `stock_end`. Next `stock_start` = this `stock_end` | One clear stock balance: `stock_start + units_delivered - units_sold = stock_end` |
| `units_sold = min(units_demand, stock_start + units_delivered)`. `is_stockout = 1` when `units_sold < units_demand` | Rule from the work split. Sales are limited by stock, demand is not |
| A delivery that falls on a closed day arrives on the next open day | Stores are closed on Sundays and cannot receive goods |
| Days without records (180 stores, 2014-07-01 to 2014-12-31): no demand, no orders, and they are left out of the 28-day window | Treating them as 0 demand would make the stores order nothing and run out of stock when they reopen |

### Results

`check_inventory()` passes on a fake sample first (2 stores, 2 categories, a gap) and then on the real file: stock is never negative, the stock balance holds on every row, `units_sold <= units_demand`, `is_stockout` matches, and each `stock_start` equals the previous `stock_end`. No delivery lands on a closed day.

Stockout rate on open days with demand > 0:

| category | lead time (days) | stockout rate | units lost | median stock cover (days) |
|:---|:---:|:---:|:---:|:---:|
| baby_care | 4 | 2.1% | 1.3% | 4.2 |
| hair_body_care | 3 | 2.4% | 1.5% | 4.1 |
| skin_care_cosmetics | 5 | 2.3% | 1.4% | 4.2 |
| household_cleaning | 3 | 2.4% | 1.5% | 4.1 |
| food_drinks | 2 | 2.7% | 1.7% | 4.1 |
| health_vitamins | 6 | 1.5% | 1.1% | 4.6 |
| all | - | 2.2% | 1.5% | - |

![stockout rate](figures/fig8_stockout_rate.png)

Where the 28-day average rule fails:
- **December:** stockout rate 8.4%, against 1.8% in the other months. The average lags behind the Christmas peak
- **Promo days:** 2.9%, against 1.7% on other days. Promo runs every other week, so the average is always a mix of promo and non-promo weeks
- **Late in the week:** 0.8% on Monday, about 3% from Thursday to Saturday. Stock runs down before the next delivery

health_vitamins is below the 2-8% band (1.5%) because its long lead time (6 days) gives the biggest safety stock (`sqrt(6)`). This comes from the fixed rule, so it is kept as it is. A better forecast (Module 5) should lower the December and promo stockouts.

![stock example](figures/fig7_stock_example.png)

## Merge and errors

**Objective.** Join sales, inventory and weather into one table and add the planned errors for Member 5 to find.

**Code and output**

| File | Content |
|:---|:---|
| `merge.py` | Run from the repo root after `supply_chain.py`: `python data_generation/merge.py` (about 30 seconds) |
| `data/synthetic/sales_synthetic_raw.parquet` | 17 columns: store, date, state, category_id, open, promo, discount_pct, demand_eur, units_demand, stock_start, units_delivered, units_sold, stock_end, is_stockout, temp_c, rain_mm, is_rainy. 6,103,754 rows |
| `data/synthetic/injected_errors.csv` | error_type, rows_affected, description |

**Join:** sales + inventory on (store, date, category_id), 1 to 1. State from `data/raw/store_states.csv`. Weather on (state, date). The script stops if any row has no inventory, no state or no weather.

**Weather (temporary):** `weather_daily.parquet` from Member 1 is not in the repo yet, so `merge.py` uses a placeholder (a yearly temperature curve + noise, random rain, seed 42) and prints a warning. Run `merge.py` again when the real weather file arrives. Only `temp_c`, `rain_mm` and `is_rainy` will change.

**Errors added** (seed 42). Every error hits different rows, so each count is exact:

| error_type | Rows | How |
|:---|:---:|:---|
| duplicate_row | 1,000 | Exact copy, placed right after the original row |
| category_label | 2,000 | "Baby Care", "baby care " or "BABY_CARE" style (one third each) |
| missing_day | 500 | Row removed (open days only, so the gap is real lost data) |
| missing_discount | 1,000 | `discount_pct` empty on an open promo day |
| negative_units | 200 | `units_sold` with a minus sign (open days with `units_sold` > 0) |

Rows: 6,103,254 - 500 removed + 1,000 copies = 6,103,754. `check_errors()` counts every error again from the output file. The EDA data quality check (`python -m eda.run_eda`) also finds exactly 1,000 / 2,000 / 500 / 1,000 / 200.
