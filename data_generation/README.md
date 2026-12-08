# data_generation

## Products (Member 2)

**Objective.** Split the real daily `Sales` of every store into 6 product categories (in € and in units) and add a promotion discount. This is the base table for the stock simulation (Member 3).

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

- **54 open days with Sales = 0** keep `open = 1` and all values 0 (they are real rows in Kaggle; Member 5 treats them as a data problem).
- **11,184 closed days have `Promo = 1`** in `train.csv`. We keep `promo` as it is, so these rows have a discount but no sales.
- Weekly plots look jagged because Sundays are closed and 180 stores have no records from 2014-07 to 2014-12. This comes from the Kaggle data, not from our split.
- `date` is stored as text `YYYY-MM-DD` (same as the raw file). Convert it with `pd.to_datetime` when merging with the weather.
- The split is synthetic: there is no real category information in Rossmann. Seasonal amplitudes are assumptions, not estimated from data.
