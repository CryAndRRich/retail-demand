# Business understanding

**Every Monday, each store decides how many units of each product category to order.** Too little leaves empty shelves and lost sales, above all in promo weeks and before Christmas. Too much ties up cash and lets perishable goods expire. The project answers two questions: how much will each category sell in the next 14 days, and how much should the store order?

## Decision settings

| Setting | Value |
|---|---|
| Unit of decision | store x category, 1,115 stores x 6 categories |
| Forecast horizon | 14 days, enough for the longest lead time (6 days) plus 7 days |
| Ordering | every Monday, so the review period is 7 days |
| Service level target | 95%: the chance that stock covers demand until the next order arrives |
| History | 2013-01-01 to 2015-07-31 |

| Category | Sales share | Price (EUR) | Shelf life (days) | Weather sensitivity | Promo sensitivity | Lead time (days) |
|---|---|---|---|---|---|---|
| baby_care | 15% | 6.00 | 365 | low | medium | 4 |
| hair_body_care | 20% | 3.50 | 730 | low | high | 3 |
| skin_care_cosmetics | 25% | 7.00 | 540 | high, sells more in hot weather | high | 5 |
| household_cleaning | 15% | 3.00 | 1,095 | low | medium | 3 |
| food_drinks | 15% | 2.50 | 120, perishable | medium | medium | 2 |
| health_vitamins | 10% | 8.00 | 365 | high, sells more in cold weather | low | 6 |

## Users

| Role | What they do with the forecast | How often |
|---|---|---|
| Store manager, owns the decision | checks the forecast and the suggested order in the dashboard, then approves the order | weekly |
| Supply chain planner | follows stockouts, stock levels and late deliveries across stores | weekly |
| Category manager | plans promotions together with the stock they need | per promotion |
| Data team | runs the API, watches the error and drift, retrains the model | weekly |

## Current ordering rule

The rule looks at the last 28 days only. For lead time `L` in days:

```
target level = mean_28 x (L + 7) + 1.65 x std_28 x sqrt(L)
order        = max(0, round up(target level - stock on hand - units on order))
```

The first part covers expected demand until the next order arrives. The second part is the safety stock, where 1.65 stands for a 95% service level.

The past month is a poor guide in four situations:

| Situation | Effect in the data |
|---|---|
| Promotions | sales rise by 38.8%; stockouts are 2.9% on promo days and 1.7% on other days |
| December | sales are 24% above an average month, 54% on 18-23 December; stockouts reach 8.4% |
| Reopening after a long closure | sales are 1.42 to 1.71 times normal for 5 days |
| Weather | hot weeks lift skin care, cold weeks lift vitamins |

## Forecast-based rule

```
target level = sum of the forecast over the next L + 7 days x safety factor
```

The forecast knows the promo plan, the holidays and the season. The safety factor comes from past forecast errors, per category and service level: 1.09 to 1.11 at 95%. The order formula stays the same.

## KPIs

Accuracy is measured in a backtest with 8 origins, the stock KPIs in a replay of 2015-06-15 to 2015-07-31 with the forecast rule at 95%. Results are from the run of 2026-12-17.

| KPI | Definition | Target | Current rule | Forecast rule | Met |
|---|---|---|---|---|---|
| Stockout rate | open days with demand where sales < demand | 3% or less | 1.38% | 1.22% | yes |
| Fill rate | units sold / units demanded | 98.5% or more | 99.16% | 99.30% | yes |
| Days of cover | average stock / average daily demand | 4 to 10 days | 4.8 | 4.6 | yes |
| Holding cost | closing stock x price x 25% a year | 10-15% lower than an over-stocked store | 1,089,066 EUR | 1,032,597 EUR | not measured |
| MAE | mean absolute error, units per day | 20% lower | 57.1 | 28.0, 51% lower | yes |
| RMSE | as MAE, large errors count more | 20% lower | 83.6 | 43.4, 48% lower | yes |
| MAPE | mean absolute error / demand, days with demand | 15% or less | 22.4% | 10.3% | yes |
| Interval coverage | share of order periods with demand below the 95% bound | 93-97% | - | 94.1% | yes |

WAPE, the total absolute error / total demand, is the main accuracy measure in the project, because MAPE is unstable for small series: 20.1% for the current rule, 9.9% for the forecast.

Two targets are open. An over-stocked store was never simulated, so the holding cost is only compared with the current rule, where it is 5.2% lower. The replay covers summer only, so the stockout rate of the new rule in December (target 5% or less) is not measured.

## KPI tree

```
Profit of a category = margin on sales - margin lost to stockouts - holding and expiry cost
├── Availability         stockout rate, fill rate
│   └── early signs      stockouts on promo days and in December, late deliveries
├── Stock efficiency     holding cost, days of cover
│   └── early signs      cover of perishable goods against shelf life, stock left after a promo
└── Forecast quality     MAE, RMSE, MAPE, WAPE, interval coverage
    └── early signs      bias, weekly WAPE, input drift
```

## Project phases

The work follows CRISP-DM.

| Phase | Output |
|---|---|
| Business understanding | this document |
| Data understanding | `retail_demand/data/` (synthetic data), `retail_demand/eda/`, `DATA_DICTIONARY.md` |
| Data preparation | `clean_sales.py`, `clean_synthetic.py`, `features.py`, `reports/tables/cleaning_log.csv` |
| Modeling | `retail_demand/modeling/`: LightGBM, ETS, SARIMAX and three simple baselines |
| Evaluation | rolling backtest, interval coverage, replay of the ordering rules in `inventory.py` |
| Deployment | API and dashboard in `app/`, weekly checks in `monitoring.py` |

## Assumptions and limitations

- **Categories are synthetic.** Rossmann publishes total sales per store only. Shares, prices, seasons, discounts, lead times and stock are generated.
- **Weather is synthetic,** per German state. The model uses monthly normals, because real weather is not known 14 days ahead.
- **True demand is known here.** In a real store only sales are recorded, and a stockout hides the rest of the demand. Stockout days are therefore not used for training.
- **Closed days are not zero demand.** The 172,817 closed store-days are left out of the error measures.
- **180 stores have no records for 2014-07-01 to 2014-12-31.** The gap is not filled.
- **Stock rules are simple:** a customer who finds an empty shelf does not come back for the item, and there are no minimum orders, case packs or expiry dates.
- **Costs are assumptions.** Holding cost is 25% of the stock value a year at the retail price, and a lost sale counts at the retail price. Real margins are not published.
