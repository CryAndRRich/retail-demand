# Business Understanding

## 1. Business Problem

Fast-Moving Consumer Goods (FMCG) drugstore chains such as Rossmann operate on tight retail margins across thousands of stores and diverse product categories. Every Monday, each store must decide how many units of each product category to reorder from its suppliers to cover demand until the next replenishment cycle arrives.

This creates a two-sided inventory risk:
- **Understocking (Stockouts):** Ordering too little leads to empty shelves, immediate lost sales, lower customer satisfaction, and missed revenue—especially during bi-weekly promotional surges (+39% average uplift) and the December Christmas peak (+24% monthly, +54% on 18–23 Dec).
- **Overstocking (Excess Inventory):** Ordering too much ties up working capital in slow-moving stock, increases warehouse and backroom handling costs, and creates spoilage or markdown risk—particularly for perishable items (`food_drinks`, 120-day shelf life).

**Core Business Question:**
> *"How much of each product category will sell at each store over the coming 14 days, and how should weekly Monday replenishment quantities be set based on that forecast to hit a 95% service level while controlling holding costs?"*

### Scope & Fixed Project Settings

| Setting | Decision |
|:---|:---|
| Planning grain | `store × category × day` (1,115 German stores × 6 FMCG categories) |
| Historical window | `2013-01-01` to `2015-07-31` (942 calendar days, open and closed days) |
| Forecast horizon | **14 days** ahead |
| Ordering cadence | **Every Monday** (review period $R = 7$ days) |
| Target service level | **95%** ($z = 1.65$) |
| Currency & units | Euros (€) and whole units |

### Product Category Portfolio

| Category | Sales Share | Avg. Price (€) | Shelf Life (days) | Perishable | Weather Sensitivity | Promo Sensitivity | Mean Lead Time (days) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `baby_care` | 15% | 6.00 | 365 | No | Low | Medium | 4 |
| `hair_body_care` | 20% | 3.50 | 730 | No | Low | High | 3 |
| `skin_care_cosmetics` | 25% | 7.00 | 540 | No | High (hot / summer) | High | 5 |
| `household_cleaning` | 15% | 3.00 | 1,095 | No | Low | Medium | 3 |
| `food_drinks` | 15% | 2.50 | 120 | **Yes** | Medium | Medium | 2 |
| `health_vitamins` | 10% | 8.00 | 365 | No | High (cold / rainy) | Low | 6 |

---

## 2. Decision Owner and Users

| Role | Responsibility & How They Use the Forecast | Cadence |
|:---|:---|:---|
| **Store Manager** *(Primary Decision Owner)* | Reviews the 14-day store × category demand forecast, confidence bands, and suggested reorder quantities in the Streamlit dashboard; approves final Monday replenishment orders before cutoff. | **Weekly** (Monday morning) + ad-hoc before major holidays or store reopenings |
| **Central Demand Planning & Supply Chain Team** | Monitors network-wide stockout rates, safety-stock levels, supplier lead-time delays, and pre-season stock builds (e.g., summer sun care, winter vitamins, December rush). | **Weekly / Monthly** |
| **Category & Marketing Managers** | Aligns bi-weekly promotional schedules (`Promo`, `discount_pct`) with inventory availability so high-sensitivity categories (`skin_care_cosmetics`, `hair_body_care`) do not run out during promos. | **Bi-weekly / Monthly** |
| **Analytics / MLOps Team** | Operates the FastAPI forecast service, monitors live actual-vs-predicted error and data/concept drift (Evidently), and triggers model retraining when thresholds are breached. | **Weekly / Continuous** (post-deployment) |

---

## 3. Key Performance Indicators (KPIs)

Success is evaluated across both **business/inventory outcomes** (what the store cares about) and **forecasting accuracy** (what drives better ordering). Forecast error metrics are calculated strictly on **open store-days with positive actual demand** using chronological walk-forward validation.

| KPI | Category | Formula | Target | Rationale / Benchmark |
|:---|:---|:---|:---|:---|
| **Stockout Rate** | Inventory / Availability | $$\text{Stockout Rate} = \frac{\sum \mathbb{I}(\text{is\_stockout} = 1)}{N_{\text{open, demand} > 0}} \times 100\%$$ | **≤ 3.0%** overall (**≤ 5.0%** in Dec & promo days) | Baseline 28-day average has 2.2% overall stockout rate, but jumps to **8.4%** in December and **2.9%** on promo days. |
| **Cycle Service Level (CSL)** | Inventory / Availability | $$\text{CSL} = \left(1 - \frac{\text{Replenishment Cycles with Stockout}}{\text{Total Replenishment Cycles}}\right) \times 100\%$$ | **≥ 95.0%** ($z = 1.65$) | Fixed project service-level target across store × category replenishment cycles. |
| **Unit Fill Rate** | Inventory / Availability | $$\text{Fill Rate} = \frac{\sum \text{units\_sold}}{\sum \text{units\_demand}} \times 100\%$$ | **≥ 98.5%** (lost demand ≤ 1.5%) | Measures revenue/volume protected; baseline loses 1.5% of demanded units overall (up to 1.7% in `food_drinks`). |
| **Inventory Holding Cost** | Working Capital / Cost | $$\text{Holding Cost (€)} = \sum_{i,c,t} \frac{\text{stock\_start}_{i,c,t} + \text{stock\_end}_{i,c,t}}{2} \times c_u \times \frac{h}{365}$$<br>where $c_u = 0.65 \times \text{avg\_unit\_price\_eur}$ and $h = 20\%\text{/yr}$ | **−10% to −15%** vs. naive over-buffered stock; keep **DOH 4–10 days** (**≤ 14 days** for `food_drinks`) | Balances capital tied up in stock and prevents spoilage on perishable goods (120-day shelf life). |
| **MAE** *(Mean Absolute Error)* | Forecast Error | $$\text{MAE} = \frac{1}{N} \sum_{i=1}^{N} \|y_i - \hat{y}_i\|$$ | **≥ 20% lower** than 28-day moving average baseline | Directly measures average daily unit error per store × category; easy for store managers to interpret. |
| **RMSE** *(Root Mean Squared Error)* | Forecast Error | $$\text{RMSE} = \sqrt{\frac{1}{N} \sum_{i=1}^{N} (y_i - \hat{y}_i)^2}$$ | **≥ 20% lower** than 28-day moving average baseline | Penalizes large errors on peak days (promo Mondays, pre-Christmas rush) where stockouts hurt most. |
| **MAPE** *(Mean Absolute Percentage Error)* | Forecast Error | $$\text{MAPE} = \frac{100\%}{N} \sum_{i=1}^{N} \left\|\frac{y_i - \hat{y}_i}{y_i}\right\|$$ | **≤ 15.0%** daily (**≤ 10.0%** over 14-day horizon) | Scale-free comparison across stores of different sizes and categories with different unit volumes. *(Evaluated alongside WAPE to avoid low-volume distortion.)* |
| **95% Prediction Interval Coverage** | Uncertainty Calibration | $$\text{Coverage}_{95} = \frac{1}{N} \sum_{i=1}^{N} \mathbb{I}(y_i \le \hat{y}_{i,\,0.95}) \times 100\%$$ | **93% – 97%** (centered on 95%) | Ensures safety stock derived from forecast uncertainty reliably achieves the 95% service level without excess buffer. |

---

## 4. KPI Tree (3 Levels)

The KPI tree connects top-level retail profitability to operational inventory drivers and the daily/weekly leading indicators controlled by our forecasting and replenishment pipeline.

![KPI Tree](../reports/figures/business_kpi_tree.png)

- **Level 1 — Business Outcome:** **Category Inventory Profitability** (Gross Margin Earned − Lost Margin from Stockouts − Holding & Expiry Costs).
- **Level 2 — Operational Drivers:**
  1. **Revenue Availability:** Stockout Rate, Cycle Service Level (≥ 95%), Unit Fill Rate (≥ 98.5%).
  2. **Inventory & Capital Efficiency:** Annualized Holding Cost (€), Days of Inventory on Hand (DOH), Perishable Spoilage/Expiry Exposure (`food_drinks`).
  3. **Forecast & Replenishment Accuracy:** MAE, RMSE, MAPE, 95% Prediction Interval Coverage.
- **Level 3 — Leading Indicators:**
  - *Availability levers:* Promo-day & December stockout rates, supplier late-delivery rate (5% baseline), post-closure reopening readiness.
  - *Efficiency levers:* Overstock share (stock cover > 21 days), `food_drinks` stock cover vs. 120-day shelf life, excess safety-stock ratio.
  - *Model levers:* Forecast bias (systematic under- vs. over-prediction), rolling 14-day MAE/MAPE drift (Evidently triggers), feature & calendar completeness.

---

## 5. Reorder Rule: Baseline vs. ML Forecast

### Current Baseline Rule (Used in Data Generation)

Each store × category follows a periodic-review **Order-Up-To $(R, S)$** replenishment policy:

1. **Starting inventory:** Initial stock equals **14 days** of average daily demand.
2. **Weekly review (every Monday, $R = 7$ days):** The store manager sets a target stock position $S$ large enough to cover expected demand over the supplier lead time plus the 7-day wait until the next order, plus a safety-stock buffer for unexpected demand spikes:
   $$S = \underbrace{\hat{\mu}_{28} \times (L + 7)}_{\text{Expected demand over lead time + review period}} + \underbrace{1.65 \times \hat{\sigma}_{28} \times \sqrt{L}}_{\text{Safety stock (95\% service level)}}$$
   where $L$ is the category's mean supplier lead time (2–6 days), and $\hat{\mu}_{28}, \hat{\sigma}_{28}$ are the mean and standard deviation of daily unit demand over the last 28 calendar days.
3. **Order quantity:** Every Monday evening, the store orders just enough to bring its *inventory position* (stock on hand plus units already in transit) up to $S$:
   $$Q = \max\!\left(0,\; \lceil S - \text{Stock on Hand} - \text{Units on Order} \rceil\right)$$
4. **Delivery & sales execution:** Orders arrive after actual lead time ($L \pm 1$ day, with a 5% chance of arriving 3 days late; deliveries falling on closed Sundays shift to the next open day). Each day, actual sales are capped by available stock: $\text{units\_sold} = \min(\text{units\_demand},\; \text{stock\_start} + \text{units\_delivered})$. Whenever $\text{units\_sold} < \text{units\_demand}$, a stockout occurs (`is_stockout = 1`).

### Why the Baseline Falls Short & How Module 5 Replaces It

The 28-day moving average is purely **backward-looking**: it assumes the next $L + 7$ days will behave like the past month. In Rossmann data, this breaks down in four predictable situations:
- **Bi-weekly promotions:** A 28-day average blends promo and non-promo weeks together, causing under-ordering right before a promo week and over-ordering right after it.
- **December Christmas surge:** Demand ramps sharply across December (+54% on 18–23 Dec); a trailing 28-day average lags behind, pushing baseline stockouts up to **8.4%**.
- **Weather-driven shifts:** Hot weeks boost `skin_care_cosmetics` while cold/rainy spells lift `health_vitamins`.
- **Store reopenings:** Stores reopening after multi-day closures see 1.4–1.7× catch-up demand.

In **Module 5 (Model Development)** and **Module 6 (Deployment)**, the ML forecasting model directly upgrades both halves of the order-up-to formula:
1. **Expected demand:** Replace $\hat{\mu}_{28} \times (L + 7)$ with the **sum of forward-looking daily forecasts** $\sum_{h=1}^{L+7} \hat{y}_{t+h}$, incorporating weekday patterns, scheduled promotions (`Promo`, `discount_pct`), holidays, seasonality, and local weather.
2. **Safety stock:** Replace $1.65 \times \hat{\sigma}_{28} \times \sqrt{L}$ with **forecast-uncertainty-based buffers** derived from the model's prediction intervals (e.g., upper 95th quantile or residual standard error over the $L + 7$ horizon), reducing unnecessary buffer on stable days while protecting against peak-demand uncertainty.

---

## 6. CRISP-DM Mapping to the 8 Project Modules

| CRISP-DM Phase | Project Module(s) | Key Deliverables & Activities |
|:---|:---|:---|
| **1. Business Understanding** | **Module 1** *(Part 1)* | Define replenishment decision, stakeholders, KPI formulas/targets, 3-level KPI tree, reorder rule, and project assumptions (`docs/BUSINESS_UNDERSTANDING.md`, `reports/figures/business_kpi_tree.png`). |
| **2. Data Understanding** | **Module 1** *(Part 2)* & **Module 2** | Combine Kaggle Rossmann base data with synthetic categories, weather, suppliers, and inventory (`retail_demand/data/`, `docs/DATA_DICTIONARY.md`); run 7-step EDA, STL decomposition, ACF/PACF, and synthetic realism checks (`retail_demand/eda/`). |
| **3. Data Preparation** | **Module 3** & **Module 4** | Audit 7 data-quality dimensions, clean Kaggle & injected synthetic errors, address stockout censoring, and record `cleaning_log.csv` (`retail_demand/data/clean_*.py`); engineer calendar, promo, lag (7/14/28/364), rolling, and weather features with chronological train/val splits. |
| **4. Modeling** | **Module 5** *(Part 1)* | Train and compare classical time-series baselines (ARIMA/SARIMA, Exponential Smoothing) against ML models (LightGBM/XGBoost with lag features, or Prophet); produce prediction intervals for safety stock. |
| **5. Evaluation** | **Module 5** *(Part 2)* | Evaluate models via rolling-origin / walk-forward backtesting on MAE, RMSE, and MAPE; verify prediction-interval coverage and simulate downstream business impact (stockout rate, fill rate, holding cost). |
| **6. Deployment** *(+ Monitoring & Handover)* | **Module 6**, **Module 7**, & **Module 8** | Package selected model as a FastAPI endpoint + Streamlit replenishment dashboard deployed on cloud free tier (Module 6); monitor live actual vs. predicted error and data drift with Evidently and define retraining triggers (Module 7); deliver final report, slides, and live demo (Module 8). |

---

## 7. Assumptions and Limitations

1. **Synthetic Category & Supply-Chain Layer:** Kaggle Rossmann provides store-level daily revenue (`Sales` in €) with no SKU or category breakdown. All 6 category shares, average unit prices (€2.50–€8.00), seasonal category weights, promo discount depths, supplier lead times, and stock trajectories are synthetically generated with fixed seed `42` to represent a realistic FMCG drugstore.
2. **State-Level Synthetic Weather:** Weather (`temp_c`, `rain_mm`, `is_rainy`) is generated at the level of 12 German states (`store_states.csv`) using realistic German climate normals and regional offsets, rather than exact store-postcode meteorological observations. In live deployment, 14-day forecasts would also rely on *weather forecasts* whose accuracy declines past 5–7 days.
3. **Demand Censoring on Stockout Days:** In real retail POS systems, only `units_sold` is observed; stockout days censor true demand. Our synthetic dataset records both `units_demand` and `units_sold` (plus `is_stockout`), whereas the raw Kaggle `Sales` series does not flag historical stockouts. Module 3 must explicitly decide how to treat `is_stockout = 1` days before model training.
4. **Missing Store Records & Closed Days:** 180 Rossmann stores have no records from `2014-07-01` to `2014-12-31` (likely renovations), and 172,817 rows are closed store-days (`Open = 0`, mostly Sundays and public holidays). Closed days are non-trading days, not zero consumer demand, and must be excluded from demand-error metrics.
5. **Simplified Inventory Mechanics:** The simulation assumes lost sales (no customer backordering), no minimum order quantities (MOQ) or case-pack rounding, no backroom shelf-capacity limits, and no batch-level FIFO expiration tracking (perishability risk for `food_drinks` is managed via stock-cover targets rather than unit-level expiry simulation).
6. **Financial Cost Parameters:** Because Rossmann does not publish wholesale margins or storage costs, holding cost uses standard FMCG assumptions (wholesale unit cost ≈ 65% of retail price; annual carrying rate $h = 20\%$).
