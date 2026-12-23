"""Author: Tran Mai Duong"""

import numpy as np
import pandas as pd

from retail_demand.config import (DATE_END, HISTORY_DAYS, LATE_DAYS, LATE_PROB, LEAD_JITTER, LEAD_TIME,
                                  PRICE, PROCESSED, PROD_START, REVIEW_DAYS, SEED, TABLES, Z)
from retail_demand.plots import CATEGORY_COLORS, GOOD, GREY, MAIN, plt, save
from retail_demand.series import next_open_day, series_index

HOLDING_RATE = 0.25
KPI_START = "2015-06-15"
LEVELS = {"forecast_90": "q90", "forecast_95": "q95", "forecast_99": "q99"}


def load_window():
    start = pd.Timestamp(PROD_START) - pd.Timedelta(days=HISTORY_DAYS)
    cols = ["store", "date", "category_id", "open", "units_demand", "stock_start"]
    sales = pd.read_parquet(PROCESSED / "sales_clean.parquet", columns=cols)
    sales = sales[sales["date"] >= start]
    sales["category_id"] = sales["category_id"].astype(str)
    days = pd.date_range(start, DATE_END, freq="D")
    keys, row, day = series_index(sales, start)

    demand = np.zeros((len(keys), len(days)))
    demand[row, day] = sales["units_demand"].to_numpy(float)
    open_ = np.zeros((len(keys), len(days)), dtype=bool)
    open_[row, day] = sales["open"].to_numpy() == 1

    first = sales[sales["date"] == PROD_START].merge(keys.reset_index(), how="left")
    stock0 = np.zeros(len(keys))
    stock0[first["index"].to_numpy()] = first["stock_start"].fillna(0).to_numpy(float)

    planned = pd.read_parquet(TABLES / "forecast_prod.parquet")
    planned["category_id"] = planned["category_id"].astype(str)
    planned = planned.merge(keys.reset_index(), on=["store", "category_id"], how="inner")
    forecast = np.zeros((len(keys), len(days)))
    forecast[planned["index"].to_numpy(), (planned["date"] - start).dt.days.to_numpy()] = planned["forecast"]
    return keys, days, demand, open_, stock0, forecast


def replay(policy: str, keys, days, demand, open_, stock0, forecast, factors) -> dict:
    rng = np.random.default_rng(SEED)
    n_series, n_days = demand.shape
    first = HISTORY_DAYS
    lead = keys["category_id"].map(LEAD_TIME).to_numpy(int)
    window = lead + REVIEW_DAYS

    next_open = next_open_day(open_)
    stock = stock0.copy()
    pipeline = np.zeros((n_series, n_days + 1))
    sold = np.zeros((n_series, n_days))
    stock_end = np.zeros((n_series, n_days))
    rows = np.arange(n_series)
    for day in range(first, n_days):
        available = stock + pipeline[:, day]
        sold[:, day] = np.minimum(demand[:, day], available)
        stock = available - sold[:, day]
        stock_end[:, day] = stock
        if days[day].dayofweek != 0:
            continue
        if policy == "current_rule":
            hist = demand[:, day - HISTORY_DAYS + 1:day + 1]
            target = hist.mean(axis=1) * window + Z * hist.std(axis=1) * np.sqrt(lead)
        else:
            cover = np.zeros(n_series)
            for ahead in range(1, window.max() + 1):
                if day + ahead < n_days:
                    cover += np.where(ahead <= window, forecast[:, day + ahead], 0)
            target = cover * factors[policy]
        on_order = pipeline[:, day + 1:n_days].sum(axis=1)
        quantity = np.maximum(0, np.ceil(target - stock - on_order))
        real = lead + rng.integers(-LEAD_JITTER, LEAD_JITTER + 1, n_series)
        real += np.where(rng.random(n_series) < LATE_PROB, LATE_DAYS, 0)
        arrive = next_open[rows, np.minimum(day + real, n_days)]
        np.add.at(pipeline, (rows, arrive), quantity)
    return {"sold": sold, "stock_end": stock_end}


def kpis(result: dict, keys, days, demand, open_, label) -> pd.DataFrame:
    first_day = days.get_loc(pd.Timestamp(KPI_START))
    wanted, sold, stock = demand[:, first_day:], result["sold"][:, first_day:], result["stock_end"][:, first_day:]
    active = open_[:, first_day:] & (wanted > 0)
    price = keys["category_id"].map(PRICE).to_numpy()[:, None]
    n_days = wanted.shape[1]
    frame = pd.DataFrame({
        "category_id": keys["category_id"],
        "open_days": active.sum(axis=1),
        "stockout_days": (active & (sold < wanted)).sum(axis=1),
        "demand": wanted.sum(axis=1),
        "sold": sold.sum(axis=1),
        "avg_stock_units": stock.mean(axis=1),
        "holding_cost_eur": (stock * price).sum(axis=1) * HOLDING_RATE / 365,
        "lost_sales_eur": ((wanted - sold) * price).sum(axis=1),
        "avg_demand_units": wanted.sum(axis=1) / n_days,
    })
    out = []
    for category, group in list(frame.groupby("category_id")) + [("all", frame)]:
        out.append({
            "policy": label, "category_id": category,
            "stockout_rate": group["stockout_days"].sum() / group["open_days"].sum() * 100,
            "fill_rate": group["sold"].sum() / group["demand"].sum() * 100,
            "days_of_cover": group["avg_stock_units"].sum() / group["avg_demand_units"].sum(),
            "holding_cost_eur": group["holding_cost_eur"].sum(),
            "lost_sales_eur": group["lost_sales_eur"].sum(),
        })
    return pd.DataFrame(out)


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    keys, days, demand, open_, stock0, forecast = load_window()
    order = pd.read_csv(TABLES / "interval_order.csv").set_index("category_id")
    factors = {policy: keys["category_id"].map(order[level]).to_numpy() for policy, level in LEVELS.items()}
    tables = []
    for policy in ["current_rule", *LEVELS]:
        result = replay(policy, keys, days, demand, open_, stock0, forecast, factors)
        tables.append(kpis(result, keys, days, demand, open_, policy))
        print("done", policy, flush=True)
    table = pd.concat(tables, ignore_index=True).round(2)
    table["total_cost_eur"] = table["holding_cost_eur"] + table["lost_sales_eur"]
    table.to_csv(TABLES / "policy_kpis.csv", index=False)
    print(table[table["category_id"] == "all"].to_string(index=False))

    overall = table[table["category_id"] == "all"].set_index("policy")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    colors = [GREY, "#f4a261", MAIN, GOOD]
    names = ["Current rule", "Forecast 90%", "Forecast 95%", "Forecast 99%"]
    for ax, col, title in zip(axes, ["stockout_rate", "days_of_cover", "total_cost_eur"],
                              ["Stockout rate (%)", "Days of stock cover",
                               "Holding cost + lost sales (EUR)"]):
        ax.bar(names, overall[col], color=colors)
        for index, value in enumerate(overall[col]):
            ax.text(index, value, f"{value:,.1f}" if value < 1000 else f"{value / 1e6:.2f}M", ha="center",
                    va="bottom", fontsize=8)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=25)
    fig.suptitle("Policy replay, 2015-06-15 to 2015-07-31, all stores", y=1.04)
    save(fig, "inventory_01_policy_kpis")

    by_category = table[table["category_id"] != "all"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for category, group in by_category.groupby("category_id"):
        group = group.set_index("policy").loc[["current_rule", *LEVELS]]
        ax.plot(group["days_of_cover"], group["stockout_rate"], marker="o", color=CATEGORY_COLORS[category],
                label=category)
        ax.annotate("rule", (group["days_of_cover"].iloc[0], group["stockout_rate"].iloc[0]), fontsize=7)
    ax.set(title="Stock vs stockouts per category (rule, then forecast 90/95/99%)",
           xlabel="days of stock cover", ylabel="stockout rate (%)")
    ax.legend(ncol=2)
    save(fig, "inventory_02_tradeoff_by_category")


if __name__ == "__main__":
    main()
