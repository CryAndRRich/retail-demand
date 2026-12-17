# Owner: Duong
import numpy as np
import pandas as pd

from retail_demand.config import (DATE_END, HISTORY_DAYS, LATE_DAYS, LATE_PROB, LEAD_JITTER, LEAD_TIME,
                                  PRICE, PROCESSED, PROD_START, REVIEW_DAYS, SEED, TABLES, Z)
from retail_demand.plots import CATEGORY_COLORS, GOOD, GREY, MAIN, plt, save

HOLDING_RATE = 0.25
KPI_START = "2015-06-15"
LEVELS = {"forecast_90": "q90", "forecast_95": "q95", "forecast_99": "q99"}


def load_window():
    start = pd.Timestamp(PROD_START) - pd.Timedelta(days=HISTORY_DAYS)
    cols = ["store", "date", "category_id", "open", "units_demand", "stock_start"]
    s = pd.read_parquet(PROCESSED / "sales_clean.parquet", columns=cols)
    s = s[s["date"] >= start]
    s["category_id"] = s["category_id"].astype(str)
    keys = s[["store", "category_id"]].drop_duplicates().sort_values(["store", "category_id"])
    keys = keys.reset_index(drop=True)
    days = pd.date_range(start, DATE_END, freq="D")
    s_idx = s[["store", "category_id"]].merge(keys.reset_index(), how="left")["index"].to_numpy()
    d_idx = (s["date"] - start).dt.days.to_numpy()

    demand = np.zeros((len(keys), len(days)))
    demand[s_idx, d_idx] = s["units_demand"].to_numpy(float)
    open_ = np.zeros((len(keys), len(days)), dtype=bool)
    open_[s_idx, d_idx] = s["open"].to_numpy() == 1

    first = s[s["date"] == PROD_START].merge(keys.reset_index(), how="left")
    stock0 = np.zeros(len(keys))
    stock0[first["index"].to_numpy()] = first["stock_start"].fillna(0).to_numpy(float)

    fc = pd.read_parquet(TABLES / "forecast_prod.parquet")
    fc["category_id"] = fc["category_id"].astype(str)
    fc = fc.merge(keys.reset_index(), on=["store", "category_id"], how="inner")
    forecast = np.zeros((len(keys), len(days)))
    forecast[fc["index"].to_numpy(), (fc["date"] - start).dt.days.to_numpy()] = fc["forecast"]
    return keys, days, demand, open_, stock0, forecast


def replay(policy: str, keys, days, demand, open_, stock0, forecast, factors) -> dict:
    rng = np.random.default_rng(SEED)
    n_s, n_d = demand.shape
    first = HISTORY_DAYS
    lead = keys["category_id"].map(LEAD_TIME).to_numpy(int)
    window = lead + REVIEW_DAYS

    next_open = np.full((n_s, n_d + 1), n_d)
    for d in range(n_d - 1, -1, -1):
        next_open[:, d] = np.where(open_[:, d], d, next_open[:, d + 1])

    stock = stock0.copy()
    pipeline = np.zeros((n_s, n_d + 1))
    sold = np.zeros((n_s, n_d))
    stock_end = np.zeros((n_s, n_d))
    rows = np.arange(n_s)
    for d in range(first, n_d):
        available = stock + pipeline[:, d]
        sold[:, d] = np.minimum(demand[:, d], available)
        stock = available - sold[:, d]
        stock_end[:, d] = stock
        if days[d].dayofweek != 0:
            continue
        if policy == "current_rule":
            hist = demand[:, d - HISTORY_DAYS + 1:d + 1]
            target = hist.mean(axis=1) * window + Z * hist.std(axis=1) * np.sqrt(lead)
        else:
            cover = np.zeros(n_s)
            for k in range(1, window.max() + 1):
                if d + k < n_d:
                    cover += np.where(k <= window, forecast[:, d + k], 0)
            target = cover * factors[policy]
        on_order = pipeline[:, d + 1:n_d].sum(axis=1)
        qty = np.maximum(0, np.ceil(target - stock - on_order))
        real = lead + rng.integers(-LEAD_JITTER, LEAD_JITTER + 1, n_s)
        real += np.where(rng.random(n_s) < LATE_PROB, LATE_DAYS, 0)
        arrive = next_open[rows, np.minimum(d + real, n_d)]
        np.add.at(pipeline, (rows, arrive), qty)
    return {"sold": sold, "stock_end": stock_end}


def kpis(res: dict, keys, days, demand, open_, label) -> pd.DataFrame:
    k0 = days.get_loc(pd.Timestamp(KPI_START))
    dem, sold, stock = demand[:, k0:], res["sold"][:, k0:], res["stock_end"][:, k0:]
    active = open_[:, k0:] & (dem > 0)
    price = keys["category_id"].map(PRICE).to_numpy()[:, None]
    n_days = dem.shape[1]
    frame = pd.DataFrame({
        "category_id": keys["category_id"],
        "open_days": active.sum(axis=1),
        "stockout_days": (active & (sold < dem)).sum(axis=1),
        "demand": dem.sum(axis=1),
        "sold": sold.sum(axis=1),
        "avg_stock_units": stock.mean(axis=1),
        "holding_cost_eur": (stock * price).sum(axis=1) * HOLDING_RATE / 365,
        "lost_sales_eur": ((dem - sold) * price).sum(axis=1),
        "avg_demand_units": dem.sum(axis=1) / n_days,
    })
    out = []
    for cat, g in list(frame.groupby("category_id")) + [("all", frame)]:
        out.append({
            "policy": label, "category_id": cat,
            "stockout_rate": g["stockout_days"].sum() / g["open_days"].sum() * 100,
            "fill_rate": g["sold"].sum() / g["demand"].sum() * 100,
            "days_of_cover": g["avg_stock_units"].sum() / g["avg_demand_units"].sum(),
            "holding_cost_eur": g["holding_cost_eur"].sum(),
            "lost_sales_eur": g["lost_sales_eur"].sum(),
        })
    return pd.DataFrame(out)


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    keys, days, demand, open_, stock0, forecast = load_window()
    order = pd.read_csv(TABLES / "interval_order.csv").set_index("category_id")
    factors = {p: keys["category_id"].map(order[q]).to_numpy() for p, q in LEVELS.items()}
    tables = []
    for policy in ["current_rule", *LEVELS]:
        res = replay(policy, keys, days, demand, open_, stock0, forecast, factors)
        tables.append(kpis(res, keys, days, demand, open_, policy))
        print("done", policy, flush=True)
    table = pd.concat(tables, ignore_index=True).round(2)
    table["total_cost_eur"] = table["holding_cost_eur"] + table["lost_sales_eur"]
    table.to_csv(TABLES / "policy_kpis.csv", index=False)
    print(table[table["category_id"] == "all"].to_string(index=False))

    allc = table[table["category_id"] == "all"].set_index("policy")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    colors = [GREY, "#f4a261", MAIN, GOOD]
    names = ["Current rule", "Forecast 90%", "Forecast 95%", "Forecast 99%"]
    for ax, col, title in zip(axes, ["stockout_rate", "days_of_cover", "total_cost_eur"],
                              ["Stockout rate (%)", "Days of stock cover",
                               "Holding cost + lost sales (EUR)"]):
        ax.bar(names, allc[col], color=colors)
        for i, v in enumerate(allc[col]):
            ax.text(i, v, f"{v:,.1f}" if v < 1000 else f"{v / 1e6:.2f}M", ha="center",
                    va="bottom", fontsize=8)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=25)
    fig.suptitle("Policy replay, 2015-06-15 to 2015-07-31, all stores", y=1.04)
    save(fig, "inventory_01_policy_kpis")

    cat = table[table["category_id"] != "all"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for c, g in cat.groupby("category_id"):
        g = g.set_index("policy").loc[["current_rule", *LEVELS]]
        ax.plot(g["days_of_cover"], g["stockout_rate"], marker="o", color=CATEGORY_COLORS[c],
                label=c)
        ax.annotate("rule", (g["days_of_cover"].iloc[0], g["stockout_rate"].iloc[0]), fontsize=7)
    ax.set(title="Stock vs stockouts per category (rule, then forecast 90/95/99%)",
           xlabel="days of stock cover", ylabel="stockout rate (%)")
    ax.legend(ncol=2)
    save(fig, "inventory_02_tradeoff_by_category")


if __name__ == "__main__":
    main()
