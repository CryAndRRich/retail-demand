"""Author: Tran Nam Hai"""

import numpy as np
import pandas as pd

from retail_demand.config import (FIGURES, HISTORY_DAYS, INTERIM, INVENTORY_COLS, LATE_DAYS, LATE_PROB,
                                  LEAD_JITTER, REVIEW_DAYS, SEED, Z)
from retail_demand.series import next_open_day, series_index

START_COVER_DAYS = 14


def make_supplier(category_master: pd.DataFrame) -> pd.DataFrame:
    categories = category_master.reset_index(drop=True)
    jitter = np.arange(-LEAD_JITTER, LEAD_JITTER + 1)
    return pd.DataFrame({
        "supplier_id": [f"SUP{index + 1:02d}" for index in range(len(categories))],
        "category_id": categories["category_id"],
        "lead_time_mean_days": categories["lead_time_mean_days"].astype(int),
        "lead_time_std_days": round(float(jitter.std()), 2),
        "late_delivery_prob": LATE_PROB,
    })


def simulate_stock(sales: pd.DataFrame, lead_time_mean: dict, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.to_datetime(sales["date"])
    calendar = pd.date_range(dates.min(), dates.max(), freq="D")
    n_days = len(calendar)

    keys, row_idx, day_idx = series_index(sales, calendar[0])
    n_series = len(keys)

    demand = np.full((n_series, n_days), np.nan)
    demand[row_idx, day_idx] = sales["units_demand"].to_numpy(float)
    recorded = ~np.isnan(demand)
    can_receive = recorded.copy()
    if "open" in sales.columns:
        can_receive[row_idx, day_idx] = sales["open"].to_numpy() == 1

    next_open = next_open_day(can_receive)

    lead = keys["category_id"].map(lead_time_mean).to_numpy(int)
    first = demand[:, :HISTORY_DAYS]
    stock = np.ceil(START_COVER_DAYS * np.nan_to_num(np.nanmean(
        np.where(np.isnan(first).all(axis=1, keepdims=True), 0, first), axis=1)))
    pipeline = np.zeros((n_series, n_days + 1))
    out = {name: np.zeros((n_series, n_days)) for name in ("stock_start", "units_delivered", "units_sold",
                                                           "stock_end")}
    rows = np.arange(n_series)
    is_monday = calendar.dayofweek == 0

    for day in range(n_days):
        need = np.nan_to_num(demand[:, day])
        delivered = pipeline[:, day]
        available = stock + delivered
        sold = np.minimum(need, available)
        out["stock_start"][:, day] = stock
        out["units_delivered"][:, day] = delivered
        out["units_sold"][:, day] = sold
        stock = available - sold
        out["stock_end"][:, day] = stock

        if is_monday[day]:
            hist = demand[:, max(0, day - HISTORY_DAYS + 1):day + 1]
            has_hist = (~np.isnan(hist)).any(axis=1) & recorded[:, day]
            known = np.where(np.isnan(hist).all(axis=1, keepdims=True), 0, hist)
            mean = np.nan_to_num(np.nanmean(known, axis=1))
            spread = np.nan_to_num(np.nanstd(known, axis=1))
            target = mean * (lead + REVIEW_DAYS) + Z * spread * np.sqrt(lead)
            on_order = pipeline[:, day + 1:n_days].sum(axis=1)
            quantity = np.where(has_hist, np.maximum(0, np.ceil(target - stock - on_order)), 0)
            real_lead = lead + rng.integers(-LEAD_JITTER, LEAD_JITTER + 1, n_series)
            real_lead += np.where(rng.random(n_series) < LATE_PROB, LATE_DAYS, 0)
            arrive_day = np.minimum(day + real_lead, n_days)
            arrive = next_open[rows, arrive_day]
            np.add.at(pipeline, (rows, arrive), quantity)

    inventory = pd.DataFrame({
        "store": sales["store"].to_numpy(),
        "date": sales["date"].to_numpy(),
        "category_id": sales["category_id"].to_numpy(),
    })
    for name in ("stock_start", "units_delivered"):
        inventory[name] = out[name][row_idx, day_idx].astype(np.int64)
    inventory["units_demand"] = sales["units_demand"].to_numpy(np.int64)
    for name in ("units_sold", "stock_end"):
        inventory[name] = out[name][row_idx, day_idx].astype(np.int64)
    inventory["is_stockout"] = (inventory["units_sold"] < inventory["units_demand"]).astype(np.int8)
    return inventory[INVENTORY_COLS]


def check_inventory(inventory: pd.DataFrame) -> None:
    assert (inventory[["stock_start", "units_delivered", "units_sold", "stock_end"]] >= 0).all().all(), \
        "negative stock"
    assert (inventory["stock_start"] + inventory["units_delivered"] - inventory["units_sold"]
            == inventory["stock_end"]).all(), "stock balance"
    assert (inventory["units_sold"] <= inventory["units_demand"]).all(), "sold more than demand"
    short = inventory["units_sold"] < inventory["units_demand"]
    assert (short == (inventory["is_stockout"] == 1)).all(), "is_stockout flag"
    assert (inventory.loc[short, "stock_end"] == 0).all(), "stockout but stock left"
    next_start = inventory.groupby(["store", "category_id"])["stock_start"].shift(-1)
    prev_end = inventory["stock_end"].where(next_start.notna())
    assert (next_start.dropna() == prev_end.dropna()).all(), "stock_start != previous stock_end"


def stockout_summary(inventory: pd.DataFrame, sales: pd.DataFrame) -> pd.DataFrame:
    active = inventory[(sales["open"].to_numpy() == 1) & (inventory["units_demand"] > 0)]
    groups = active.groupby("category_id")
    result = pd.DataFrame({
        "open_days": groups.size(),
        "stockout_days": groups["is_stockout"].sum(),
        "stockout_rate": groups["is_stockout"].mean(),
        "lost_units_share": 1 - groups["units_sold"].sum() / groups["units_demand"].sum(),
        "median_stock_cover_days": (active["stock_start"] / active.groupby(["store", "category_id"])
                                    ["units_demand"].transform("mean")).groupby(
                                           active["category_id"]).median(),
    })
    total = pd.DataFrame({
        "open_days": [len(active)], "stockout_days": [active["is_stockout"].sum()],
        "stockout_rate": [active["is_stockout"].mean()],
        "lost_units_share": [1 - active["units_sold"].sum() / active["units_demand"].sum()],
        "median_stock_cover_days": [np.nan],
    }, index=["all"])
    return pd.concat([result, total])


def make_plots(inventory: pd.DataFrame, summary: pd.DataFrame, category_master: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES.mkdir(parents=True, exist_ok=True)
    example = inventory[(inventory["store"] == 1) & (inventory["category_id"] == "skin_care_cosmetics")].copy()
    example["date"] = pd.to_datetime(example["date"])
    example = example[(example["date"] >= "2014-10-01") & (example["date"] <= "2015-01-31")]
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.plot(example["date"], example["stock_end"], color="#2a6f97", label="stock_end")
    ax.bar(example["date"], example["units_demand"], color="#f4a261", alpha=0.6, label="units_demand")
    deliveries = example[example["units_delivered"] > 0]
    ax.scatter(deliveries["date"], deliveries["units_delivered"], color="#6a994e", s=18, zorder=3,
               label="units_delivered")
    stockouts = example[example["is_stockout"] == 1]
    ax.scatter(stockouts["date"], np.zeros(len(stockouts)), color="#c1121f", marker="x", s=40, zorder=4,
               label="stockout day")
    ax.set(title="Store 1, skin_care_cosmetics: stock, demand and deliveries", ylabel="units")
    ax.set_ylim(0, example["stock_end"].max() * 1.2)
    ax.legend(ncol=4, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURES / "data_07_stock_example.png", dpi=110)
    plt.close(fig)

    rates = summary.drop(index="all").reindex(category_master["category_id"])
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.axhspan(0.02, 0.08, color="#6a994e", alpha=0.12, lw=0, label="target 2-8%")
    ax.bar(rates.index, rates["stockout_rate"], color="#c1121f")
    for index, rate in enumerate(rates["stockout_rate"]):
        ax.text(index, rate, f"{rate:.1%}", ha="center", va="bottom", fontsize=9)
    ax.set(title="Stockout rate per category (open days with demand)", ylabel="share of days")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.tick_params(axis="x", rotation=20)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "data_08_stockout_rate.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    categories = pd.read_csv(INTERIM / "category_master.csv")
    supplier = make_supplier(categories)
    supplier.to_csv(INTERIM / "supplier.csv", index=False)

    sales = pd.read_parquet(INTERIM / "sales_category_daily.parquet")
    inventory = simulate_stock(sales, dict(zip(categories["category_id"], categories["lead_time_mean_days"])))
    check_inventory(inventory)
    inventory.to_parquet(INTERIM / "inventory_daily.parquet", index=False)

    summary = stockout_summary(inventory, sales)
    pd.set_option("display.width", 120)
    print(summary.round(4))
    make_plots(inventory, summary, categories)
    print("saved", INTERIM / "supplier.csv", "and", INTERIM / "inventory_daily.parquet")
