"""Member 3 - supplier table and daily stock simulation.

Stock rule (docs/WORK_SPLIT.md, "Simulation rule for stock"):
  start stock = 14 days of average demand
  every Monday, order up to: expected demand over (lead time + 7 days) + safety stock
    expected demand = average daily demand of the last 28 days
    safety stock    = 1.65 x std of daily demand over the last 28 days x sqrt(lead time)
  real lead time = lead_time_mean_days +/- 1 day, 5% of orders arrive 3 days late
  when stock < demand: units_sold = stock and is_stockout = 1

Run from the repo root:  python data_generation/supply_chain.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
SYN = ROOT / "data" / "synthetic"
FIG = ROOT / "data_generation" / "figures"

REVIEW_DAYS = 7          # order every Monday
HISTORY_DAYS = 28        # window for expected demand and its std
START_COVER_DAYS = 14    # start stock = 14 days of average demand
Z = 1.65                 # 95% service level
LEAD_JITTER = 1          # real lead time = mean - 1, mean or mean + 1 (equal chance)
LATE_PROB = 0.05         # share of orders that arrive late
LATE_DAYS = 3

INVENTORY_COLS = ["store", "date", "category_id", "stock_start", "units_delivered",
                  "units_demand", "units_sold", "stock_end", "is_stockout"]


def make_supplier(category_master: pd.DataFrame) -> pd.DataFrame:
    """One supplier per category. The std is the std of the +/- 1 day jitter."""
    cm = category_master.reset_index(drop=True)
    jitter = np.arange(-LEAD_JITTER, LEAD_JITTER + 1)
    return pd.DataFrame({
        "supplier_id": [f"SUP{i + 1:02d}" for i in range(len(cm))],
        "category_id": cm["category_id"],
        "lead_time_mean_days": cm["lead_time_mean_days"].astype(int),
        "lead_time_std_days": round(float(jitter.std()), 2),
        "late_delivery_prob": LATE_PROB,
    })


def simulate_stock(sales: pd.DataFrame, lead_time_mean: dict, seed: int = SEED) -> pd.DataFrame:
    """Apply the stock rule to every store x category series.

    `sales` needs store, date, category_id, units_demand (and `open` if available).
    Returns one inventory row per input row, in the same order.

    Order of events on a day: stock_start (morning) + units_delivered -> sell -> stock_end.
    Orders are placed at the end of Monday and arrive on the morning of Monday + lead time.
    A delivery that falls on a closed day or on a day without records arrives on the
    next open day. Days without records (180 stores have none in 2014-H2) have no
    demand and no orders, and they are left out of the 28-day window.
    """
    rng = np.random.default_rng(seed)
    dates = pd.to_datetime(sales["date"])
    start = dates.min()
    calendar = pd.date_range(start, dates.max(), freq="D")
    n_d = len(calendar)

    keys = sales[["store", "category_id"]].drop_duplicates().sort_values(["store", "category_id"])
    keys = keys.reset_index(drop=True)
    s_idx = (sales[["store", "category_id"]].merge(keys.reset_index(), how="left")["index"]
             .to_numpy())
    d_idx = (dates - start).dt.days.to_numpy()
    n_s = len(keys)

    demand = np.full((n_s, n_d), np.nan)
    demand[s_idx, d_idx] = sales["units_demand"].to_numpy(float)
    recorded = ~np.isnan(demand)
    can_receive = recorded.copy()
    if "open" in sales.columns:
        can_receive[s_idx, d_idx] = sales["open"].to_numpy() == 1

    # next day (>= d) on which the store is open; n_d means "after the end"
    next_open = np.full((n_s, n_d + 1), n_d)
    for d in range(n_d - 1, -1, -1):
        next_open[:, d] = np.where(can_receive[:, d], d, next_open[:, d + 1])

    lead = keys["category_id"].map(lead_time_mean).to_numpy(int)
    first = demand[:, :HISTORY_DAYS]
    stock = np.ceil(START_COVER_DAYS * np.nan_to_num(np.nanmean(
        np.where(np.isnan(first).all(axis=1, keepdims=True), 0, first), axis=1)))
    pipeline = np.zeros((n_s, n_d + 1))        # units arriving on each day (last = never)
    out = {k: np.zeros((n_s, n_d)) for k in ("stock_start", "units_delivered", "units_sold",
                                             "stock_end")}
    rows = np.arange(n_s)
    is_monday = calendar.dayofweek == 0

    for d in range(n_d):
        need = np.nan_to_num(demand[:, d])
        delivered = pipeline[:, d]
        available = stock + delivered
        sold = np.minimum(need, available)
        out["stock_start"][:, d] = stock
        out["units_delivered"][:, d] = delivered
        out["units_sold"][:, d] = sold
        stock = available - sold
        out["stock_end"][:, d] = stock

        if is_monday[d]:
            hist = demand[:, max(0, d - HISTORY_DAYS + 1):d + 1]
            has_hist = (~np.isnan(hist)).any(axis=1) & recorded[:, d]
            h = np.where(np.isnan(hist).all(axis=1, keepdims=True), 0, hist)
            mu = np.nan_to_num(np.nanmean(h, axis=1))
            sd = np.nan_to_num(np.nanstd(h, axis=1))
            target = mu * (lead + REVIEW_DAYS) + Z * sd * np.sqrt(lead)
            on_order = pipeline[:, d + 1:n_d].sum(axis=1)
            qty = np.where(has_hist, np.maximum(0, np.ceil(target - stock - on_order)), 0)
            real_lead = lead + rng.integers(-LEAD_JITTER, LEAD_JITTER + 1, n_s)
            real_lead += np.where(rng.random(n_s) < LATE_PROB, LATE_DAYS, 0)
            arrive_day = np.minimum(d + real_lead, n_d)
            arrive = next_open[rows, arrive_day]
            np.add.at(pipeline, (rows, arrive), qty)

    inv = pd.DataFrame({
        "store": sales["store"].to_numpy(),
        "date": sales["date"].to_numpy(),
        "category_id": sales["category_id"].to_numpy(),
    })
    for k in ("stock_start", "units_delivered"):
        inv[k] = out[k][s_idx, d_idx].astype(np.int64)
    inv["units_demand"] = sales["units_demand"].to_numpy(np.int64)
    for k in ("units_sold", "stock_end"):
        inv[k] = out[k][s_idx, d_idx].astype(np.int64)
    inv["is_stockout"] = (inv["units_sold"] < inv["units_demand"]).astype(np.int8)
    return inv[INVENTORY_COLS]


def check_inventory(inv: pd.DataFrame) -> None:
    """Raises AssertionError if the stock rule is broken."""
    assert (inv[["stock_start", "units_delivered", "units_sold", "stock_end"]] >= 0).all().all(), \
        "negative stock"
    assert (inv["stock_start"] + inv["units_delivered"] - inv["units_sold"]
            == inv["stock_end"]).all(), "stock balance"
    assert (inv["units_sold"] <= inv["units_demand"]).all(), "sold more than demand"
    short = inv["units_sold"] < inv["units_demand"]
    assert (short == (inv["is_stockout"] == 1)).all(), "is_stockout flag"
    assert (inv.loc[short, "stock_end"] == 0).all(), "stockout but stock left"
    nxt = inv.groupby(["store", "category_id"])["stock_start"].shift(-1)
    prev_end = inv["stock_end"].where(nxt.notna())
    assert (nxt.dropna() == prev_end.dropna()).all(), "stock_start != previous stock_end"


def self_test() -> None:
    """Fake sample: 2 stores x 2 categories x 70 days, Sundays closed, store 2 has a gap."""
    rng = np.random.default_rng(0)
    days = pd.date_range("2013-01-01", periods=70, freq="D")
    rows = []
    for store in (1, 2):
        for cat in ("a", "b"):
            open_ = (days.dayofweek != 6).astype(int)
            units = rng.poisson(50, len(days)) * open_
            rows.append(pd.DataFrame({"store": store, "date": days.strftime("%Y-%m-%d"),
                                      "category_id": cat, "open": open_,
                                      "units_demand": units}))
    fake = pd.concat(rows, ignore_index=True)
    gap = (fake["store"] == 2) & fake["date"].between("2013-01-20", "2013-02-10")
    fake = fake[~gap].sort_values(["store", "date", "category_id"], ignore_index=True)
    inv = simulate_stock(fake, {"a": 2, "b": 6})
    check_inventory(inv)
    assert len(inv) == len(fake)
    assert inv["units_delivered"].sum() > 0, "no deliveries"
    closed = fake["open"].to_numpy() == 0
    assert (inv.loc[closed, "units_delivered"] == 0).all(), "delivery on a closed day"
    print("self test OK on a fake sample:", len(fake), "rows")


def stockout_summary(inv: pd.DataFrame, sales: pd.DataFrame) -> pd.DataFrame:
    """Stockout rate on open days with demand, and the share of units lost, per category."""
    o = inv[(sales["open"].to_numpy() == 1) & (inv["units_demand"] > 0)]
    g = o.groupby("category_id")
    res = pd.DataFrame({
        "open_days": g.size(),
        "stockout_days": g["is_stockout"].sum(),
        "stockout_rate": g["is_stockout"].mean(),
        "lost_units_share": 1 - g["units_sold"].sum() / g["units_demand"].sum(),
        "median_stock_cover_days": (o["stock_start"] / o.groupby(["store", "category_id"])
                                    ["units_demand"].transform("mean")).groupby(
                                        o["category_id"]).median(),
    })
    total = pd.DataFrame({
        "open_days": [len(o)], "stockout_days": [o["is_stockout"].sum()],
        "stockout_rate": [o["is_stockout"].mean()],
        "lost_units_share": [1 - o["units_sold"].sum() / o["units_demand"].sum()],
        "median_stock_cover_days": [np.nan],
    }, index=["all"])
    return pd.concat([res, total])


def make_plots(inv: pd.DataFrame, summary: pd.DataFrame, category_master: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG.mkdir(parents=True, exist_ok=True)
    one = inv[(inv["store"] == 1) & (inv["category_id"] == "skin_care_cosmetics")].copy()
    one["date"] = pd.to_datetime(one["date"])
    one = one[(one["date"] >= "2014-10-01") & (one["date"] <= "2015-01-31")]
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.plot(one["date"], one["stock_end"], color="#2a6f97", label="stock_end")
    ax.bar(one["date"], one["units_demand"], color="#f4a261", alpha=0.6, label="units_demand")
    dl = one[one["units_delivered"] > 0]
    ax.scatter(dl["date"], dl["units_delivered"], color="#6a994e", s=18, zorder=3,
               label="units_delivered")
    so = one[one["is_stockout"] == 1]
    ax.scatter(so["date"], np.zeros(len(so)), color="#c1121f", marker="x", s=40, zorder=4,
               label="stockout day")
    ax.set(title="Store 1, skin_care_cosmetics: stock, demand and deliveries", ylabel="units")
    ax.set_ylim(0, one["stock_end"].max() * 1.2)
    ax.legend(ncol=4, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "fig7_stock_example.png", dpi=110)
    plt.close(fig)

    s = summary.drop(index="all").reindex(category_master["category_id"])
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.axhspan(0.02, 0.08, color="#6a994e", alpha=0.12, lw=0, label="target 2-8%")
    ax.bar(s.index, s["stockout_rate"], color="#c1121f")
    for i, v in enumerate(s["stockout_rate"]):
        ax.text(i, v, f"{v:.1%}", ha="center", va="bottom", fontsize=9)
    ax.set(title="Stockout rate per category (open days with demand)", ylabel="share of days")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.tick_params(axis="x", rotation=20)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig8_stockout_rate.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    self_test()
    cm = pd.read_csv(SYN / "category_master.csv")
    supplier = make_supplier(cm)
    supplier.to_csv(SYN / "supplier.csv", index=False)

    sales = pd.read_parquet(SYN / "sales_category_daily.parquet")
    inv = simulate_stock(sales, dict(zip(cm["category_id"], cm["lead_time_mean_days"])))
    check_inventory(inv)
    inv.to_parquet(SYN / "inventory_daily.parquet", index=False)

    summary = stockout_summary(inv, sales)
    pd.set_option("display.width", 120)
    print(summary.round(4))
    make_plots(inv, summary, cm)
    print("saved", SYN / "supplier.csv", "and", SYN / "inventory_daily.parquet")
