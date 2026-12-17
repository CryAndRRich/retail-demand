# Owner: Duc
import json
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import STL, seasonal_decompose
from statsmodels.tsa.stattools import acf

from retail_demand.config import N_STATES, RAW, TABLES
from retail_demand.plots import ACCENT, GOOD, GREY, MAIN, save

YEAR_COLORS = [MAIN, ACCENT, GOOD]
DOW_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

QUESTIONS = {
    "Q1": "Which weekly and yearly patterns must a 14-day store forecast capture?",
    "Q2": "How large are promotion, holiday and Christmas effects, and what causes spikes?",
    "Q3": "How different are stores (type, assortment, Promo2, state, competition)?",
    "Q4": "Which data problems would break a forecast or the reorder rule?",
    "Q5": "Does the synthetic category data behave like real retail data? (realism.py)",
}


def to_snake(name):
    s = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s).lower()


def read_csv(name):
    df = pd.read_csv(RAW / name, dtype={"StateHoliday": "string"}, low_memory=False)
    df.columns = [to_snake(c) for c in df.columns]
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    return df


def load_kaggle():
    train, store, states = read_csv("train.csv"), read_csv("store.csv"), read_csv("store_states.csv")
    joined = train.merge(store, on="store", how="left").merge(states, on="store", how="left")
    return joined, train, store, states


def open_days(df):
    return df[(df["open"] == 1) & (df["sales"] > 0)]


def daily_series(df):
    g = df.groupby("date")
    out = pd.DataFrame({"total_sales": g["sales"].sum(), "stores": g["store"].nunique()})
    out["mean_per_store"] = out["total_sales"] / out["stores"]
    out["mean_per_open_store"] = open_days(df).groupby("date")["sales"].mean()
    return out.asfreq("D")


def euro(ax, axis="y"):
    fmt = FuncFormatter(lambda v, _: f"{v / 1e6:.1f}M" if abs(v) >= 1e6 else f"{v / 1e3:.0f}k")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def bar_labels(ax, bars, fmt="{:.2f}"):
    for b in bars:
        ax.annotate(fmt.format(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                    ha="center", va="bottom", fontsize=8)


def full_stores(df):
    n = df.groupby("store")["date"].nunique()
    return n[n == n.max()].index


def quality_profile(train, store, states, test=None):
    rows = []

    def add(dataset, dimension, check, n, total, status=None, detail=""):
        n = int(n)
        rows.append({"dataset": dataset, "dimension": dimension, "check": check,
                     "rows_affected": n, "pct": round(100 * n / total, 3),
                     "status": status or ("PASS" if n == 0 else "WARN"), "detail": detail})

    s, n = store, len(store)
    add("store.csv", "completeness", "missing competition_distance",
        s["competition_distance"].isna().sum(), n)
    add("store.csv", "completeness", "missing competition_open_since_month/year",
        s["competition_open_since_year"].isna().sum(), n)
    add("store.csv", "completeness", "Promo2 fields empty when promo2 = 0 (expected)",
        ((s["promo2"] == 0) & s["promo_interval"].isna()).sum(), n, "INFO")
    add("store.csv", "consistency", "promo2 = 1 but Promo2 fields empty",
        ((s["promo2"] == 1) & s["promo_interval"].isna()).sum(), n)
    add("store.csv", "consistency", "'Sept' instead of 'Sep' in promo_interval",
        s["promo_interval"].str.contains("Sept", na=False).sum(), n)
    old = s["competition_open_since_year"] < 1990
    add("store.csv", "validity", "competition_open_since_year < 1990", old.sum(), n,
        detail=", ".join(str(int(y)) for y in s.loc[old, "competition_open_since_year"]))
    add("store.csv", "uniqueness", "duplicate store", s["store"].duplicated().sum(), n)

    add("store_states.csv", "uniqueness", "duplicate store", states["store"].duplicated().sum(),
        len(states))
    add("store_states.csv", "integrity", "stores in store.csv without a state",
        (~s["store"].isin(states["store"])).sum(), n)
    add("store_states.csv", "validity", f"number of states != {N_STATES}",
        int(states["state"].nunique() != N_STATES), 1)

    t, n = train, len(train)
    add("train.csv", "completeness", "missing values (any column)", t.isna().any(axis=1).sum(), n)
    add("train.csv", "uniqueness", "duplicate (store, date)", t.duplicated(["store", "date"]).sum(), n)
    add("train.csv", "integrity", "store not in store.csv", (~t["store"].isin(s["store"])).sum(), n)
    add("train.csv", "validity", "state_holiday not in {0, a, b, c}",
        (~t["state_holiday"].isin(["0", "a", "b", "c"])).sum(), n,
        detail="raw CSV mixes numeric 0 and text '0'; must be read as text")
    add("train.csv", "validity", "negative sales or customers",
        ((t["sales"] < 0) | (t["customers"] < 0)).sum(), n)
    add("train.csv", "consistency", "day_of_week does not match date",
        (t["date"].dt.day_of_week + 1 != t["day_of_week"]).sum(), n)
    add("train.csv", "consistency", "closed (open = 0) but sales > 0",
        ((t["open"] == 0) & (t["sales"] > 0)).sum(), n)
    add("train.csv", "consistency", "closed days with sales = 0 (not real demand)",
        ((t["open"] == 0) & (t["sales"] == 0)).sum(), n, "INFO")
    add("train.csv", "accuracy", "open (open = 1) but sales = 0",
        ((t["open"] == 1) & (t["sales"] == 0)).sum(), n)

    gaps = date_gaps(t)
    top = gaps.groupby(["gap_start", "gap_end"]).size().sort_values(ascending=False).head(2)
    add("train.csv", "timeliness", "stores with missing dates", gaps["store"].nunique(),
        t["store"].nunique(),
        detail="; ".join(f"{a:%Y-%m-%d}..{b:%Y-%m-%d}: {k} stores" for (a, b), k in top.items()))
    full = t["store"].nunique() * t["date"].nunique()
    add("train.csv", "timeliness", "missing store-days in total", gaps["gap_days"].sum(), full)
    if test is not None:
        add("test.csv", "completeness", "missing open", test["open"].isna().sum(), len(test),
            detail="stores " + ", ".join(map(str, test.loc[test["open"].isna(), "store"].unique())))
    return pd.DataFrame(rows)


def date_gaps(train):
    all_days = pd.date_range(train["date"].min(), train["date"].max())
    rows = []
    for store, g in train.groupby("store"):
        missing = all_days.difference(g["date"])
        if len(missing) == 0:
            continue
        block = (missing.to_series().diff() != pd.Timedelta(days=1)).cumsum()
        for _, b in missing.to_series().groupby(block.values):
            rows.append({"store": store, "gap_start": b.min(), "gap_end": b.max(),
                         "gap_days": len(b)})
    return pd.DataFrame(rows, columns=["store", "gap_start", "gap_end", "gap_days"])


def overview(df):
    o = open_days(df)
    return {
        "rows": len(df), "stores": int(df["store"].nunique()), "dates": int(df["date"].nunique()),
        "date_min": f"{df['date'].min():%Y-%m-%d}", "date_max": f"{df['date'].max():%Y-%m-%d}",
        "row_meaning": "one store on one day (open or closed)",
        "open_rows": int((df["open"] == 1).sum()), "closed_rows": int((df["open"] == 0).sum()),
        "open_zero_sales_rows": int(((df["open"] == 1) & (df["sales"] == 0)).sum()),
        "mean_sales_open_day": round(float(o["sales"].mean()), 1),
        "median_sales_open_day": float(o["sales"].median()),
        "stores_by_type": df.groupby("store_type")["store"].nunique().to_dict(),
        "stores_by_assortment": df.groupby("assortment")["store"].nunique().to_dict(),
    }


def distribution(df):
    s = open_days(df)["sales"]
    cv = open_days(df).groupby("store")["sales"].agg(lambda x: x.std() / x.mean())
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].hist(s, bins=120, color=MAIN)
    axes[0].axvline(s.median(), color="black", lw=1, ls="--", label=f"median {s.median():,.0f}")
    axes[0].set(title="Daily sales per open store", xlabel="Sales (EUR)", ylabel="Store-days")
    axes[0].legend()
    euro(axes[0], "x")
    axes[1].hist(cv, bins=50, color=MAIN)
    axes[1].set(title="Coefficient of variation per store", xlabel="CV (std / mean)",
                ylabel="Stores")
    save(fig, "eda_01_sales_distribution")
    return {"skewness": round(float(s.skew()), 3), "kurtosis": round(float(s.kurt()), 3),
            "p99_p50": round(float(s.quantile(0.99) / s.median()), 3),
            "store_cv_median": round(float(cv.median()), 3)}


def trend(df):
    d = daily_series(df)
    fig, axes = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True)
    for ax, col, title in [(axes[0], "total_sales", "Total daily sales (all stores)"),
                           (axes[1], "mean_per_store", "Mean daily sales per reporting store")]:
        ax.plot(d.index, d[col], color=GREY, lw=0.6, label="daily")
        ax.plot(d.index, d[col].rolling(30, center=True).mean(), color=MAIN, lw=2,
                label="30-day average")
        ax.set_title(title)
        euro(ax)
    axes[0].axvspan(pd.Timestamp("2014-07-01"), pd.Timestamp("2014-12-31"), color=ACCENT,
                    alpha=0.1, label="180 stores missing")
    axes[0].legend(loc="upper left", ncols=3)
    save(fig, "eda_02_trend_daily_sales")

    stores = full_stores(df)
    ss = df[df["store"].isin(stores)]
    key = [ss["date"].dt.year.rename("year"), ss["date"].dt.month.rename("month")]
    m = (ss.groupby(key)["sales"].sum() / len(stores) / ss.groupby(key)["date"].nunique()).unstack(0)
    yoy = {f"{y}_vs_{y - 1}_jan_jul": round(float(m.loc[1:7, y].sum() / m.loc[1:7, y - 1].sum() - 1), 4)
           for y in m.columns[1:]}
    yoy["2014_vs_2013_full_year"] = round(float(m[2014].sum() / m[2013].sum() - 1), 4)

    fig, ax = plt.subplots(figsize=(10, 4))
    for i, y in enumerate(m.columns):
        ax.plot(m.index, m[y], marker="o", ms=4, color=YEAR_COLORS[i], label=str(y))
    ax.set_xticks(range(1, 13), MONTH_NAMES)
    ax.set(title="Year over year: mean daily sales per store (same-store basis)",
           ylabel="Sales per store-day")
    ax.legend()
    save(fig, "eda_03_trend_year_over_year")
    return {"same_store_count": len(stores), "yoy_growth": yoy}


def seasonality(df):
    o = open_days(df)
    mean = o["sales"].mean()
    dow = o.groupby(o["date"].dt.day_of_week)["sales"].mean() / mean
    open_share = df.groupby(df["date"].dt.day_of_week)["open"].mean()
    month = o.groupby(o["date"].dt.month)["sales"].mean() / mean
    dom = o.groupby(o["date"].dt.day)["sales"].mean() / mean

    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    bars = axes[0, 0].bar(range(7), dow.values, color=MAIN, width=0.6)
    bars[6].set_color(GREY)
    bar_labels(axes[0, 0], bars)
    axes[0, 0].axhline(1, color="black", lw=0.8, ls="--")
    axes[0, 0].set_xticks(range(7), DOW_NAMES)
    axes[0, 0].set(title="Day of week (index, open days)", ylabel="Sales index (1 = average)")
    bars = axes[0, 1].bar(range(7), open_share.values, color=GREY, width=0.6)
    bar_labels(axes[0, 1], bars, "{:.0%}")
    axes[0, 1].set_xticks(range(7), DOW_NAMES)
    axes[0, 1].set(title="Share of stores open", ylim=(0, 1.12))
    bars = axes[1, 0].bar(range(12), month.values, color=MAIN, width=0.6)
    bars[-1].set_color(ACCENT)
    axes[1, 0].axhline(1, color="black", lw=0.8, ls="--")
    axes[1, 0].set_xticks(range(12), MONTH_NAMES)
    axes[1, 0].set(title="Month (index, open days)", ylabel="Sales index", ylim=(0.8, 1.3))
    axes[1, 1].plot(dom.index, dom.values, marker="o", ms=3, color=MAIN)
    axes[1, 1].axhline(1, color="black", lw=0.8, ls="--")
    axes[1, 1].set(title="Day of month (index, open days)", xlabel="Day of month",
                   ylabel="Sales index")
    save(fig, "eda_04_seasonality_dow_month_dom")

    by_day = o.groupby("date")["sales"].mean() / mean
    fig, ax = plt.subplots(figsize=(11, 4))
    for i, y in enumerate(sorted(o["date"].dt.year.unique())):
        s = by_day[f"{y}-11-15":f"{y}-12-31"]
        if len(s):
            ax.plot((s.index - pd.Timestamp(f"{y}-12-25")).days, s.values, marker="o", ms=3,
                    lw=1.2, color=YEAR_COLORS[i], label=str(y))
    ax.axvline(0, color="black", lw=0.8, ls="--")
    ax.set(title="December peak: daily sales index around Christmas (open stores)",
           xlabel="Days relative to 25 December", ylabel="Sales index (1 = average)")
    ax.legend()
    save(fig, "eda_05_december_peak")

    pre_xmas = o[(o["date"].dt.month == 12) & o["date"].dt.day.between(18, 23)]["sales"].mean()
    weekday = o[o["date"].dt.day_of_week < 5]["sales"].mean()
    saturday = o[o["date"].dt.day_of_week == 5]["sales"].mean()
    return {
        "dow_index": dow.round(4).to_dict(),
        "open_share_by_dow": open_share.round(4).to_dict(),
        "month_index": month.round(4).to_dict(),
        "december_index": round(float(month[12]), 4),
        "pre_christmas_index_18_23": round(float(pre_xmas / mean), 4),
        "saturday_weekday_ratio": round(float(saturday / weekday), 4),
        "day_of_month_max": [int(dom.idxmax()), round(float(dom.max()), 3)],
        "day_of_month_min": [int(dom.idxmin()), round(float(dom.min()), 3)],
    }


def autocorrelation(df):
    d = daily_series(df)
    s = d["mean_per_store"].interpolate()
    fig, axes = plt.subplots(3, 1, figsize=(12, 9))
    plot_acf(s, lags=400, ax=axes[0], marker=None, color=MAIN)
    for lag in (7, 14, 364):
        axes[0].axvline(lag, color=ACCENT, lw=0.8, ls=":")
    axes[0].set_title("ACF of mean daily sales per store, lags 0-400 (dotted: 7, 14, 364)")
    plot_acf(s, lags=60, ax=axes[1], color=MAIN)
    axes[1].set_title("ACF, lags 0-60 (weekly cycle)")
    plot_pacf(s, lags=60, ax=axes[2], method="ywm", color=MAIN)
    axes[2].set_title("PACF, lags 0-60")
    for ax in axes:
        ax.set_xlabel("Lag (days)")
    save(fig, "eda_06_acf_pacf_total_sales")
    a = acf(s, nlags=400)
    a_open = acf(d["mean_per_open_store"].values, nlags=28, missing="conservative")
    return {"acf_all_days": {lag: round(float(a[lag]), 4) for lag in (1, 7, 14, 28, 364, 365)},
            "acf_open_days": {lag: round(float(a_open[lag]), 4) for lag in (1, 7, 14, 28)}}


def strength(res):
    r = pd.Series(res.resid).dropna()
    t, s = pd.Series(res.trend)[r.index], pd.Series(res.seasonal)[r.index]
    return {"trend_strength": round(max(0.0, 1 - r.var() / (t + r).var()), 3),
            "seasonal_strength": round(max(0.0, 1 - r.var() / (s + r).var()), 3)}


def plot_decomposition(axes, observed, res, color, title):
    for ax, name, val in zip(axes, ["observed", "trend", "seasonal", "residual"],
                             [observed, res.trend, res.seasonal, res.resid]):
        if name == "residual":
            ax.scatter(val.index, val.values, s=2, color=color)
        else:
            ax.plot(val.index, val.values, color=color, lw=2 if name == "trend" else 0.9)
        ax.set_ylabel(name)
    axes[0].set_title(title)


def decomposition(df):
    s = daily_series(df)["mean_per_store"].interpolate()
    stl = STL(s, period=7, robust=True).fit()
    fig, axes = plt.subplots(4, 1, figsize=(12, 8), sharex=True)
    plot_decomposition(axes, s, stl, MAIN, "STL decomposition, mean daily sales per store (period 7)")
    save(fig, "eda_07_decomposition_total_weekly")

    weekly = s.resample("W-SUN").mean().iloc[1:-1]
    classical = seasonal_decompose(weekly, period=52, model="additive")
    fig, axes = plt.subplots(4, 1, figsize=(12, 8), sharex=True)
    plot_decomposition(axes, weekly, classical, MAIN,
                       "Classical decomposition of weekly mean sales (period 52 weeks)")
    save(fig, "eda_08_decomposition_total_yearly")

    means = open_days(df).groupby(["store_type", "store"])["sales"].mean().reset_index()
    means = means[means["store"].isin(full_stores(df))]
    picks = [(t, int(g.sort_values("sales").iloc[len(g) // 2]["store"]))
             for t, g in means.groupby("store_type")][:3]
    fig, axes = plt.subplots(4, 3, figsize=(14, 8), sharex=True)
    stores = {}
    for j, (t, store) in enumerate(picks):
        x = df[df["store"] == store].set_index("date")["sales"].asfreq("D").fillna(0)
        res = STL(x, period=7, robust=True).fit()
        plot_decomposition(axes[:, j], x, res, YEAR_COLORS[j], f"Store {store} (type {t})")
        stores[store] = {"store_type": t, **strength(res)}
    for ax in axes[-1]:
        ax.tick_params(axis="x", rotation=45)
    save(fig, "eda_09_decomposition_example_stores")
    return {"total_weekly_stl": strength(stl), "total_yearly_classical": strength(classical),
            "example_stores": stores}


def days_after_reopen(df):
    d = df.sort_values(["store", "date"]).reset_index(drop=True)
    closed = (d["open"] == 0).astype(int)
    block = (closed != closed.groupby(d["store"]).shift()).groupby(d["store"]).cumsum()
    run = closed.groupby([d["store"], block]).transform("sum")
    long_closed = (closed == 1) & (run >= 3)
    reopen = (d["open"] == 1) & long_closed.groupby(d["store"]).shift(1, fill_value=False)
    n_reopen = reopen.groupby(d["store"]).cumsum()
    day = d.groupby([d["store"], n_reopen]).cumcount() + 1
    d["days_after_reopen"] = np.where(n_reopen > 0, day, np.nan)
    return d, int(reopen.sum())


def spikes(df):
    o = open_days(df)
    uplift = o.loc[o["promo"] == 1, "sales"].mean() / o.loc[o["promo"] == 0, "sales"].mean() - 1
    by_store = o.groupby(["store", "promo"])["sales"].mean().unstack()
    by_dow = o.groupby([o["date"].dt.day_of_week, "promo"])["sales"].mean().unstack()
    holiday = o["state_holiday"].map({"0": "none", "a": "public", "b": "Easter", "c": "Christmas"})
    hol = o.groupby(holiday)["sales"].agg(["mean", "size"])
    hol["index"] = hol["mean"] / hol.loc["none", "mean"]
    school = o.groupby("school_holiday")["sales"].mean()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    x = np.arange(len(by_dow))
    axes[0].bar(x - 0.19, by_dow[0], 0.38, color=GREY, label="no promo")
    axes[0].bar(x + 0.19, by_dow[1].reindex(by_dow.index), 0.38, color=MAIN, label="promo")
    axes[0].set_xticks(x, [DOW_NAMES[i] for i in by_dow.index])
    axes[0].set(title=f"Promo uplift by weekday (overall {uplift:+.0%})",
                ylabel="Mean sales per open store")
    axes[0].legend()
    order = ["none", "public", "Easter", "Christmas"]
    bars = axes[1].bar(order, hol.loc[order, "index"], color=MAIN, width=0.55)
    bar_labels(axes[1], bars)
    axes[1].axhline(1, color="black", lw=0.8, ls="--")
    axes[1].set(title="Open stores on state holidays (index vs normal day)", ylabel="Sales index")
    save(fig, "eda_10_promo_and_holiday_effects")

    d, n_reopen = days_after_reopen(df)
    d["idx"] = d["sales"] / d["store"].map(open_days(d).groupby("store")["sales"].mean())
    reopen = d[(d["open"] == 1) & (d["days_after_reopen"] <= 7)].groupby("days_after_reopen")["idx"].mean()
    hdays = d.loc[d["state_holiday"] == "a", ["store", "date"]]
    window = {}
    for k in range(-3, 4):
        m = hdays.assign(date=hdays["date"] + pd.Timedelta(days=k)).merge(d, on=["store", "date"])
        window[k] = m.loc[m["open"] == 1, "idx"].mean()
    window = pd.Series(window)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(window.index, window.values, marker="o", color=MAIN)
    axes[0].axvline(0, color="black", lw=0.8, ls="--")
    axes[0].axhline(1, color=GREY, lw=0.8)
    axes[0].set(title="Sales around a public holiday (open stores)",
                xlabel="Days relative to holiday", ylabel="Index vs store mean")
    bars = axes[1].bar(reopen.index.astype(int), reopen.values, color=MAIN, width=0.6)
    bar_labels(axes[1], bars)
    axes[1].axhline(1, color=GREY, lw=0.8)
    axes[1].set(title="Reopening after a closure of 3+ days", xlabel="Day after reopening",
                ylabel="Index vs store mean")
    save(fig, "eda_11_holiday_window_and_reopening")

    o = open_days(d)
    grp = [o["store"], o["date"].dt.day_of_week]
    med = o.groupby(grp)["sales"].transform("median")
    mad = (o["sales"] - med).abs().groupby(grp).transform("median")
    out = o[(o["sales"] - med) / (1.4826 * mad.replace(0, np.nan)) > 5]
    explained = ((out["promo"] == 1) | (out["date"].dt.month == 12) | (out["days_after_reopen"] <= 7)).mean()
    return {
        "promo_uplift": round(float(uplift), 4),
        "promo_uplift_store_median": round(float((by_store[1] / by_store[0] - 1).median()), 4),
        "promo_uplift_by_dow": (by_dow[1] / by_dow[0] - 1).dropna().round(4).to_dict(),
        "holiday_index": hol["index"].round(3).to_dict(),
        "holiday_open_rows": hol["size"].to_dict(),
        "school_holiday_uplift": round(float(school[1] / school[0] - 1), 4),
        "pre_holiday_index": round(float(window[-1]), 3),
        "post_holiday_index": round(float(window[1]), 3),
        "reopen_index_by_day": {int(k): round(float(v), 3) for k, v in reopen.items()},
        "reopen_events": n_reopen,
        "outlier_days_robust_z_gt5": len(out),
        "outliers_explained_by_promo_dec_reopen": round(float(explained), 3),
    }


def store_table(df):
    o = open_days(df)
    st = o.groupby("store").agg(
        mean_sales=("sales", "mean"), cv=("sales", lambda s: s.std() / s.mean()),
        customers=("customers", "mean"), store_type=("store_type", "first"),
        assortment=("assortment", "first"), promo2=("promo2", "first"), state=("state", "first"),
        competition_distance=("competition_distance", "first"))
    st["sales_per_customer"] = st["mean_sales"] / st["customers"]
    st["competition_bin"] = pd.cut(st["competition_distance"], [0, 500, 2000, 5000, 20000, np.inf],
                                   labels=["<0.5 km", "0.5-2 km", "2-5 km", "5-20 km", ">20 km"])
    sundays = o[o["date"].dt.day_of_week == 6].groupby("store").size()
    st["opens_sunday"] = st.index.isin(sundays[sundays > 10].index)
    return st


def comparisons(df):
    st = store_table(df)

    def box(ax, col, title, value="mean_sales"):
        is_cat = st[col].dtype.name == "category"
        groups = list(st[col].cat.categories) if is_cat else sorted(st[col].unique())
        data = [st.loc[st[col] == g, value] for g in groups]
        ax.boxplot(data, tick_labels=[str(g) for g in groups], showfliers=False)
        ax.set(title=title, ylabel="Mean sales per open day" if value == "mean_sales" else value)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    box(axes[0, 0], "store_type", "Store type")
    box(axes[0, 1], "assortment", "Assortment (a basic, b extra, c extended)")
    box(axes[1, 0], "promo2", "Promo2 (0 = no, 1 = yes)")
    box(axes[1, 1], "competition_bin", "Distance to nearest competitor")
    save(fig, "eda_12_store_comparisons")

    by_state = st.groupby("state")["mean_sales"].agg(["size", "mean"]).sort_values("mean")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    bars = ax.barh(by_state.index, by_state["mean"], color=MAIN, height=0.6)
    for b, n in zip(bars, by_state["size"]):
        ax.annotate(f"{b.get_width():,.0f} ({n} stores)", (b.get_width(), b.get_y() + 0.3),
                    xytext=(4, 0), textcoords="offset points", va="center", fontsize=8)
    ax.set(title="Mean daily sales per store by German state", xlabel="Mean sales per open day",
           xlim=(0, by_state["mean"].max() * 1.3))
    save(fig, "eda_13_state_comparison")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    box(axes[0], "store_type", "Day-to-day variability by store type", value="cv")
    types = sorted(st["store_type"].unique())
    for t, c in zip(types, [MAIN, ACCENT, GOOD, GREY]):
        g = st[st["store_type"] == t]
        axes[1].scatter(g["mean_sales"], g["sales_per_customer"], s=10, alpha=0.6, color=c,
                        label=f"type {t}")
    axes[1].set(title="Store size vs basket value", xlabel="Mean sales per open day",
                ylabel="Sales per customer (EUR)")
    axes[1].legend()
    save(fig, "eda_14_store_variance_and_basket")

    def table(col):
        g = st.groupby(col, observed=True)
        return pd.DataFrame({"stores": g.size(), "mean_sales": g["mean_sales"].mean().round(1),
                             "median_cv": g["cv"].median().round(3)}).to_dict(orient="index")

    return {
        "by_store_type": table("store_type"), "by_assortment": table("assortment"),
        "by_promo2": table("promo2"), "by_state": table("state"),
        "by_competition_bin": table("competition_bin"),
        "sales_per_customer_by_type": st.groupby("store_type")["sales_per_customer"].median().round(2).to_dict(),
        "competition_distance_spearman": round(float(
            st["competition_distance"].corr(st["mean_sales"], method="spearman")), 3),
        "stores_open_on_sunday": int(st["opens_sunday"].sum()),
    }


STEPS = [distribution, trend, seasonality, autocorrelation, decomposition, spikes, comparisons]


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return None if np.isnan(x) else round(float(x), 4)
    return x


def run_all(df):
    results = {"questions": QUESTIONS, "overview": overview(df)}
    for step in STEPS:
        print("Part A:", step.__name__)
        results[step.__name__] = step(df)
    return results


def main():
    df, train, store, states = load_kaggle()
    test = read_csv("test.csv") if (RAW / "test.csv").exists() else None
    TABLES.mkdir(parents=True, exist_ok=True)
    quality = quality_profile(train, store, states, test)
    quality.to_csv(TABLES / "kaggle_quality.csv", index=False)
    results = run_all(df)
    with open(TABLES / "kaggle_eda.json", "w") as f:
        json.dump(jsonable(results), f, indent=1)
    print(quality[quality["status"] != "PASS"].to_string(index=False))
    print("Wrote", TABLES / "kaggle_eda.json", "and", TABLES / "kaggle_quality.csv")


if __name__ == "__main__":
    main()
