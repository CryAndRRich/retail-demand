"""Part A: EDA of the Kaggle Rossmann data (7-step EDA process, lecture 3.2).

Each public function takes the joined Kaggle table (train + store + state),
saves its figures through the FigureRegistry and returns a dict of numbers that
go into the README / report.
"""
from __future__ import annotations

import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import STL, seasonal_decompose
from statsmodels.tsa.stattools import acf

from . import plotting as P

log = logging.getLogger(__name__)

QUESTIONS = {
    "Q1": "Which weekly and yearly patterns must a 14-day store forecast capture?",
    "Q2": "How large are promotion, holiday and Christmas effects, and what causes spikes?",
    "Q3": "How different are stores (type, assortment, Promo2, state, competition) - "
          "does one model fit all?",
    "Q4": "Which data problems (gaps, closed days, zero sales) would break a forecast "
          "or the reorder rule?",
    "Q5": "Does the synthetic category data behave like real retail data (realism check)?",
}
DOW_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct",
               "Nov", "Dec"]


def _open(df: pd.DataFrame) -> pd.DataFrame:
    return df[(df["open"] == 1) & (df["sales"] > 0)]


def daily_series(df: pd.DataFrame) -> pd.DataFrame:
    """One row per date: total sales, reporting stores, mean sales per store."""
    g = df.groupby("date")
    out = pd.DataFrame({
        "total_sales": g["sales"].sum(),
        "stores_reporting": g["store"].nunique(),
        "stores_open": g["open"].sum(),
    })
    out["mean_per_store"] = out["total_sales"] / out["stores_reporting"]
    o = _open(df).groupby("date")["sales"].mean()
    out["mean_per_open_store"] = o
    return out.asfreq("D")

# 1-2. Overview
def overview(df: pd.DataFrame) -> dict:
    o = _open(df)
    return {
        "rows": len(df),
        "stores": int(df["store"].nunique()),
        "dates": int(df["date"].nunique()),
        "date_min": f"{df['date'].min():%Y-%m-%d}",
        "date_max": f"{df['date'].max():%Y-%m-%d}",
        "row_meaning": "one store on one day (open or closed)",
        "open_rows": int((df["open"] == 1).sum()),
        "closed_rows": int((df["open"] == 0).sum()),
        "open_zero_sales_rows": int(((df["open"] == 1) & (df["sales"] == 0)).sum()),
        "mean_sales_open_day": float(o["sales"].mean()),
        "median_sales_open_day": float(o["sales"].median()),
        "total_sales_eur": float(df["sales"].sum()),
        "store_types": df.groupby("store_type")["store"].nunique().to_dict(),
        "assortments": df.groupby("assortment")["store"].nunique().to_dict(),
    }


def distribution(df: pd.DataFrame, reg: P.FigureRegistry) -> dict:
    o = _open(df)
    s = o["sales"]
    cv = o.groupby("store")["sales"].agg(lambda x: x.std() / x.mean())
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].hist(s, bins=120, color=P.KAGGLE_COLOR, edgecolor=P.SURFACE, linewidth=0.3)
    axes[0].axvline(s.median(), color=P.INK, lw=1, ls="--")
    axes[0].annotate(f"median €{s.median():,.0f}", (s.median(), axes[0].get_ylim()[1] * 0.9),
                     xytext=(6, 0), textcoords="offset points", fontsize=9)
    axes[0].set(title="Daily sales per open store", xlabel="Sales (€)", ylabel="Store-days")
    P.euro_formatter(axes[0], "x")
    axes[1].hist(cv, bins=50, color=P.KAGGLE_COLOR, edgecolor=P.SURFACE, linewidth=0.3)
    axes[1].set(title="Coefficient of variation per store", xlabel="CV (std / mean)",
                ylabel="Stores")
    reg.save(fig, "sales_distribution", "Q4",
             f"Open-day sales are right-skewed (skew {s.skew():.2f}, p99/p50 "
             f"{s.quantile(.99)/s.median():.2f}); median store CV {cv.median():.2f}.")
    return {"skewness": float(s.skew()), "kurtosis": float(s.kurt()),
            "p99_p50": float(s.quantile(.99) / s.median()),
            "store_cv_median": float(cv.median())}


# ---------------------------------------------------------------------------
# 3. Trend
# ---------------------------------------------------------------------------
def trend(df: pd.DataFrame, reg: P.FigureRegistry) -> dict:
    d = daily_series(df)
    fig, axes = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True)
    for ax, col, title in [
        (axes[0], "total_sales", "Total daily sales (all stores)"),
        (axes[1], "mean_per_store", "Mean daily sales per reporting store"),
    ]:
        ax.plot(d.index, d[col], color=P.NEUTRAL, lw=0.6, label="daily")
        ax.plot(d.index, d[col].rolling(30, center=True).mean(), color=P.KAGGLE_COLOR,
                lw=2, label="30-day average")
        ax.set_title(title)
        P.euro_formatter(ax)
    gap = (pd.Timestamp("2014-07-01"), pd.Timestamp("2014-12-31"))
    axes[0].axvspan(*gap, color=P.STATUS["WARN"], alpha=0.12, lw=0)
    axes[0].annotate("180 stores missing\n2014-07-01..2014-12-31", (gap[0], axes[0].get_ylim()[1]),
                     xytext=(4, -26), textcoords="offset points", fontsize=8.5, color=P.INK_2)
    axes[0].legend(loc="upper left", ncols=2)
    reg.save(fig, "trend_daily_sales", "Q1",
             "Total sales drop in 2014-H2 only because 180 stores have no records; "
             "per-store sales grow slowly and peak every December.")

    # Year over year on a same-store basis (stores with all dates), Jan-Jul
    full = df.groupby("store")["date"].nunique()
    full_stores = full[full == full.max()].index
    ss = df[df["store"].isin(full_stores)]
    m = (ss.groupby([ss["date"].dt.year.rename("year"), ss["date"].dt.month.rename("month")])
         ["sales"].sum() / len(full_stores)).unstack(0)
    days = (ss.groupby([ss["date"].dt.year.rename("year"), ss["date"].dt.month.rename("month")])
            ["date"].nunique().unstack(0))
    m = m / days  # mean daily sales per store
    yoy = {}
    jan_jul = m.loc[1:7]
    for y in m.columns[1:]:
        yoy[f"{y}_vs_{y-1}_jan_jul"] = float(jan_jul[y].sum() / jan_jul[y - 1].sum() - 1)
    yoy["2014_vs_2013_full_year"] = float(m[2014].sum() / m[2013].sum() - 1)

    fig, ax = plt.subplots(figsize=(10, 4))
    for i, y in enumerate(m.columns):
        ax.plot(m.index, m[y], marker="o", ms=4, color=P.SERIES[i], label=str(y))
        last = m[y].dropna()
        ax.annotate(str(y), (last.index[-1], last.iloc[-1]), xytext=(5, 0),
                    textcoords="offset points", fontsize=9, color=P.INK_2, va="center")
    ax.set_xticks(range(1, 13), MONTH_NAMES)
    ax.set(title="Year over year: mean daily sales per store (same-store basis)",
           ylabel="Sales per store-day")
    P.euro_formatter(ax)
    ax.legend(loc="upper left", ncols=3)
    reg.save(fig, "trend_year_over_year", "Q1",
             "Same-store sales: 2014 vs 2013 = "
             f"{yoy['2014_vs_2013_full_year']:+.1%}; 2015 vs 2014 (Jan-Jul) = "
             f"{yoy.get('2015_vs_2014_jan_jul', np.nan):+.1%}.")
    return {"yoy_growth": yoy, "same_store_count": int(len(full_stores))}


# ---------------------------------------------------------------------------
# 4. Seasonality
# ---------------------------------------------------------------------------
def seasonality(df: pd.DataFrame, reg: P.FigureRegistry) -> dict:
    o = _open(df)
    overall = o["sales"].mean()
    dow = o.groupby(o["date"].dt.day_of_week)["sales"].mean() / overall
    open_share = df.groupby(df["date"].dt.day_of_week)["open"].mean()
    month = o.groupby(o["date"].dt.month)["sales"].mean() / overall
    dom = o.groupby(o["date"].dt.day)["sales"].mean() / overall

    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    ax = axes[0, 0]
    bars = ax.bar(range(7), dow.values, color=P.KAGGLE_COLOR, width=0.6)
    ax.set_xticks(range(7), DOW_NAMES)
    bars[6].set_color(P.NEUTRAL)
    P.bar_labels(ax, bars, "{:.2f}")
    ax.annotate(f"only {open_share[6]:.0%}\nof stores", (6, dow[6] / 2), ha="center",
                fontsize=8, color=P.INK)
    ax.axhline(1, color=P.INK_2, lw=0.8, ls="--")
    ax.set(title="Day of week (index, open days)", ylabel="Sales index (1 = average)")
    ax2 = axes[0, 1]
    bars = ax2.bar(range(7), open_share.values, color=P.NEUTRAL, width=0.6)
    ax2.set_xticks(range(7), DOW_NAMES)
    P.bar_labels(ax2, bars, "{:.0%}")
    ax2.set(title="Share of stores open", ylim=(0, 1.12))
    P.pct_formatter(ax2)
    ax3 = axes[1, 0]
    bars = ax3.bar(range(12), month.values, color=P.KAGGLE_COLOR, width=0.6)
    ax3.set_xticks(range(12), MONTH_NAMES)
    bars[-1].set_color(P.SERIES[1])
    ax3.axhline(1, color=P.INK_2, lw=0.8, ls="--")
    ax3.set(title="Month (index, open days)", ylabel="Sales index", ylim=(0.8, 1.3))
    ax3.annotate(f"Dec {month[12]:.2f}", (11, month[12]), xytext=(-40, 4),
                 textcoords="offset points", fontsize=9)
    ax4 = axes[1, 1]
    ax4.plot(dom.index, dom.values, marker="o", ms=3, color=P.KAGGLE_COLOR)
    ax4.axhline(1, color=P.INK_2, lw=0.8, ls="--")
    ax4.set(title="Day of month (index, open days)", xlabel="Day of month", ylabel="Sales index")
    reg.save(fig, "seasonality_dow_month_dom", "Q1",
             f"Monday is the strongest open day ({dow[0]:.2f}), Saturday the weakest "
             f"({dow[5]:.2f}); only {open_share[6]:.1%} of stores open on Sunday. "
             f"December index {month[12]:.2f}.")

    # December peak: daily index Nov 15 - Dec 31, each year
    fig, ax = plt.subplots(figsize=(11, 4))
    by_day = o.groupby("date")["sales"].mean() / overall
    for i, y in enumerate(sorted(o["date"].dt.year.unique())):
        s = by_day[(by_day.index >= f"{y}-11-15") & (by_day.index <= f"{y}-12-31")]
        if s.empty:
            continue
        x = (s.index - pd.Timestamp(f"{y}-12-25")).days
        ax.plot(x, s.values, marker="o", ms=3, lw=1.2, color=P.SERIES[i], label=str(y))
    ax.axvline(0, color=P.INK_2, lw=0.8, ls="--")
    ax.annotate("Christmas", (0, ax.get_ylim()[1]), xytext=(4, -12), textcoords="offset points",
                fontsize=9, color=P.INK_2)
    ax.set(title="December peak: daily sales index around Christmas (open stores)",
           xlabel="Days relative to 25 December", ylabel="Sales index (1 = average)")
    ax.legend(loc="upper left")
    dec = o[o["date"].dt.month == 12]
    pre_xmas = dec[(dec["date"].dt.day >= 18) & (dec["date"].dt.day <= 23)]["sales"].mean() / overall
    reg.save(fig, "december_peak", "Q2",
             f"Sales climb through December; 18-23 Dec runs at {pre_xmas:.2f}x the average day.")

    weekday = o[o["date"].dt.day_of_week < 5]["sales"].mean()
    return {
        "dow_index": {int(k): round(float(v), 4) for k, v in dow.items()},
        "open_share_by_dow": {int(k): round(float(v), 4) for k, v in open_share.items()},
        "month_index": {int(k): round(float(v), 4) for k, v in month.items()},
        "december_index": float(month[12]),
        "pre_christmas_index_18_23": float(pre_xmas),
        "saturday_weekday_ratio": float(o[o["date"].dt.day_of_week == 5]["sales"].mean() / weekday),
        "day_of_month_first_half_vs_second": float(dom.loc[1:15].mean() / dom.loc[16:].mean()),
        "day_of_month_max": {"day": int(dom.idxmax()), "index": float(dom.max())},
        "day_of_month_min": {"day": int(dom.idxmin()), "index": float(dom.min())},
    }


# ---------------------------------------------------------------------------
# 5. Autocorrelation
# ---------------------------------------------------------------------------
def autocorrelation(df: pd.DataFrame, reg: P.FigureRegistry) -> dict:
    d = daily_series(df)["mean_per_store"].interpolate()
    o = daily_series(df)["mean_per_open_store"].dropna()
    fig, axes = plt.subplots(3, 1, figsize=(12, 9))
    plot_acf(d, lags=400, ax=axes[0], marker=None, color=P.KAGGLE_COLOR,
             vlines_kwargs={"colors": P.KAGGLE_COLOR, "linewidth": 0.8}, alpha=0.05)
    axes[0].set_title("ACF of mean daily sales per store, lags 0-400 (look at 7, 14, 364)")
    for lag in (7, 14, 364):
        axes[0].axvline(lag, color=P.SERIES[1], lw=0.8, ls=":")
    plot_acf(d, lags=60, ax=axes[1], color=P.KAGGLE_COLOR,
             vlines_kwargs={"colors": P.KAGGLE_COLOR}, alpha=0.05)
    axes[1].set_title("ACF, lags 0-60 (weekly cycle)")
    plot_pacf(d, lags=60, ax=axes[2], method="ywm", color=P.KAGGLE_COLOR,
              vlines_kwargs={"colors": P.KAGGLE_COLOR}, alpha=0.05)
    axes[2].set_title("PACF, lags 0-60")
    for ax in axes:
        ax.set_xlabel("Lag (days)")
    a_all = acf(d, nlags=400)
    a_open = acf(o.asfreq("D").values, nlags=28, missing="conservative")
    reg.save(fig, "acf_pacf_total_sales", "Q1",
             f"Strong weekly memory: ACF lag 7 = {a_all[7]:.2f}, lag 14 = {a_all[14]:.2f}; "
             f"yearly memory sits at lag 364 = {a_all[364]:.2f} (same weekday last year), "
             f"not lag 365 = {a_all[365]:.2f}.")
    return {
        "acf_all_days": {lag: round(float(a_all[lag]), 4) for lag in (1, 7, 14, 28, 364, 365)},
        "acf_open_daily_mean": {lag: round(float(a_open[lag]), 4) for lag in (1, 7, 14, 28)},
    }


# ---------------------------------------------------------------------------
# 6. Decomposition
# ---------------------------------------------------------------------------
def _strength(res) -> tuple[float, float]:
    """Hyndman's strength of trend and seasonality (0 = none, 1 = strong)."""
    r = pd.Series(res.resid).dropna()
    t = pd.Series(res.trend).loc[r.index]
    s = pd.Series(res.seasonal).loc[r.index]
    ft = max(0.0, 1 - r.var() / (t + r).var())
    fs = max(0.0, 1 - r.var() / (s + r).var())
    return round(float(ft), 3), round(float(fs), 3)


def _plot_decomp(axes, series, res, color, label):
    parts = [("observed", series), ("trend", res.trend), ("seasonal", res.seasonal),
             ("residual", res.resid)]
    for ax, (name, val) in zip(axes, parts):
        if name == "residual":
            ax.scatter(val.index, val.values, s=2, color=color)
            ax.axhline(0, color=P.INK_2, lw=0.6)
        else:
            ax.plot(val.index, val.values, color=color, lw=0.9 if name != "trend" else 2)
        ax.set_ylabel(name)
    axes[0].set_title(label)


def decomposition(df: pd.DataFrame, reg: P.FigureRegistry, n_stores: int = 3) -> dict:
    out = {}
    d = daily_series(df)["mean_per_store"].interpolate()
    stl = STL(d, period=7, robust=True).fit()
    out["total_weekly_stl"] = dict(zip(("trend_strength", "seasonal_strength"), _strength(stl)))
    fig, axes = plt.subplots(4, 1, figsize=(12, 8), sharex=True)
    _plot_decomp(axes, d, stl, P.KAGGLE_COLOR,
                 "STL decomposition, mean daily sales per store (period = 7 days)")
    reg.save(fig, "decomposition_total_weekly", "Q1",
             f"Weekly seasonal strength {out['total_weekly_stl']['seasonal_strength']:.2f}; "
             "residual spikes line up with holidays and Christmas.")

    w = d.resample("W-SUN").mean()
    w = w.iloc[1:-1]  # drop partial first/last week
    if len(w) >= 2 * 52:
        sd = seasonal_decompose(w, period=52, model="additive")
        out["total_yearly_weekly_data"] = dict(zip(("trend_strength", "seasonal_strength"),
                                                   _strength(sd)))
        fig, axes = plt.subplots(4, 1, figsize=(12, 8), sharex=True)
        _plot_decomp(axes, w, sd, P.KAGGLE_COLOR,
                     "Classical decomposition of weekly mean sales (period = 52 weeks)")
        reg.save(fig, "decomposition_total_yearly", "Q1",
                 "Yearly seasonal component: December peak and a summer dip; trend is flat.")

    # Example stores: the median store of each store type, with complete dates
    full = df.groupby("store")["date"].nunique()
    full_stores = set(full[full == full.max()].index)
    means = _open(df).groupby(["store_type", "store"])["sales"].mean().reset_index()
    means = means[means["store"].isin(full_stores)]
    picks = []
    for t, g in means.groupby("store_type"):
        g = g.sort_values("sales")
        picks.append((t, int(g.iloc[len(g) // 2]["store"])))
    picks = picks[:n_stores]
    fig, axes = plt.subplots(4, len(picks), figsize=(4.6 * len(picks), 8), sharex=True,
                             squeeze=False)
    out["example_stores"] = {}
    for j, (t, store) in enumerate(picks):
        s = df[df["store"] == store].set_index("date")["sales"].asfreq("D").fillna(0)
        res = STL(s, period=7, robust=True).fit()
        _plot_decomp(axes[:, j], s, res, P.SERIES[j], f"Store {store} (type {t})")
        out["example_stores"][store] = dict(zip(("trend_strength", "seasonal_strength"),
                                                _strength(res)))
        if j:
            for ax in axes[:, j]:
                ax.set_ylabel("")
    for ax in axes[-1]:
        ax.tick_params(axis="x", rotation=45)
    reg.save(fig, "decomposition_example_stores", "Q3",
             "Each store keeps the weekly cycle, but levels and Sunday behaviour differ by type.")
    return out


# ---------------------------------------------------------------------------
# 7. Spikes: promo, holidays, Christmas, reopening
# ---------------------------------------------------------------------------
def spikes(df: pd.DataFrame, reg: P.FigureRegistry) -> dict:
    o = _open(df).copy()
    base = o.loc[o["promo"] == 0, "sales"].mean()
    uplift = o.loc[o["promo"] == 1, "sales"].mean() / base - 1
    sp = o.groupby(["store", "promo"])["sales"].mean().unstack()
    store_uplift = (sp[1] / sp[0] - 1).dropna()
    by_dow = o.groupby([o["date"].dt.day_of_week, "promo"])["sales"].mean().unstack()

    o["holiday"] = o["state_holiday"].astype("string").map(
        {"0": "none", "a": "public", "b": "Easter", "c": "Christmas"}).fillna("none")
    hol = o.groupby("holiday")["sales"].agg(["mean", "size"])
    hol["index"] = hol["mean"] / o.loc[o["holiday"] == "none", "sales"].mean()
    school = o.groupby("school_holiday")["sales"].mean()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    x = np.arange(len(by_dow))
    wdt = 0.38
    b0 = axes[0].bar(x - wdt / 2, by_dow[0].values, wdt, color=P.NEUTRAL, label="no promo")
    b1 = axes[0].bar(x + wdt / 2, by_dow.get(1, pd.Series(np.nan, by_dow.index)).values, wdt,
                     color=P.KAGGLE_COLOR, label="promo")
    axes[0].set_xticks(x, [DOW_NAMES[i] for i in by_dow.index])
    axes[0].set(title=f"Promo uplift by weekday (overall {uplift:+.0%})",
                ylabel="Mean sales per open store")
    P.euro_formatter(axes[0])
    axes[0].legend(loc="upper right")
    order = [h for h in ["none", "public", "Easter", "Christmas"] if h in hol.index]
    bars = axes[1].bar(order, hol.loc[order, "index"], color=P.KAGGLE_COLOR, width=0.55)
    P.bar_labels(axes[1], bars, "{:.2f}")
    axes[1].axhline(1, color=P.INK_2, lw=0.8, ls="--")
    axes[1].set(title="Open stores on state holidays (index vs normal day)",
                ylabel="Sales index")
    reg.save(fig, "promo_and_holiday_effects", "Q2",
             f"Promo days sell {uplift:+.0%} more (median store {store_uplift.median():+.0%}). "
             "The few stores open on holidays sell more than usual.")

    # Days around public holidays and reopening after a closure
    d = df.sort_values(["store", "date"]).reset_index(drop=True)
    closed = (d["open"] == 0).astype(int)
    new_block = (closed != closed.groupby(d["store"]).shift()).astype(int)
    block = new_block.groupby(d["store"]).cumsum()
    run_len = closed.groupby([d["store"], block]).transform("sum")
    # a closure = >= 3 consecutive closed days (excludes normal Sundays)
    long_closed = (closed == 1) & (run_len >= 3)
    reopen_start = (d["open"] == 1) & long_closed.groupby(d["store"]).shift(1, fill_value=False)
    reopen_block = reopen_start.groupby(d["store"]).cumsum()
    days_since = d.groupby([d["store"], reopen_block]).cumcount() + 1
    d["days_after_reopen"] = np.where(reopen_block > 0, days_since, np.nan)
    store_mean = _open(d).groupby("store")["sales"].mean()
    d["idx"] = d["sales"] / d["store"].map(store_mean)
    ro = d[(d["open"] == 1) & (d["days_after_reopen"] <= 7)]
    reopen_idx = ro.groupby("days_after_reopen")["idx"].mean()

    hdays = d.loc[d["state_holiday"].astype("string") == "a", ["store", "date"]]
    win = []
    for k in range(-3, 4):
        t = hdays.assign(date=hdays["date"] + pd.Timedelta(days=k))
        m = t.merge(d[["store", "date", "open", "idx"]], on=["store", "date"])
        win.append({"offset": k, "index": m.loc[m["open"] == 1, "idx"].mean()})
    win = pd.DataFrame(win)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(win["offset"], win["index"], marker="o", color=P.KAGGLE_COLOR)
    axes[0].axvline(0, color=P.INK_2, lw=0.8, ls="--")
    axes[0].axhline(1, color=P.MUTED, lw=0.8)
    axes[0].set(title="Sales around a public holiday (open stores)",
                xlabel="Days relative to holiday", ylabel="Index vs store mean")
    if len(reopen_idx):
        bars = axes[1].bar(reopen_idx.index.astype(int), reopen_idx.values,
                           color=P.KAGGLE_COLOR, width=0.6)
        P.bar_labels(axes[1], bars, "{:.2f}")
    axes[1].axhline(1, color=P.MUTED, lw=0.8)
    axes[1].set(title="Reopening after a closure of 3+ days",
                xlabel="Day after reopening", ylabel="Index vs store mean")
    reg.save(fig, "holiday_window_and_reopening", "Q2",
             "Sales jump the day before a holiday and on the first days after a long "
             "closure (catch-up demand).")

    # Robust outliers: store-day vs the store's weekday median
    o = _open(d)
    med = o.groupby(["store", o["date"].dt.day_of_week])["sales"].transform("median")
    mad = o.groupby(["store", o["date"].dt.day_of_week])["sales"].transform(
        lambda s: (s - s.median()).abs().median())
    rz = (o["sales"] - med) / (1.4826 * mad.replace(0, np.nan))
    spikes_ = o[rz > 5]
    explained = ((spikes_["promo"] == 1) | (spikes_["date"].dt.month == 12) |
                 (spikes_["days_after_reopen"] <= 7)).mean() if len(spikes_) else np.nan
    return {
        "promo_uplift": float(uplift),
        "promo_uplift_store_median": float(store_uplift.median()),
        "promo_uplift_by_dow": {int(k): round(float(v), 4) for k, v in
                                (by_dow[1] / by_dow[0] - 1).dropna().items()} if 1 in by_dow else {},
        "holiday_index": {k: round(float(v), 3) for k, v in hol["index"].items()},
        "holiday_open_rows": {k: int(v) for k, v in hol["size"].items()},
        "school_holiday_uplift": float(school.get(1, np.nan) / school.get(0, np.nan) - 1),
        "pre_holiday_index": float(win.loc[win["offset"] == -1, "index"].iloc[0]),
        "post_holiday_index": float(win.loc[win["offset"] == 1, "index"].iloc[0]),
        "reopen_day1_index": float(reopen_idx.get(1.0, np.nan)),
        "reopen_events": int(reopen_start.sum()),
        "spike_days_robust_z_gt5": int(len(spikes_)),
        "spike_share_explained_by_promo_dec_reopen": float(explained),
    }


# ---------------------------------------------------------------------------
# 8. Comparisons between stores
# ---------------------------------------------------------------------------
def comparisons(df: pd.DataFrame, reg: P.FigureRegistry) -> dict:
    o = _open(df)
    st = o.groupby("store").agg(
        mean_sales=("sales", "mean"), cv=("sales", lambda s: s.std() / s.mean()),
        customers=("customers", "mean"), store_type=("store_type", "first"),
        assortment=("assortment", "first"), promo2=("promo2", "first"),
        state=("state", "first"), competition_distance=("competition_distance", "first"))
    st["sales_per_customer"] = st["mean_sales"] / st["customers"]
    st["competition_bin"] = pd.cut(st["competition_distance"],
                                   [0, 500, 2000, 5000, 20000, np.inf],
                                   labels=["<0.5 km", "0.5-2 km", "2-5 km", "5-20 km", ">20 km"])
    sunday_open = o[o["date"].dt.day_of_week == 6].groupby("store").size()
    st["opens_sunday"] = st.index.isin(sunday_open[sunday_open > 10].index)

    def _box(ax, col, title, order=None):
        groups = order or sorted(st[col].dropna().unique().tolist())
        data = [st.loc[st[col] == g, "mean_sales"].values for g in groups]
        bp = ax.boxplot(data, tick_labels=[str(g) for g in groups], widths=0.5,
                        patch_artist=True, showfliers=False,
                        medianprops={"color": P.INK, "lw": 1.5})
        for patch in bp["boxes"]:
            patch.set(facecolor=P.SERIES[0], alpha=0.35, edgecolor=P.SERIES[0])
        for i, g in enumerate(groups):
            ax.annotate(f"n={len(data[i])}", (i + 1, ax.get_ylim()[0]), ha="center",
                        va="bottom", fontsize=8, color=P.MUTED)
        ax.set(title=title, ylabel="Mean sales per open day")
        P.euro_formatter(ax)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    _box(axes[0, 0], "store_type", "Store type")
    _box(axes[0, 1], "assortment", "Assortment (a basic, b extra, c extended)")
    _box(axes[1, 0], "promo2", "Promo2 (0 = no, 1 = yes)")
    _box(axes[1, 1], "competition_bin", "Distance to nearest competitor",
         order=["<0.5 km", "0.5-2 km", "2-5 km", "5-20 km", ">20 km"])
    tm = st.groupby("store_type")["mean_sales"].mean()
    p2 = st.groupby("promo2")["mean_sales"].mean()
    reg.save(fig, "store_comparisons", "Q3",
             f"Type {tm.idxmax()} sells most (€{tm.max():,.0f}/day vs €{tm.min():,.0f}); "
             f"Promo2 stores sell {p2.get(1, np.nan) / p2.get(0, np.nan) - 1:+.0%} vs non-Promo2.")

    by_state = st.groupby("state").agg(stores=("mean_sales", "size"),
                                       mean_sales=("mean_sales", "mean"),
                                       cv=("cv", "median")).sort_values("mean_sales")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    bars = ax.barh(by_state.index, by_state["mean_sales"], color=P.KAGGLE_COLOR, height=0.6)
    for b, n in zip(bars, by_state["stores"]):
        ax.annotate(f"€{b.get_width():,.0f}  ({n} stores)", (b.get_width(), b.get_y() + b.get_height() / 2),
                    xytext=(4, 0), textcoords="offset points", va="center", fontsize=8,
                    color=P.INK_2)
    ax.set(title="Mean daily sales per store by German state", xlabel="Mean sales per open day")
    P.euro_formatter(ax, "x")
    ax.set_xlim(0, by_state["mean_sales"].max() * 1.3)
    reg.save(fig, "state_comparison", "Q3",
             f"{by_state.index[-1]} stores sell most (€{by_state['mean_sales'].iloc[-1]:,.0f}/day), "
             f"{by_state.index[0]} least (€{by_state['mean_sales'].iloc[0]:,.0f}): a "
             f"{by_state['mean_sales'].iloc[-1] / by_state['mean_sales'].iloc[0] - 1:.0%} gap.")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    types = sorted(st["store_type"].unique())
    bp = axes[0].boxplot([st.loc[st["store_type"] == t, "cv"] for t in types],
                         tick_labels=types, widths=0.5, patch_artist=True, showfliers=False,
                         medianprops={"color": P.INK, "lw": 1.5})
    for patch in bp["boxes"]:
        patch.set(facecolor=P.SERIES[0], alpha=0.35, edgecolor=P.SERIES[0])
    axes[0].set(title="Day-to-day variability by store type", ylabel="CV of daily sales",
                xlabel="Store type")
    axes[1].scatter(st["mean_sales"], st["sales_per_customer"], s=10, alpha=0.6,
                    c=[P.SERIES[types.index(t)] for t in st["store_type"]])
    for i, t in enumerate(types):
        axes[1].scatter([], [], s=20, color=P.SERIES[i], label=f"type {t}")
    axes[1].legend(loc="upper right")
    axes[1].set(title="Store size vs basket value", xlabel="Mean sales per open day",
                ylabel="Sales per customer (€)")
    P.euro_formatter(axes[1], "x")
    spc = st.groupby("store_type")["sales_per_customer"].median()
    cvt = st.groupby("store_type")["cv"].median()
    reg.save(fig, "store_variance_and_basket", "Q3",
             f"Basket value: type {spc.idxmin()} lowest (€{spc.min():.1f}/customer), type "
             f"{spc.idxmax()} highest (€{spc.max():.1f}). Median CV ranges "
             f"{cvt.min():.2f}-{cvt.max():.2f} by type.")

    def _tbl(col):
        g = st.groupby(col, observed=True)
        return {str(k): {"stores": int(v["mean_sales"].size),
                         "mean_sales": round(float(v["mean_sales"].mean()), 1),
                         "median_cv": round(float(v["cv"].median()), 3)}
                for k, v in g}

    corr = st[["competition_distance", "mean_sales"]].corr(method="spearman").iloc[0, 1]
    return {"sales_per_customer_by_type": spc.round(2).to_dict(),
            "by_store_type": _tbl("store_type"), "by_assortment": _tbl("assortment"),
            "by_promo2": _tbl("promo2"), "by_state": _tbl("state"),
            "by_competition_bin": _tbl("competition_bin"),
            "competition_distance_spearman": float(corr),
            "stores_open_on_sunday": int(st["opens_sunday"].sum())}


def run_all(df: pd.DataFrame, reg: P.FigureRegistry) -> dict:
    results = {"questions": QUESTIONS, "overview": overview(df)}
    steps = [("distribution", distribution), ("trend", trend), ("seasonality", seasonality),
             ("autocorrelation", autocorrelation), ("decomposition", decomposition),
             ("spikes", spikes), ("comparisons", comparisons)]
    for name, fn in steps:
        log.info("Kaggle EDA: %s", name)
        results[name] = fn(df, reg)
    return results
