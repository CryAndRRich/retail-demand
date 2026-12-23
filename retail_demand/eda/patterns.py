"""Author: Le Minh Duc"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import STL, seasonal_decompose
from statsmodels.tsa.stattools import acf

from retail_demand.config import TABLES
from retail_demand.eda.quality import load_kaggle, overview
from retail_demand.eda.stores import DOW_NAMES, bar_labels, comparisons, full_stores, open_days, spikes
from retail_demand.plots import ACCENT, GOOD, GREY, MAIN, save

YEAR_COLORS = [MAIN, ACCENT, GOOD]
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
QUESTIONS = {
    "Q1": "Which weekly and yearly patterns must a 14-day store forecast capture?",
    "Q2": "How large are promotion, holiday and Christmas effects, and what causes spikes?",
    "Q3": "How different are stores (type, assortment, Promo2, state, competition)?",
    "Q4": "Which data problems would break a forecast or the reorder rule?",
    "Q5": "Does the synthetic category data behave like real retail data? (realism.py)",
}


def daily_series(df):
    by_date = df.groupby("date")
    out = pd.DataFrame({"total_sales": by_date["sales"].sum(), "stores": by_date["store"].nunique()})
    out["mean_per_store"] = out["total_sales"] / out["stores"]
    out["mean_per_open_store"] = open_days(df).groupby("date")["sales"].mean()
    return out.asfreq("D")


def euro(ax, axis="y"):
    formatter = FuncFormatter(lambda value, _: f"{value / 1e6:.1f}M" if abs(value) >= 1e6 else f"{value / 1e3:.0f}k")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(formatter)


def distribution(df):
    sales = open_days(df)["sales"]
    cv = open_days(df).groupby("store")["sales"].agg(lambda values: values.std() / values.mean())
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].hist(sales, bins=120, color=MAIN)
    axes[0].axvline(sales.median(), color="black", lw=1, ls="--", label=f"median {sales.median():,.0f}")
    axes[0].set(title="Daily sales per open store", xlabel="Sales (EUR)", ylabel="Store-days")
    axes[0].legend()
    euro(axes[0], "x")
    axes[1].hist(cv, bins=50, color=MAIN)
    axes[1].set(title="Coefficient of variation per store", xlabel="CV (std / mean)",
                ylabel="Stores")
    save(fig, "eda_01_sales_distribution")
    return {"skewness": round(float(sales.skew()), 3), "kurtosis": round(float(sales.kurt()), 3),
            "p99_p50": round(float(sales.quantile(0.99) / sales.median()), 3),
            "store_cv_median": round(float(cv.median()), 3)}


def trend(df):
    daily = daily_series(df)
    fig, axes = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True)
    for ax, col, title in [(axes[0], "total_sales", "Total daily sales (all stores)"),
                           (axes[1], "mean_per_store", "Mean daily sales per reporting store")]:
        ax.plot(daily.index, daily[col], color=GREY, lw=0.6, label="daily")
        ax.plot(daily.index, daily[col].rolling(30, center=True).mean(), color=MAIN, lw=2,
                label="30-day average")
        ax.set_title(title)
        euro(ax)
    axes[0].axvspan(pd.Timestamp("2014-07-01"), pd.Timestamp("2014-12-31"), color=ACCENT,
                    alpha=0.1, label="180 stores missing")
    axes[0].legend(loc="upper left", ncols=3)
    save(fig, "eda_02_trend_daily_sales")

    stores = full_stores(df)
    same_stores = df[df["store"].isin(stores)]
    key = [same_stores["date"].dt.year.rename("year"), same_stores["date"].dt.month.rename("month")]
    by_month = same_stores.groupby(key)
    monthly = (by_month["sales"].sum() / len(stores) / by_month["date"].nunique()).unstack(0)
    totals = monthly.loc[1:7].sum()
    yoy = {f"{year}_vs_{year - 1}_jan_jul": round(float(totals[year] / totals[year - 1] - 1), 4)
           for year in monthly.columns[1:]}
    yoy["2014_vs_2013_full_year"] = round(float(monthly[2014].sum() / monthly[2013].sum() - 1), 4)

    fig, ax = plt.subplots(figsize=(10, 4))
    for index, year in enumerate(monthly.columns):
        ax.plot(monthly.index, monthly[year], marker="o", ms=4, color=YEAR_COLORS[index], label=str(year))
    ax.set_xticks(range(1, 13), MONTH_NAMES)
    ax.set(title="Year over year: mean daily sales per store (same-store basis)",
           ylabel="Sales per store-day")
    ax.legend()
    save(fig, "eda_03_trend_year_over_year")
    return {"same_store_count": len(stores), "yoy_growth": yoy}


def seasonality(df):
    open_rows = open_days(df)
    mean = open_rows["sales"].mean()
    dow = open_rows.groupby(open_rows["date"].dt.day_of_week)["sales"].mean() / mean
    open_share = df.groupby(df["date"].dt.day_of_week)["open"].mean()
    month = open_rows.groupby(open_rows["date"].dt.month)["sales"].mean() / mean
    dom = open_rows.groupby(open_rows["date"].dt.day)["sales"].mean() / mean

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

    by_day = open_rows.groupby("date")["sales"].mean() / mean
    fig, ax = plt.subplots(figsize=(11, 4))
    for index, year in enumerate(sorted(open_rows["date"].dt.year.unique())):
        window = by_day[f"{year}-11-15":f"{year}-12-31"]
        if len(window):
            ax.plot((window.index - pd.Timestamp(f"{year}-12-25")).days, window.values, marker="o", ms=3,
                    lw=1.2, color=YEAR_COLORS[index], label=str(year))
    ax.axvline(0, color="black", lw=0.8, ls="--")
    ax.set(title="December peak: daily sales index around Christmas (open stores)",
           xlabel="Days relative to 25 December", ylabel="Sales index (1 = average)")
    ax.legend()
    save(fig, "eda_05_december_peak")

    pre_xmas = open_rows[(open_rows["date"].dt.month == 12) & open_rows["date"].dt.day.between(18, 23)]["sales"].mean()
    weekday = open_rows[open_rows["date"].dt.day_of_week < 5]["sales"].mean()
    saturday = open_rows[open_rows["date"].dt.day_of_week == 5]["sales"].mean()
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
    daily = daily_series(df)
    series = daily["mean_per_store"].interpolate()
    fig, axes = plt.subplots(3, 1, figsize=(12, 9))
    plot_acf(series, lags=400, ax=axes[0], marker=None, color=MAIN)
    for lag in (7, 14, 364):
        axes[0].axvline(lag, color=ACCENT, lw=0.8, ls=":")
    axes[0].set_title("ACF of mean daily sales per store, lags 0-400 (dotted: 7, 14, 364)")
    plot_acf(series, lags=60, ax=axes[1], color=MAIN)
    axes[1].set_title("ACF, lags 0-60 (weekly cycle)")
    plot_pacf(series, lags=60, ax=axes[2], method="ywm", color=MAIN)
    axes[2].set_title("PACF, lags 0-60")
    for ax in axes:
        ax.set_xlabel("Lag (days)")
    save(fig, "eda_06_acf_pacf_total_sales")
    a_all = acf(series, nlags=400)
    a_open = acf(daily["mean_per_open_store"].values, nlags=28, missing="conservative")
    return {"acf_all_days": {lag: round(float(a_all[lag]), 4) for lag in (1, 7, 14, 28, 364, 365)},
            "acf_open_days": {lag: round(float(a_open[lag]), 4) for lag in (1, 7, 14, 28)}}


def strength(result):
    residual = pd.Series(result.resid).dropna()
    trend_part, seasonal_part = pd.Series(result.trend)[residual.index], pd.Series(result.seasonal)[residual.index]
    return {"trend_strength": round(max(0.0, 1 - residual.var() / (trend_part + residual).var()), 3),
            "seasonal_strength": round(max(0.0, 1 - residual.var() / (seasonal_part + residual).var()), 3)}


def plot_decomposition(axes, observed, result, color, title):
    for ax, name, values in zip(axes, ["observed", "trend", "seasonal", "residual"],
                                [observed, result.trend, result.seasonal, result.resid]):
        if name == "residual":
            ax.scatter(values.index, values.values, s=2, color=color)
        else:
            ax.plot(values.index, values.values, color=color, lw=2 if name == "trend" else 0.9)
        ax.set_ylabel(name)
    axes[0].set_title(title)


def decomposition(df):
    series = daily_series(df)["mean_per_store"].interpolate()
    stl = STL(series, period=7, robust=True).fit()
    fig, axes = plt.subplots(4, 1, figsize=(12, 8), sharex=True)
    plot_decomposition(axes, series, stl, MAIN, "STL decomposition, mean daily sales per store (period 7)")
    save(fig, "eda_07_decomposition_total_weekly")

    weekly = series.resample("W-SUN").mean().iloc[1:-1]
    classical = seasonal_decompose(weekly, period=52, model="additive")
    fig, axes = plt.subplots(4, 1, figsize=(12, 8), sharex=True)
    plot_decomposition(axes, weekly, classical, MAIN,
                       "Classical decomposition of weekly mean sales (period 52 weeks)")
    save(fig, "eda_08_decomposition_total_yearly")

    means = open_days(df).groupby(["store_type", "store"])["sales"].mean().reset_index()
    means = means[means["store"].isin(full_stores(df))]
    picks = [(store_type, int(group.sort_values("sales").iloc[len(group) // 2]["store"]))
             for store_type, group in means.groupby("store_type")][:3]
    fig, axes = plt.subplots(4, 3, figsize=(14, 8), sharex=True)
    stores = {}
    for column, (store_type, store) in enumerate(picks):
        daily = df[df["store"] == store].set_index("date")["sales"].asfreq("D").fillna(0)
        result = STL(daily, period=7, robust=True).fit()
        plot_decomposition(axes[:, column], daily, result, YEAR_COLORS[column], f"Store {store} (type {store_type})")
        stores[store] = {"store_type": store_type, **strength(result)}
    for ax in axes[-1]:
        ax.tick_params(axis="x", rotation=45)
    save(fig, "eda_09_decomposition_example_stores")
    return {"total_weekly_stl": strength(stl), "total_yearly_classical": strength(classical),
            "example_stores": stores}


STEPS = [distribution, trend, seasonality, autocorrelation, decomposition, spikes, comparisons]


def jsonable(value):
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return None if np.isnan(value) else round(float(value), 4)
    return value


def run_all(df):
    results = {"questions": QUESTIONS, "overview": overview(df)}
    for step in STEPS:
        print("EDA step:", step.__name__)
        results[step.__name__] = step(df)
    return results


def main():
    df, *_ = load_kaggle()
    TABLES.mkdir(parents=True, exist_ok=True)
    results = run_all(df)
    with open(TABLES / "kaggle_eda.json", "w") as file:
        json.dump(jsonable(results), file, indent=1)
    print("Wrote", TABLES / "kaggle_eda.json")


if __name__ == "__main__":
    main()
