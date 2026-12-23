"""Author: Le Minh Duc"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from retail_demand.config import CATEGORIES
from retail_demand.eda.realism_checks import CATEGORY_INFO, LAGS, LIMITS, SHORT
from retail_demand.eda.stores import DOW_NAMES, open_days
from retail_demand.plots import CATEGORY_COLORS, STATUS, save


def colors(cats):
    return [CATEGORY_COLORS[category] for category in cats]


def make_figures(df, ref, data, checks):
    cats = CATEGORIES
    positions = np.arange(len(cats))
    labels = [SHORT[category] for category in cats]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    axes[0].plot(range(7), data["k_dow"].values, color="black", lw=3, marker="s", label="Kaggle")
    for category in cats:
        axes[0].plot(range(7), data["cat_dow"].loc[category].reindex(range(7)).values, lw=1.2, marker="o",
                     ms=3, color=CATEGORY_COLORS[category], label=SHORT[category])
    axes[0].set_xticks(range(7), DOW_NAMES)
    axes[0].set(title="Weekly shape: categories vs Kaggle", ylabel="Index (1 = average)")
    axes[0].legend(ncols=2)
    axes[1].bar(positions, data["cat_up"][cats].values, 0.6, color=colors(cats))
    axes[1].axhline(ref["promo_uplift"], color="black", ls="--", lw=1,
                    label=f"Kaggle {ref['promo_uplift']:+.0%}")
    axes[1].set_xticks(positions, labels)
    axes[1].set(title="Promo uplift by category (units)", ylabel="Uplift")
    axes[1].legend()
    save(fig, "eda_15_realism_weekly_shape_and_promo")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    months = np.arange(1, 13)
    axes[0].plot(months, ref["month_index"].reindex(months).values, color="black", lw=3,
                 marker="s", label="Kaggle")
    for category in cats:
        axes[0].plot(months, data["cat_month"].loc[category].reindex(months).values, lw=1.2, marker="o",
                     ms=3, color=CATEGORY_COLORS[category], label=SHORT[category])
    axes[0].set_xticks(months, list("JFMAMJJASOND"))
    axes[0].set(title="Monthly index and December peak", ylabel="Index (1 = average)")
    axes[0].legend(ncols=2)
    axes[1].plot(LAGS, [ref["acf"][lag] for lag in LAGS], color="black", lw=2.5, marker="s",
                 label="Kaggle")
    for category in cats:
        axes[1].plot(LAGS, [data["acfs"][category][lag] for lag in LAGS], lw=1.2, marker="o",
                     color=CATEGORY_COLORS[category], label=SHORT[category])
    axes[1].set_xticks(LAGS)
    axes[1].set(title="Autocorrelation at lags 1/7/14/28", xlabel="Lag (days)", ylabel="ACF")
    axes[1].legend(ncols=2)
    save(fig, "eda_16_realism_december_peak_and_acf")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    bins = np.linspace(0, 3, 61)
    kaggle = open_days(ref["store_day_sales"])
    axes[0].hist(kaggle["sales"] / kaggle.groupby("store")["sales"].transform("mean"), bins=bins,
                 density=True, color="grey", alpha=0.3, label="Kaggle store sales")
    open_rows = df[df["open"] == 1]
    for category in cats:
        group = open_rows[open_rows["category_id"] == category]
        density, edges = np.histogram(group["units_demand"] / group.groupby("store")["units_demand"].transform("mean"),
                                      bins=bins, density=True)
        axes[0].plot((edges[1:] + edges[:-1]) / 2, density, lw=1.2,
                     color=CATEGORY_COLORS[category], label=SHORT[category])
    axes[0].set(title="Demand relative to its own store mean (open days)",
                xlabel="Demand / store mean", ylabel="Density")
    axes[0].legend()
    axes[1].bar(positions, data["cv_cat"][cats].values, 0.6, color=colors(cats))
    axes[1].axhline(ref["store_cv"], color="black", ls="--", lw=1, label=f"Kaggle {ref['store_cv']:.2f}")
    axes[1].set_xticks(positions, labels)
    axes[1].set(title="Median CV per store x category", ylabel="CV")
    axes[1].legend()
    save(fig, "eda_17_realism_distribution_and_cv")

    fig, ax = plt.subplots(figsize=(12, 4.5))
    monthly = data["monthly_share"]
    for category in cats:
        ax.plot(monthly.index.to_timestamp(), monthly[category].values, color=CATEGORY_COLORS[category], lw=1.8,
                label=SHORT[category])
        ax.axhline(CATEGORY_INFO.loc[category, "sales_share"], color=CATEGORY_COLORS[category], lw=0.8, ls=":")
    ax.set(title="Monthly category share of store sales (dotted = target table)",
           ylabel="Share of store sales")
    ax.legend(ncols=3)
    save(fig, "eda_18_realism_category_shares")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    share_rows = data["weather_shares"]
    for ax, category in zip(axes[:2], ["skin_care_cosmetics", "health_vitamins"]):
        group = share_rows[share_rows["category_id"] == category]
        bins = pd.cut(group["temp_c"], np.arange(-10, 36, 3))
        by_temp = group.groupby(bins, observed=True)["share"].agg(["mean", "size"])
        by_temp = by_temp[by_temp["size"] >= 30]
        ax.plot([interval.mid for interval in by_temp.index], by_temp["mean"], marker="o",
                color=CATEGORY_COLORS[category])
        ax.axhline(CATEGORY_INFO.loc[category, "sales_share"], color="grey", ls=":", lw=1)
        ax.set(title=f"{SHORT[category]} share vs temperature", xlabel="Temperature (C)",
               ylabel="Share of store sales")
    rain = share_rows.groupby(["category_id", "is_rainy"], observed=True)["share"].mean().unstack()
    axes[2].bar(positions, ((rain[1] - rain[0]) * 100)[cats].values, 0.6, color=colors(cats))
    axes[2].axhline(0, color="black", lw=0.8)
    axes[2].set_xticks(positions, labels, rotation=20)
    axes[2].set(title="Rainy minus dry day share", ylabel="Percentage points")
    save(fig, "eda_19_realism_weather_effect")

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.axhspan(*LIMITS["stockout_pass"], color=STATUS["PASS"], alpha=0.1, label="PASS band 2-8%")
    ax.bar(positions, data["stockout_rate"][cats].values, 0.6, color=colors(cats))
    ax.set_xticks(positions, labels)
    ax.set(title="Stockout rate per category (open days with demand)", ylabel="Share of days")
    ax.legend()
    save(fig, "eda_20_realism_stockout_rate")

    fig, ax = plt.subplots(figsize=(10, 4.2))
    promo_days = data["promo_days"]
    for category in cats:
        group = promo_days[promo_days["category_id"] == category]
        by_depth = group.groupby(group["discount_pct"].round(0))["uplift"].mean()
        ax.plot(by_depth.index, by_depth.values, marker="o", ms=3, lw=1.2,
                color=CATEGORY_COLORS[category], label=SHORT[category])
    ax.axhline(0, color="black", lw=0.8)
    ax.set(title="Units uplift vs discount depth (promo days)", xlabel="discount_pct (%)",
           ylabel="Uplift vs same store/weekday base")
    ax.legend(ncols=2)
    save(fig, "eda_21_realism_discount_elasticity")

    fig, ax = plt.subplots(figsize=(12, 0.3 * len(checks) + 1.2))
    ax.set_axis_off()
    for index, row in enumerate(checks.itertuples()):
        height = len(checks) - index
        ax.add_patch(plt.Rectangle((0, height - 0.4), 0.07, 0.8, color=STATUS[row.status]))
        ax.text(0.035, height, row.status, ha="center", va="center", fontsize=7.5, color="white", weight="bold")
        ax.text(0.085, height, f"[{row.group}] {row.check}", va="center", fontsize=8.5)
        ax.text(1.0, height, f"{row.value:.3f}", va="center", ha="right", fontsize=8.5)
    ax.set(xlim=(0, 1), ylim=(0.3, len(checks) + 0.7))
    counts = checks["status"].value_counts()
    ax.set_title("Realism scorecard: " + ", ".join(f"{counts.get(status, 0)} {status}" for status in STATUS))
    save(fig, "eda_22_realism_scorecard")
