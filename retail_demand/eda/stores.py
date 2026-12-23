"""Author: Le Minh Duc"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from retail_demand.plots import ACCENT, GOOD, GREY, MAIN, save

DOW_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def open_days(df):
    return df[(df["open"] == 1) & (df["sales"] > 0)]


def full_stores(df):
    days = df.groupby("store")["date"].nunique()
    return days[days == days.max()].index


def promo_uplift(df, column):
    means = df.groupby("promo")[column].mean()
    return means[1] / means[0] - 1


def bar_labels(ax, bars, template="{:.2f}"):
    for bar in bars:
        ax.annotate(template.format(bar.get_height()), (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    ha="center", va="bottom", fontsize=8)


def days_after_reopen(df):
    rows = df.sort_values(["store", "date"]).reset_index(drop=True)
    closed = (rows["open"] == 0).astype(int)
    block = (closed != closed.groupby(rows["store"]).shift()).groupby(rows["store"]).cumsum()
    run_length = closed.groupby([rows["store"], block]).transform("sum")
    long_closed = (closed == 1) & (run_length >= 3)
    reopen = (rows["open"] == 1) & long_closed.groupby(rows["store"]).shift(1, fill_value=False)
    n_reopen = reopen.groupby(rows["store"]).cumsum()
    day_number = rows.groupby([rows["store"], n_reopen]).cumcount() + 1
    rows["days_after_reopen"] = np.where(n_reopen > 0, day_number, np.nan)
    return rows, int(reopen.sum())


def spikes(df):
    open_rows = open_days(df)
    uplift = promo_uplift(open_rows, "sales")
    by_store = open_rows.groupby(["store", "promo"])["sales"].mean().unstack()
    by_dow = open_rows.groupby([open_rows["date"].dt.day_of_week, "promo"])["sales"].mean().unstack()
    holiday = open_rows["state_holiday"].map({"0": "none", "a": "public", "b": "Easter", "c": "Christmas"})
    by_holiday = open_rows.groupby(holiday)["sales"].agg(["mean", "size"])
    by_holiday["index"] = by_holiday["mean"] / by_holiday.loc["none", "mean"]
    school = open_rows.groupby("school_holiday")["sales"].mean()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    positions = np.arange(len(by_dow))
    axes[0].bar(positions - 0.19, by_dow[0], 0.38, color=GREY, label="no promo")
    axes[0].bar(positions + 0.19, by_dow[1].reindex(by_dow.index), 0.38, color=MAIN, label="promo")
    axes[0].set_xticks(positions, [DOW_NAMES[index] for index in by_dow.index])
    axes[0].set(title=f"Promo uplift by weekday (overall {uplift:+.0%})",
                ylabel="Mean sales per open store")
    axes[0].legend()
    order = ["none", "public", "Easter", "Christmas"]
    bars = axes[1].bar(order, by_holiday.loc[order, "index"], color=MAIN, width=0.55)
    bar_labels(axes[1], bars)
    axes[1].axhline(1, color="black", lw=0.8, ls="--")
    axes[1].set(title="Open stores on state holidays (index vs normal day)", ylabel="Sales index")
    save(fig, "eda_10_promo_and_holiday_effects")

    rows, n_reopen = days_after_reopen(df)
    rows["idx"] = rows["sales"] / rows["store"].map(open_days(rows).groupby("store")["sales"].mean())
    reopen = rows[(rows["open"] == 1) & (rows["days_after_reopen"] <= 7)].groupby("days_after_reopen")["idx"].mean()
    hdays = rows.loc[rows["state_holiday"] == "a", ["store", "date"]]
    window = {}
    for offset in range(-3, 4):
        near = hdays.assign(date=hdays["date"] + pd.Timedelta(days=offset)).merge(rows, on=["store", "date"])
        window[offset] = near.loc[near["open"] == 1, "idx"].mean()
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

    open_rows = open_days(rows)
    groups = [open_rows["store"], open_rows["date"].dt.day_of_week]
    median = open_rows.groupby(groups)["sales"].transform("median")
    mad = (open_rows["sales"] - median).abs().groupby(groups).transform("median")
    outliers = open_rows[(open_rows["sales"] - median) / (1.4826 * mad.replace(0, np.nan)) > 5]
    explained = ((outliers["promo"] == 1) | (outliers["date"].dt.month == 12)
                 | (outliers["days_after_reopen"] <= 7)).mean()
    return {
        "promo_uplift": round(float(uplift), 4),
        "promo_uplift_store_median": round(float((by_store[1] / by_store[0] - 1).median()), 4),
        "promo_uplift_by_dow": (by_dow[1] / by_dow[0] - 1).dropna().round(4).to_dict(),
        "holiday_index": by_holiday["index"].round(3).to_dict(),
        "holiday_open_rows": by_holiday["size"].to_dict(),
        "school_holiday_uplift": round(float(school[1] / school[0] - 1), 4),
        "pre_holiday_index": round(float(window[-1]), 3),
        "post_holiday_index": round(float(window[1]), 3),
        "reopen_index_by_day": {int(day): round(float(value), 3) for day, value in reopen.items()},
        "reopen_events": n_reopen,
        "outlier_days_robust_z_gt5": len(outliers),
        "outliers_explained_by_promo_dec_reopen": round(float(explained), 3),
    }


def store_table(df):
    open_rows = open_days(df)
    stores = open_rows.groupby("store").agg(
        mean_sales=("sales", "mean"), cv=("sales", lambda values: values.std() / values.mean()),
        customers=("customers", "mean"), store_type=("store_type", "first"),
        assortment=("assortment", "first"), promo2=("promo2", "first"), state=("state", "first"),
        competition_distance=("competition_distance", "first"))
    stores["sales_per_customer"] = stores["mean_sales"] / stores["customers"]
    stores["competition_bin"] = pd.cut(stores["competition_distance"], [0, 500, 2000, 5000, 20000, np.inf],
                                       labels=["<0.5 km", "0.5-2 km", "2-5 km", "5-20 km", ">20 km"])
    sundays = open_rows[open_rows["date"].dt.day_of_week == 6].groupby("store").size()
    stores["opens_sunday"] = stores.index.isin(sundays[sundays > 10].index)
    return stores


def comparisons(df):
    stores = store_table(df)

    def box(ax, col, title, value="mean_sales"):
        is_cat = stores[col].dtype.name == "category"
        groups = list(stores[col].cat.categories) if is_cat else sorted(stores[col].unique())
        data = [stores.loc[stores[col] == group, value] for group in groups]
        ax.boxplot(data, tick_labels=[str(group) for group in groups], showfliers=False)
        ax.set(title=title, ylabel="Mean sales per open day" if value == "mean_sales" else value)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    box(axes[0, 0], "store_type", "Store type")
    box(axes[0, 1], "assortment", "Assortment (a basic, b extra, c extended)")
    box(axes[1, 0], "promo2", "Promo2 (0 = no, 1 = yes)")
    box(axes[1, 1], "competition_bin", "Distance to nearest competitor")
    save(fig, "eda_12_store_comparisons")

    by_state = stores.groupby("state")["mean_sales"].agg(["size", "mean"]).sort_values("mean")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    bars = ax.barh(by_state.index, by_state["mean"], color=MAIN, height=0.6)
    for bar, count in zip(bars, by_state["size"]):
        ax.annotate(f"{bar.get_width():,.0f} ({count} stores)", (bar.get_width(), bar.get_y() + 0.3),
                    xytext=(4, 0), textcoords="offset points", va="center", fontsize=8)
    ax.set(title="Mean daily sales per store by German state", xlabel="Mean sales per open day",
           xlim=(0, by_state["mean"].max() * 1.3))
    save(fig, "eda_13_state_comparison")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    box(axes[0], "store_type", "Day-to-day variability by store type", value="cv")
    types = sorted(stores["store_type"].unique())
    for store_type, color in zip(types, [MAIN, ACCENT, GOOD, GREY]):
        group = stores[stores["store_type"] == store_type]
        axes[1].scatter(group["mean_sales"], group["sales_per_customer"], s=10, alpha=0.6, color=color,
                        label=f"type {store_type}")
    axes[1].set(title="Store size vs basket value", xlabel="Mean sales per open day",
                ylabel="Sales per customer (EUR)")
    axes[1].legend()
    save(fig, "eda_14_store_variance_and_basket")

    def table(col):
        groups = stores.groupby(col, observed=True)
        return pd.DataFrame({"stores": groups.size(), "mean_sales": groups["mean_sales"].mean().round(1),
                             "median_cv": groups["cv"].median().round(3)}).to_dict(orient="index")

    return {
        "by_store_type": table("store_type"), "by_assortment": table("assortment"),
        "by_promo2": table("promo2"), "by_state": table("state"),
        "by_competition_bin": table("competition_bin"),
        "sales_per_customer_by_type": stores.groupby("store_type")["sales_per_customer"].median().round(2).to_dict(),
        "competition_distance_spearman": round(float(
            stores["competition_distance"].corr(stores["mean_sales"], method="spearman")), 3),
        "stores_open_on_sunday": int(stores["opens_sunday"].sum()),
    }
