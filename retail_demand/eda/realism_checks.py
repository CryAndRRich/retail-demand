"""Author: Tran Mai Duong"""

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import acf

from retail_demand.config import CATEGORY_TABLE
from retail_demand.eda.stores import promo_uplift

CATEGORY_INFO = CATEGORY_TABLE.set_index("category_id")
LAGS = (1, 7, 14, 28)
SHORT = {"baby_care": "baby care", "hair_body_care": "hair & body", "skin_care_cosmetics": "skin care",
         "household_cleaning": "household", "food_drinks": "food & drinks",
         "health_vitamins": "vitamins"}
LIMITS = {
    "dow_diff_pass": 0.08, "dow_diff_warn": 0.15, "dow_corr_pass": 0.95,
    "promo_rel_diff_pass": 0.25, "promo_rel_diff_warn": 0.50,
    "dec_diff_pass": 0.05, "dec_diff_warn": 0.12,
    "acf_diff_pass": 0.15, "acf_diff_warn": 0.30,
    "share_diff_pass": 0.02, "share_diff_warn": 0.04,
    "share_std_pass": 0.02, "share_std_warn": 0.04,
    "weather_corr_pass": 0.10,
    "stockout_pass": (0.02, 0.08), "stockout_warn": (0.005, 0.15),
    "cv_ratio_pass": (0.8, 2.0), "cv_ratio_warn": (0.6, 3.0),
    "zero_share_pass": 0.01, "zero_share_warn": 0.05,
    "flat_days": 7, "flat_share_pass": 0.001, "flat_share_warn": 0.01,
    "spike_z": 10, "spike_share_pass": 0.001, "spike_share_warn": 0.005,
    "smooth_ratio_pass": 0.5,
    "sum_tol_eur": 1.0, "sum_share_pass": 0.999,
    "temp_range": (-10.0, 35.0),
}


def grade_upper(value, pass_max, warn_max):
    if pd.isna(value):
        return "WARN"
    return "PASS" if value <= pass_max else "WARN" if value <= warn_max else "FAIL"


def grade_band(value, pass_band, warn_band):
    if pd.isna(value):
        return "WARN"
    if pass_band[0] <= value <= pass_band[1]:
        return "PASS"
    return "WARN" if warn_band[0] <= value <= warn_band[1] else "FAIL"


def calendar_acf(daily):
    values = acf(daily.sort_index().asfreq("D").values, nlags=max(LAGS), missing="conservative")
    return {lag: float(values[lag]) for lag in LAGS}


def consistency(df, store_days, ref, add):
    merged = store_days.merge(ref["store_day_sales"], on=["store", "date"])
    diff = (merged["demand_eur"] - merged["sales"]).abs()
    share = (diff <= LIMITS["sum_tol_eur"]).mean()
    add("consistency", "6 categories add up to Kaggle Sales (store-day)",
        "PASS" if share >= LIMITS["sum_share_pass"] else "WARN" if share >= 0.99 else "FAIL", share, 1.0,
        f">= {LIMITS['sum_share_pass']:.1%} of store-days within {LIMITS['sum_tol_eur']} EUR",
        f"max diff {diff.max():.2f} EUR")
    closed = df[df["open"] == 0]
    bad = ((closed["demand_eur"] > 0) | (closed["units_demand"] > 0)).mean()
    add("consistency", "zero demand when open = 0", "PASS" if bad == 0 else "FAIL", bad, 0.0,
        "share of closed rows with demand > 0 must be 0")


def temporal(rows, store_days, ref, add):
    k_dow = ref["dow_index"].reindex(range(7))
    s_dow = store_days.groupby(store_days["date"].dt.day_of_week)["demand_eur"].mean() / store_days["demand_eur"].mean()
    diff = (s_dow - k_dow).abs().max()
    both = pd.concat([s_dow, k_dow], axis=1).dropna()
    corr = both.corr().iloc[0, 1]
    add("temporal", "weekly shape: store total vs Kaggle",
        "PASS" if diff <= LIMITS["dow_diff_pass"] and corr >= LIMITS["dow_corr_pass"]
        else "WARN" if diff <= LIMITS["dow_diff_warn"] else "FAIL", diff, 0.0,
        f"max |index diff| <= {LIMITS['dow_diff_pass']} and corr >= {LIMITS['dow_corr_pass']}", f"corr {corr:.3f}")
    cat_mean = rows.groupby("category_id", observed=True)["units_demand"].mean()
    cat_dow = rows.groupby(["category_id", "dow"], observed=True)["units_demand"].mean().unstack().div(cat_mean, axis=0)
    cat_diff = (cat_dow - k_dow).abs().max(axis=1)
    add("temporal", "weekly shape: every category vs Kaggle",
        grade_upper(cat_diff.max(), LIMITS["dow_diff_pass"], LIMITS["dow_diff_warn"]), cat_diff.max(), 0.0,
        f"max |index diff| <= {LIMITS['dow_diff_pass']}", f"worst {cat_diff.idxmax()}")

    uplift = promo_uplift(store_days, "demand_eur")
    add("temporal", "promo uplift: store total vs Kaggle",
        grade_upper(abs(uplift / ref["promo_uplift"] - 1), LIMITS["promo_rel_diff_pass"],
                    LIMITS["promo_rel_diff_warn"]),
        uplift, ref["promo_uplift"], f"|synthetic / Kaggle - 1| <= {LIMITS['promo_rel_diff_pass']:.0%}")
    by_promo = rows.groupby(["category_id", "promo"], observed=True)["units_demand"].mean().unstack()
    cat_up = by_promo[1] / by_promo[0] - 1
    add("temporal", "promo uplift positive in every category",
        "PASS" if (cat_up > 0).all() else "FAIL", cat_up.min(), 0.0, "min uplift > 0",
        ", ".join(f"{SHORT[category]} {value:+.0%}" for category, value in cat_up.items()))
    by_level = cat_up.groupby(CATEGORY_INFO["promo_sensitivity"].reindex(cat_up.index).values).mean()
    high, medium, low = by_level.get("high"), by_level.get("medium"), by_level.get("low")
    add("temporal", "promo uplift ordered by promo_sensitivity",
        "PASS" if high > medium > low else "WARN" if high > low else "FAIL", high - low, 0.0, "high > medium > low",
        f"high {high:+.1%}, medium {medium:+.1%}, low {low:+.1%}")

    s_month = store_days.groupby(store_days["date"].dt.month)["demand_eur"].mean() / store_days["demand_eur"].mean()
    k_dec = ref["month_index"][12]
    add("temporal", "December peak: store total vs Kaggle",
        grade_upper(abs(s_month[12] - k_dec), LIMITS["dec_diff_pass"], LIMITS["dec_diff_warn"]),
        s_month[12], k_dec, f"|Dec index diff| <= {LIMITS['dec_diff_pass']}")
    cat_month = rows.groupby(["category_id", "month"], observed=True)["units_demand"].mean().unstack()
    cat_month = cat_month.div(cat_mean, axis=0)
    add("temporal", "December peak present in every category",
        "PASS" if (cat_month[12] > 1.05).all() else "WARN", cat_month[12].min(), 1.05,
        "every category Dec index > 1.05")

    acfs = {category: calendar_acf(group.groupby("date")["units_demand"].mean())
            for category, group in rows.groupby("category_id", observed=True)}
    total_acf = calendar_acf(store_days.groupby("date")["demand_eur"].mean())
    diff = max(abs(total_acf[lag] - ref["acf"][lag]) for lag in LAGS)
    add("temporal", "ACF lags 1/7/14/28: store total vs Kaggle",
        grade_upper(diff, LIMITS["acf_diff_pass"], LIMITS["acf_diff_warn"]), diff, 0.0,
        f"max |ACF diff| <= {LIMITS['acf_diff_pass']}")
    worst = max(abs(values[lag] - ref["acf"][lag]) for values in acfs.values() for lag in LAGS)
    add("temporal", "ACF lags 1/7/14/28: each category vs Kaggle",
        "PASS" if worst <= LIMITS["acf_diff_warn"] else "WARN", worst, 0.0,
        f"max |ACF diff| <= {LIMITS['acf_diff_warn']} (WARN only)")

    weekday = store_days.loc[store_days["date"].dt.day_of_week < 5, "demand_eur"].mean()
    saturday = store_days.loc[store_days["date"].dt.day_of_week == 5, "demand_eur"].mean() / weekday
    add("temporal", "Saturday / weekday ratio vs Kaggle",
        grade_upper(abs(saturday - ref["saturday_weekday_ratio"]), 0.05, 0.10), saturday,
        ref["saturday_weekday_ratio"], "|diff| <= 0.05")
    return {"k_dow": k_dow, "cat_dow": cat_dow, "cat_up": cat_up, "cat_month": cat_month, "acfs": acfs}


def distribution(rows, ref, add):
    zero = (rows["units_demand"] == 0).groupby(rows["category_id"], observed=True).mean()
    add("distribution", "zero demand on open days",
        grade_upper(zero.max(), LIMITS["zero_share_pass"], LIMITS["zero_share_warn"]), zero.max(), 0.0,
        f"<= {LIMITS['zero_share_pass']:.0%} per category", "Kaggle: 54 open days with 0 sales")
    cv = rows.groupby(["category_id", "store"], observed=True)["units_demand"].agg(
        lambda values: values.std() / values.mean() if values.mean() > 0 else np.nan)
    cv_cat = cv.groupby(level=0, observed=True).median()
    ratio = cv_cat / ref["store_cv"]
    worst = ratio[(ratio - 1).abs().idxmax()]
    add("distribution", "CV per store x category vs Kaggle store CV",
        grade_band(worst, LIMITS["cv_ratio_pass"], LIMITS["cv_ratio_warn"]), worst, 1.0,
        f"synthetic CV / Kaggle CV in {LIMITS['cv_ratio_pass']}", f"Kaggle CV {ref['store_cv']:.3f}")
    skew = rows.groupby("category_id", observed=True)["demand_eur"].skew()
    demand = rows.groupby("category_id", observed=True)["demand_eur"]
    tail = demand.quantile(0.99) / demand.median()
    add("distribution", "right skew and heavy tail (p99/p50) like Kaggle",
        "PASS" if (skew > 0).all() and (tail / ref["p99_p50"]).between(0.7, 1.5).all()
        else "WARN" if (skew > 0).all() else "FAIL", tail.max(), ref["p99_p50"],
        "skew > 0 and p99/p50 within 0.7-1.5x Kaggle", f"Kaggle skew {ref['skewness']:.2f}")
    return {"cv_cat": cv_cat}


def artifacts(rows, ref, add):
    rows = rows.sort_values(["store", "category_id", "date"])
    demand = rows["units_demand"]
    new_series = (rows["store"] != rows["store"].shift()) | (rows["category_id"] != rows["category_id"].shift())
    same = (demand == demand.shift()) & ~new_series & (demand > 0)
    run_length = same.groupby((~same).cumsum()).transform("size")
    flat = (same & (run_length >= LIMITS["flat_days"] - 1)).mean()
    add("artifacts", f"flatlines (>= {LIMITS['flat_days']} identical non-zero days)",
        grade_upper(flat, LIMITS["flat_share_pass"], LIMITS["flat_share_warn"]), flat, 0.0,
        f"share of open rows <= {LIMITS['flat_share_pass']:.1%}")

    groups = [rows["store"], rows["category_id"], rows["dow"]]
    median = demand.groupby(groups, observed=True).transform("median")
    mad = (demand - median).abs().groupby(groups, observed=True).transform("median")
    score = ((demand - median) / (1.4826 * mad.replace(0, np.nan))).abs()
    spike = ((score > LIMITS["spike_z"]) & (rows["month"] != 12)).mean()
    add("artifacts", f"impossible spikes (robust z > {LIMITS['spike_z']}, outside December)",
        grade_upper(spike, LIMITS["spike_share_pass"], LIMITS["spike_share_warn"]), spike, 0.0,
        f"share of open rows <= {LIMITS['spike_share_pass']:.1%}")

    series = rows.groupby(["store", "category_id"], observed=True)["units_demand"]
    ratio = series.agg(lambda values: values.diff().std() / values.std() if values.std() > 0 else np.nan).median()
    add("artifacts", "not unnaturally smooth (diff-std / level-std)",
        "PASS" if ratio >= LIMITS["smooth_ratio_pass"] * ref["diff_std_ratio"] else "FAIL", ratio,
        ref["diff_std_ratio"], f">= {LIMITS['smooth_ratio_pass']:.0%} of Kaggle ratio")
    const = int((series.std() == 0).sum())
    add("artifacts", "constant store x category series", "PASS" if const == 0 else "FAIL", const, 0,
        "no series without variation")
