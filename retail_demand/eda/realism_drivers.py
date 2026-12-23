"""Author: Tran Mai Duong"""

import pandas as pd

from retail_demand.config import CATEGORIES, DISCOUNT_RANGE, N_STATES
from retail_demand.eda.realism_checks import CATEGORY_INFO, LIMITS, grade_band, grade_upper


def shares(rows):
    rows = rows[rows["demand_eur"] > 0]
    return rows.assign(share=rows["demand_eur"] / rows.groupby(["store", "date"])["demand_eur"].transform("sum"))


def category(share_rows, add):
    mean_share = share_rows.groupby("category_id", observed=True)["share"].mean()
    diff = (mean_share - CATEGORY_INFO["sales_share"]).abs()
    add("category", "mean category shares match the table",
        grade_upper(diff.max(), LIMITS["share_diff_pass"], LIMITS["share_diff_warn"]), diff.max(), 0.0,
        f"max |share - table| <= {LIMITS['share_diff_pass']}")
    month = share_rows["date"].dt.to_period("M")
    monthly = share_rows.groupby([month, "category_id"], observed=True)["share"].mean().unstack()
    std = monthly.std()
    add("category", "category shares stable month to month",
        grade_upper(std.max(), LIMITS["share_std_pass"], LIMITS["share_std_warn"]), std.max(), 0.0,
        f"max std of monthly share <= {LIMITS['share_std_pass']}", f"most variable: {std.idxmax()}")
    summer_gap = (
        share_rows[share_rows["month"].isin([6, 7, 8])].groupby("category_id", observed=True)["share"].mean()
        - share_rows[share_rows["month"].isin([12, 1, 2])].groupby("category_id", observed=True)["share"].mean()
    )
    rules = [summer_gap["skin_care_cosmetics"] > 0, summer_gap["health_vitamins"] < 0,
             abs(summer_gap["baby_care"]) < 0.01]
    add("category", "seasonal share direction (skin care summer, vitamins winter, baby stable)",
        "PASS" if all(rules) else "WARN" if sum(rules) == 2 else "FAIL", sum(rules), 3, "all 3 rules hold")
    return {"monthly_share": monthly}


def weather_checks(share_rows, weather, add):
    groups = [share_rows["store"], share_rows["date"].dt.to_period("M"), share_rows["category_id"]]
    normal = share_rows.groupby(groups, observed=True)[["share", "temp_c"]].transform("mean")
    share_rows = share_rows.assign(share_dev=share_rows["share"] - normal["share"],
                                   temp_dev=share_rows["temp_c"] - normal["temp_c"])
    effects = pd.DataFrame({category: {"corr_temp": group["share"].corr(group["temp_c"]),
                                       "corr_within_month": group["share_dev"].corr(group["temp_dev"]),
                                       "rainy_minus_dry": group.loc[group["is_rainy"] == 1, "share"].mean()
                                       - group.loc[group["is_rainy"] == 0, "share"].mean()}
                            for category, group in share_rows.groupby("category_id", observed=True)}).T
    skin, vitamins = effects.loc["skin_care_cosmetics"], effects.loc["health_vitamins"]
    min_corr = LIMITS["weather_corr_pass"]

    def positive(value, limit):
        return "PASS" if value >= limit else "WARN" if value > 0 else "FAIL"

    add("weather", "skin care share rises with temperature", positive(skin["corr_temp"], min_corr),
        skin["corr_temp"], min_corr, f"corr(share, temp) >= {min_corr}")
    add("weather", "skin care reacts to daily heat (within month)",
        positive(skin["corr_within_month"], min_corr / 2), skin["corr_within_month"], min_corr / 2,
        f"within-month corr >= {min_corr / 2}")
    add("weather", "health & vitamins share rises with cold", positive(-vitamins["corr_temp"], min_corr),
        vitamins["corr_temp"], -min_corr, f"corr(share, temp) <= -{min_corr}")
    add("weather", "health & vitamins share higher on rainy days",
        "PASS" if vitamins["rainy_minus_dry"] > 0 else "WARN", vitamins["rainy_minus_dry"], 0.0, "rainy - dry > 0")
    low = [category for category in CATEGORIES if CATEGORY_INFO.loc[category, "weather_sensitivity"] == "low"]
    strongest = effects.loc[low, "corr_within_month"].abs().max()
    add("weather", "low-sensitivity categories barely react to weather",
        "PASS" if strongest < 0.2 else "WARN", strongest, 0.2, "|within-month corr| < 0.2")

    low_temp, high_temp = LIMITS["temp_range"]
    outside = ((weather["temp_c"] < low_temp) | (weather["temp_c"] > high_temp)).mean()
    add("weather", "temperature realistic for Germany",
        "PASS" if outside < 0.001 else "WARN" if outside < 0.01 else "FAIL", outside, 0.0,
        f"share outside [{low_temp}, {high_temp}] C < 0.1%",
        f"range {weather['temp_c'].min():.1f} .. {weather['temp_c'].max():.1f} C")
    n_days = weather["date"].nunique()
    cover = len(weather.drop_duplicates(["state", "date"]))
    add("weather", f"weather covers {N_STATES} states x every day", "PASS" if cover == N_STATES * n_days
        else "FAIL", cover, N_STATES * n_days, "no gaps")
    rain = weather.groupby(weather["date"].dt.month)["is_rainy"].mean()
    autumn = rain[[9, 10, 11]].mean() - rain[[4, 5, 6]].mean()
    add("weather", "more rainy days in autumn than spring", "PASS" if autumn > 0 else "WARN",
        autumn, 0.0, "autumn - spring > 0")
    return {"weather_shares": share_rows}


def inventory(df, rows, add):
    rows = rows[rows["units_demand"] > 0]
    rate = rows.groupby("category_id", observed=True)["is_stockout"].mean()
    for category, value in rate.items():
        add("inventory", f"stockout rate {category}", grade_band(
            value, LIMITS["stockout_pass"], LIMITS["stockout_warn"]),
            value, 0.05, f"{LIMITS['stockout_pass'][0]:.0%}-{LIMITS['stockout_pass'][1]:.0%} of open days")
    lost = 1 - rows["units_sold"].sum() / rows["units_demand"].sum()
    add("inventory", "lost sales share (units)", grade_band(lost, (0.002, 0.05), (0.0005, 0.10)),
        lost, 0.02, "0.2%-5% of demand lost to stockouts")
    negative = (df[["stock_start", "stock_end"]] < 0).any(axis=1).mean()
    add("inventory", "stock never negative", "PASS" if negative == 0 else "FAIL", negative, 0, "share = 0")
    cover = (rows["stock_start"] / rows.groupby(["store", "category_id"], observed=True)["units_demand"]
             .transform("mean")).median()
    add("inventory", "median stock cover (days of demand)", grade_band(cover, (3, 30), (1, 60)),
        cover, 14, "3-30 days (lead time + 7 days + safety stock)")
    return {"stockout_rate": rate}


def price(rows, add):
    promo_rows = rows[rows["promo"] == 1].dropna(subset=["discount_pct"])
    sensitivity = promo_rows["category_id"].map(CATEGORY_INFO["promo_sensitivity"]).astype(str)
    low = sensitivity.map(lambda level: DISCOUNT_RANGE[level][0])
    high = sensitivity.map(lambda level: DISCOUNT_RANGE[level][1])
    outside = ((promo_rows["discount_pct"] < low) | (promo_rows["discount_pct"] > high)).mean()
    add("price", "discount_pct inside the range of its promo_sensitivity",
        "PASS" if outside == 0 else "WARN" if outside < 0.01 else "FAIL", outside, 0.0,
        "high 20-30, medium 10-20, low 5-10")
    stray = (rows.loc[rows["promo"] == 0, "discount_pct"].fillna(0) > 0).mean()
    add("price", "no discount on non-promo days", "PASS" if stray == 0 else "FAIL", stray, 0.0, "share = 0")

    base = rows[rows["promo"] == 0].groupby(["store", "category_id", "dow"], observed=True)["units_demand"].mean()
    lifted = promo_rows.join(base.rename("base"), on=["store", "category_id", "dow"])
    lifted = lifted[lifted["base"] > 0]
    lifted = lifted.assign(uplift=lifted["units_demand"] / lifted["base"] - 1)
    groups = lifted.groupby("category_id", observed=True)
    elasticity = groups["uplift"].mean() / -(groups["discount_pct"].mean() / 100)
    corr = groups.apply(lambda group: group["uplift"].corr(group["discount_pct"]), include_groups=False)
    add("price", "negative price elasticity in every category",
        "PASS" if elasticity.between(-6, -0.5).all() else "WARN" if (elasticity < 0).all() else "FAIL",
        elasticity.max(), -2.0, "elasticity between -6 and -0.5 (typical FMCG promo)")
    add("price", "deeper discount -> more units (within promo days)",
        "PASS" if (corr > 0.05).all() else "WARN", corr.min(), 0.05,
        "corr(discount_pct, uplift) > 0.05 in every category",
        "WARN = discount depth is random and does not drive demand")
    return {"promo_days": lifted}
