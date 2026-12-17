# Owner: Duc
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import acf

from retail_demand.config import CATEGORIES, CATEGORY_TABLE, DISCOUNT_RANGE, INTERIM, KEY, N_STATES, TABLES
from retail_demand.plots import CATEGORY_COLORS, STATUS, save
from retail_demand.eda.kaggle import DOW_NAMES, load_kaggle, open_days

CM = CATEGORY_TABLE.set_index("category_id")
LAGS = (1, 7, 14, 28)
SHORT = {"baby_care": "baby care", "hair_body_care": "hair & body", "skin_care_cosmetics": "skin care",
         "household_cleaning": "household", "food_drinks": "food & drinks",
         "health_vitamins": "vitamins"}

T = {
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


def grade_upper(x, pass_max, warn_max):
    if pd.isna(x):
        return "WARN"
    return "PASS" if x <= pass_max else "WARN" if x <= warn_max else "FAIL"


def grade_band(x, pass_band, warn_band):
    if pd.isna(x):
        return "WARN"
    if pass_band[0] <= x <= pass_band[1]:
        return "PASS"
    return "WARN" if warn_band[0] <= x <= warn_band[1] else "FAIL"


def calendar_acf(daily):
    a = acf(daily.sort_index().asfreq("D").values, nlags=max(LAGS), missing="conservative")
    return {lag: float(a[lag]) for lag in LAGS}


def normalise_label(s):
    return s.astype(str).str.strip().str.lower().str.replace(r"[\s\-]+", "_", regex=True)


def load_synthetic():
    raw = pd.read_parquet(INTERIM / "sales_synthetic_raw.parquet")
    raw["date"] = pd.to_datetime(raw["date"])
    weather = pd.read_parquet(INTERIM / "weather_daily.parquet")
    weather["date"] = pd.to_datetime(weather["date"])
    injected = pd.read_csv(INTERIM / "injected_errors.csv")
    return raw, weather, injected


def injected_vs_detected(raw, train, injected):
    norm = raw.assign(category_id=normalise_label(raw["category_id"]))
    store_days = train.loc[train["store"].isin(raw["store"].unique()), ["store", "date"]]
    present = norm.drop_duplicates(KEY).merge(store_days, on=["store", "date"])
    detected = {
        "duplicate_row": raw.duplicated().sum(),
        "category_label": (~raw["category_id"].isin(CATEGORIES)).sum(),
        "missing_day": len(store_days) * len(CATEGORIES) - len(present),
        "missing_discount": ((raw["promo"] == 1) & raw["discount_pct"].isna()).sum(),
        "negative_units": ((raw["units_sold"] < 0) | (raw["units_demand"] < 0)).sum(),
    }
    out = injected[["error_type", "rows_affected"]].rename(columns={"rows_affected": "injected"})
    out["detected"] = out["error_type"].map(detected).astype(int)
    out["status"] = np.where(out["injected"] == out["detected"], "PASS", "WARN")
    return out


def prepare(raw):
    df = raw.assign(category_id=normalise_label(raw["category_id"])).drop_duplicates()
    df = df[df["category_id"].isin(CATEGORIES) & (df["units_demand"] >= 0) & (df["units_sold"] >= 0)]
    df = df.assign(category_id=pd.Categorical(df["category_id"], categories=CATEGORIES),
                   dow=df["date"].dt.day_of_week, month=df["date"].dt.month)
    return df.reset_index(drop=True)


def kaggle_reference(joined, stores):
    k = joined[joined["store"].isin(stores)]
    o = open_days(k)
    mean = o["sales"].mean()
    weekday = o.loc[o["date"].dt.day_of_week < 5, "sales"].mean()
    return {
        "dow_index": o.groupby(o["date"].dt.day_of_week)["sales"].mean() / mean,
        "month_index": o.groupby(o["date"].dt.month)["sales"].mean() / mean,
        "promo_uplift": o.loc[o["promo"] == 1, "sales"].mean() / o.loc[o["promo"] == 0, "sales"].mean() - 1,
        "saturday_weekday_ratio": o.loc[o["date"].dt.day_of_week == 5, "sales"].mean() / weekday,
        "acf": calendar_acf(o.groupby("date")["sales"].mean()),
        "store_cv": o.groupby("store")["sales"].agg(lambda s: s.std() / s.mean()).median(),
        "skewness": o["sales"].skew(),
        "p99_p50": o["sales"].quantile(0.99) / o["sales"].median(),
        "diff_std_ratio": o.sort_values("date").groupby("store")["sales"].agg(
            lambda s: s.diff().std() / s.std()).median(),
        "store_day_sales": k[["store", "date", "sales", "open"]],
    }


def consistency(df, sd, ref, add):
    m = sd.merge(ref["store_day_sales"], on=["store", "date"])
    diff = (m["demand_eur"] - m["sales"]).abs()
    share = (diff <= T["sum_tol_eur"]).mean()
    add("consistency", "6 categories add up to Kaggle Sales (store-day)",
        "PASS" if share >= T["sum_share_pass"] else "WARN" if share >= 0.99 else "FAIL", share, 1.0,
        f">= {T['sum_share_pass']:.1%} of store-days within {T['sum_tol_eur']} EUR",
        f"max diff {diff.max():.2f} EUR")
    closed = df[df["open"] == 0]
    bad = ((closed["demand_eur"] > 0) | (closed["units_demand"] > 0)).mean()
    add("consistency", "zero demand when open = 0", "PASS" if bad == 0 else "FAIL", bad, 0.0,
        "share of closed rows with demand > 0 must be 0")


def temporal(o, sd, ref, add):
    k_dow = ref["dow_index"].reindex(range(7))
    s_dow = sd.groupby(sd["date"].dt.day_of_week)["demand_eur"].mean() / sd["demand_eur"].mean()
    diff = (s_dow - k_dow).abs().max()
    both = pd.concat([s_dow, k_dow], axis=1).dropna()
    corr = both.corr().iloc[0, 1]
    add("temporal", "weekly shape: store total vs Kaggle",
        "PASS" if diff <= T["dow_diff_pass"] and corr >= T["dow_corr_pass"]
        else "WARN" if diff <= T["dow_diff_warn"] else "FAIL", diff, 0.0,
        f"max |index diff| <= {T['dow_diff_pass']} and corr >= {T['dow_corr_pass']}", f"corr {corr:.3f}")
    cat_mean = o.groupby("category_id", observed=True)["units_demand"].mean()
    cat_dow = o.groupby(["category_id", "dow"], observed=True)["units_demand"].mean().unstack().div(cat_mean, axis=0)
    cat_diff = (cat_dow - k_dow).abs().max(axis=1)
    add("temporal", "weekly shape: every category vs Kaggle",
        grade_upper(cat_diff.max(), T["dow_diff_pass"], T["dow_diff_warn"]), cat_diff.max(), 0.0,
        f"max |index diff| <= {T['dow_diff_pass']}", f"worst {cat_diff.idxmax()}")

    up = sd.loc[sd["promo"] == 1, "demand_eur"].mean() / sd.loc[sd["promo"] == 0, "demand_eur"].mean() - 1
    add("temporal", "promo uplift: store total vs Kaggle",
        grade_upper(abs(up / ref["promo_uplift"] - 1), T["promo_rel_diff_pass"], T["promo_rel_diff_warn"]),
        up, ref["promo_uplift"], f"|synthetic / Kaggle - 1| <= {T['promo_rel_diff_pass']:.0%}")
    cu = o.groupby(["category_id", "promo"], observed=True)["units_demand"].mean().unstack()
    cat_up = cu[1] / cu[0] - 1
    add("temporal", "promo uplift positive in every category",
        "PASS" if (cat_up > 0).all() else "FAIL", cat_up.min(), 0.0, "min uplift > 0",
        ", ".join(f"{SHORT[c]} {v:+.0%}" for c, v in cat_up.items()))
    g = cat_up.groupby(CM["promo_sensitivity"].reindex(cat_up.index).values).mean()
    hi, me, lo = g.get("high"), g.get("medium"), g.get("low")
    add("temporal", "promo uplift ordered by promo_sensitivity",
        "PASS" if hi > me > lo else "WARN" if hi > lo else "FAIL", hi - lo, 0.0, "high > medium > low",
        f"high {hi:+.1%}, medium {me:+.1%}, low {lo:+.1%}")

    s_month = sd.groupby(sd["date"].dt.month)["demand_eur"].mean() / sd["demand_eur"].mean()
    k_dec = ref["month_index"][12]
    add("temporal", "December peak: store total vs Kaggle",
        grade_upper(abs(s_month[12] - k_dec), T["dec_diff_pass"], T["dec_diff_warn"]),
        s_month[12], k_dec, f"|Dec index diff| <= {T['dec_diff_pass']}")
    cat_month = o.groupby(["category_id", "month"], observed=True)["units_demand"].mean().unstack().div(cat_mean, axis=0)
    add("temporal", "December peak present in every category",
        "PASS" if (cat_month[12] > 1.05).all() else "WARN", cat_month[12].min(), 1.05,
        "every category Dec index > 1.05")

    acfs = {c: calendar_acf(g.groupby("date")["units_demand"].mean())
            for c, g in o.groupby("category_id", observed=True)}
    total_acf = calendar_acf(sd.groupby("date")["demand_eur"].mean())
    diff = max(abs(total_acf[lag] - ref["acf"][lag]) for lag in LAGS)
    add("temporal", "ACF lags 1/7/14/28: store total vs Kaggle",
        grade_upper(diff, T["acf_diff_pass"], T["acf_diff_warn"]), diff, 0.0,
        f"max |ACF diff| <= {T['acf_diff_pass']}")
    worst = max(abs(a[lag] - ref["acf"][lag]) for a in acfs.values() for lag in LAGS)
    add("temporal", "ACF lags 1/7/14/28: each category vs Kaggle",
        "PASS" if worst <= T["acf_diff_warn"] else "WARN", worst, 0.0,
        f"max |ACF diff| <= {T['acf_diff_warn']} (WARN only)")

    weekday = sd.loc[sd["date"].dt.day_of_week < 5, "demand_eur"].mean()
    sat = sd.loc[sd["date"].dt.day_of_week == 5, "demand_eur"].mean() / weekday
    add("temporal", "Saturday / weekday ratio vs Kaggle",
        grade_upper(abs(sat - ref["saturday_weekday_ratio"]), 0.05, 0.10), sat,
        ref["saturday_weekday_ratio"], "|diff| <= 0.05")
    return {"k_dow": k_dow, "cat_dow": cat_dow, "cat_up": cat_up, "cat_month": cat_month, "acfs": acfs}


def distribution(o, ref, add):
    zero = (o["units_demand"] == 0).groupby(o["category_id"], observed=True).mean()
    add("distribution", "zero demand on open days",
        grade_upper(zero.max(), T["zero_share_pass"], T["zero_share_warn"]), zero.max(), 0.0,
        f"<= {T['zero_share_pass']:.0%} per category", "Kaggle: 54 open days with 0 sales")
    cv = o.groupby(["category_id", "store"], observed=True)["units_demand"].agg(
        lambda s: s.std() / s.mean() if s.mean() > 0 else np.nan)
    cv_cat = cv.groupby(level=0, observed=True).median()
    ratio = cv_cat / ref["store_cv"]
    worst = ratio[(ratio - 1).abs().idxmax()]
    add("distribution", "CV per store x category vs Kaggle store CV",
        grade_band(worst, T["cv_ratio_pass"], T["cv_ratio_warn"]), worst, 1.0,
        f"synthetic CV / Kaggle CV in {T['cv_ratio_pass']}", f"Kaggle CV {ref['store_cv']:.3f}")
    skew = o.groupby("category_id", observed=True)["demand_eur"].skew()
    tail = o.groupby("category_id", observed=True)["demand_eur"].agg(lambda s: s.quantile(0.99) / s.median())
    add("distribution", "right skew and heavy tail (p99/p50) like Kaggle",
        "PASS" if (skew > 0).all() and (tail / ref["p99_p50"]).between(0.7, 1.5).all()
        else "WARN" if (skew > 0).all() else "FAIL", tail.max(), ref["p99_p50"],
        "skew > 0 and p99/p50 within 0.7-1.5x Kaggle", f"Kaggle skew {ref['skewness']:.2f}")
    return {"cv_cat": cv_cat}


def artifacts(o, ref, add):
    o = o.sort_values(["store", "category_id", "date"])
    v = o["units_demand"]
    new_series = (o["store"] != o["store"].shift()) | (o["category_id"] != o["category_id"].shift())
    same = (v == v.shift()) & ~new_series & (v > 0)
    run = same.groupby((~same).cumsum()).transform("size")
    flat = (same & (run >= T["flat_days"] - 1)).mean()
    add("artifacts", f"flatlines (>= {T['flat_days']} identical non-zero days)",
        grade_upper(flat, T["flat_share_pass"], T["flat_share_warn"]), flat, 0.0,
        f"share of open rows <= {T['flat_share_pass']:.1%}")

    grp = [o["store"], o["category_id"], o["dow"]]
    med = v.groupby(grp, observed=True).transform("median")
    mad = (v - med).abs().groupby(grp, observed=True).transform("median")
    z = ((v - med) / (1.4826 * mad.replace(0, np.nan))).abs()
    spike = ((z > T["spike_z"]) & (o["month"] != 12)).mean()
    add("artifacts", f"impossible spikes (robust z > {T['spike_z']}, outside December)",
        grade_upper(spike, T["spike_share_pass"], T["spike_share_warn"]), spike, 0.0,
        f"share of open rows <= {T['spike_share_pass']:.1%}")

    series = o.groupby(["store", "category_id"], observed=True)["units_demand"]
    ratio = series.agg(lambda s: s.diff().std() / s.std() if s.std() > 0 else np.nan).median()
    add("artifacts", "not unnaturally smooth (diff-std / level-std)",
        "PASS" if ratio >= T["smooth_ratio_pass"] * ref["diff_std_ratio"] else "FAIL", ratio,
        ref["diff_std_ratio"], f">= {T['smooth_ratio_pass']:.0%} of Kaggle ratio")
    const = int((series.std() == 0).sum())
    add("artifacts", "constant store x category series", "PASS" if const == 0 else "FAIL", const, 0,
        "no series without variation")


def shares(o):
    o = o[o["demand_eur"] > 0]
    return o.assign(share=o["demand_eur"] / o.groupby(["store", "date"])["demand_eur"].transform("sum"))


def category(s, add):
    mean_share = s.groupby("category_id", observed=True)["share"].mean()
    diff = (mean_share - CM["sales_share"]).abs()
    add("category", "mean category shares match the table",
        grade_upper(diff.max(), T["share_diff_pass"], T["share_diff_warn"]), diff.max(), 0.0,
        f"max |share - table| <= {T['share_diff_pass']}")
    monthly = s.groupby([s["date"].dt.to_period("M"), "category_id"], observed=True)["share"].mean().unstack()
    std = monthly.std()
    add("category", "category shares stable month to month",
        grade_upper(std.max(), T["share_std_pass"], T["share_std_warn"]), std.max(), 0.0,
        f"max std of monthly share <= {T['share_std_pass']}", f"most variable: {std.idxmax()}")
    sw = (s[s["month"].isin([6, 7, 8])].groupby("category_id", observed=True)["share"].mean()
          - s[s["month"].isin([12, 1, 2])].groupby("category_id", observed=True)["share"].mean())
    ok = [sw["skin_care_cosmetics"] > 0, sw["health_vitamins"] < 0, abs(sw["baby_care"]) < 0.01]
    add("category", "seasonal share direction (skin care summer, vitamins winter, baby stable)",
        "PASS" if all(ok) else "WARN" if sum(ok) == 2 else "FAIL", sum(ok), 3, "all 3 rules hold")
    return {"monthly_share": monthly}


def weather_checks(s, weather, add):
    grp = [s["store"], s["date"].dt.to_period("M"), s["category_id"]]
    s = s.assign(share_dev=s["share"] - s.groupby(grp, observed=True)["share"].transform("mean"),
                 temp_dev=s["temp_c"] - s.groupby(grp, observed=True)["temp_c"].transform("mean"))
    r = pd.DataFrame({c: {"corr_temp": g["share"].corr(g["temp_c"]),
                          "corr_within_month": g["share_dev"].corr(g["temp_dev"]),
                          "rainy_minus_dry": g.loc[g["is_rainy"] == 1, "share"].mean()
                          - g.loc[g["is_rainy"] == 0, "share"].mean()}
                      for c, g in s.groupby("category_id", observed=True)}).T
    skin, vit, m = r.loc["skin_care_cosmetics"], r.loc["health_vitamins"], T["weather_corr_pass"]

    def positive(x, limit):
        return "PASS" if x >= limit else "WARN" if x > 0 else "FAIL"

    add("weather", "skin care share rises with temperature", positive(skin["corr_temp"], m),
        skin["corr_temp"], m, f"corr(share, temp) >= {m}")
    add("weather", "skin care reacts to daily heat (within month)",
        positive(skin["corr_within_month"], m / 2), skin["corr_within_month"], m / 2,
        f"within-month corr >= {m / 2}")
    add("weather", "health & vitamins share rises with cold", positive(-vit["corr_temp"], m),
        vit["corr_temp"], -m, f"corr(share, temp) <= -{m}")
    add("weather", "health & vitamins share higher on rainy days",
        "PASS" if vit["rainy_minus_dry"] > 0 else "WARN", vit["rainy_minus_dry"], 0.0, "rainy - dry > 0")
    low = [c for c in CATEGORIES if CM.loc[c, "weather_sensitivity"] == "low"]
    mx = r.loc[low, "corr_within_month"].abs().max()
    add("weather", "low-sensitivity categories barely react to weather",
        "PASS" if mx < 0.2 else "WARN", mx, 0.2, "|within-month corr| < 0.2")

    lo, hi = T["temp_range"]
    out = ((weather["temp_c"] < lo) | (weather["temp_c"] > hi)).mean()
    add("weather", "temperature realistic for Germany",
        "PASS" if out < 0.001 else "WARN" if out < 0.01 else "FAIL", out, 0.0,
        f"share outside [{lo}, {hi}] C < 0.1%",
        f"range {weather['temp_c'].min():.1f} .. {weather['temp_c'].max():.1f} C")
    n_days = weather["date"].nunique()
    cover = len(weather.drop_duplicates(["state", "date"]))
    add("weather", f"weather covers {N_STATES} states x every day", "PASS" if cover == N_STATES * n_days
        else "FAIL", cover, N_STATES * n_days, "no gaps")
    rain = weather.groupby(weather["date"].dt.month)["is_rainy"].mean()
    autumn = rain[[9, 10, 11]].mean() - rain[[4, 5, 6]].mean()
    add("weather", "more rainy days in autumn than spring", "PASS" if autumn > 0 else "WARN",
        autumn, 0.0, "autumn - spring > 0")
    return {"weather_shares": s}


def inventory(df, o, add):
    o = o[o["units_demand"] > 0]
    rate = o.groupby("category_id", observed=True)["is_stockout"].mean()
    for c, x in rate.items():
        add("inventory", f"stockout rate {c}", grade_band(x, T["stockout_pass"], T["stockout_warn"]),
            x, 0.05, f"{T['stockout_pass'][0]:.0%}-{T['stockout_pass'][1]:.0%} of open days")
    lost = 1 - o["units_sold"].sum() / o["units_demand"].sum()
    add("inventory", "lost sales share (units)", grade_band(lost, (0.002, 0.05), (0.0005, 0.10)),
        lost, 0.02, "0.2%-5% of demand lost to stockouts")
    neg = (df[["stock_start", "stock_end"]] < 0).any(axis=1).mean()
    add("inventory", "stock never negative", "PASS" if neg == 0 else "FAIL", neg, 0, "share = 0")
    cover = (o["stock_start"] / o.groupby(["store", "category_id"], observed=True)["units_demand"]
             .transform("mean")).median()
    add("inventory", "median stock cover (days of demand)", grade_band(cover, (3, 30), (1, 60)),
        cover, 14, "3-30 days (lead time + 7 days + safety stock)")
    return {"stockout_rate": rate}


def price(o, add):
    p = o[o["promo"] == 1].dropna(subset=["discount_pct"])
    sens = p["category_id"].map(CM["promo_sensitivity"]).astype(str)
    lo, hi = sens.map(lambda x: DISCOUNT_RANGE[x][0]), sens.map(lambda x: DISCOUNT_RANGE[x][1])
    out = ((p["discount_pct"] < lo) | (p["discount_pct"] > hi)).mean()
    add("price", "discount_pct inside the range of its promo_sensitivity",
        "PASS" if out == 0 else "WARN" if out < 0.01 else "FAIL", out, 0.0, "high 20-30, medium 10-20, low 5-10")
    off = (o.loc[o["promo"] == 0, "discount_pct"].fillna(0) > 0).mean()
    add("price", "no discount on non-promo days", "PASS" if off == 0 else "FAIL", off, 0.0, "share = 0")

    base = o[o["promo"] == 0].groupby(["store", "category_id", "dow"], observed=True)["units_demand"].mean()
    pp = p.join(base.rename("base"), on=["store", "category_id", "dow"])
    pp = pp[pp["base"] > 0]
    pp = pp.assign(uplift=pp["units_demand"] / pp["base"] - 1)
    g = pp.groupby("category_id", observed=True)
    elasticity = g["uplift"].mean() / -(g["discount_pct"].mean() / 100)
    corr = g.apply(lambda x: x["uplift"].corr(x["discount_pct"]), include_groups=False)
    add("price", "negative price elasticity in every category",
        "PASS" if elasticity.between(-6, -0.5).all() else "WARN" if (elasticity < 0).all() else "FAIL",
        elasticity.max(), -2.0, "elasticity between -6 and -0.5 (typical FMCG promo)")
    add("price", "deeper discount -> more units (within promo days)",
        "PASS" if (corr > 0.05).all() else "WARN", corr.min(), 0.05,
        "corr(discount_pct, uplift) > 0.05 in every category",
        "WARN = discount depth is random and does not drive demand")
    return {"promo_days": pp}


def run_checks(df, ref, weather):
    rows = []

    def add(group, check, status, value, benchmark, rule, detail=""):
        rows.append({"group": group, "check": check, "status": status, "value": value,
                     "benchmark": benchmark, "rule": rule, "detail": detail})

    o = df[df["open"] == 1]
    sd = df.groupby(["store", "date"]).agg(demand_eur=("demand_eur", "sum"), open=("open", "max"),
                                           promo=("promo", "max")).reset_index()
    sd_open = sd[(sd["open"] == 1) & (sd["demand_eur"] > 0)]
    s = shares(o)
    plot_data = {}
    consistency(df, sd, ref, add)
    plot_data.update(temporal(o, sd_open, ref, add))
    plot_data.update(distribution(o, ref, add))
    artifacts(o, ref, add)
    plot_data.update(category(s, add))
    plot_data.update(weather_checks(s, weather, add))
    plot_data.update(inventory(df, o, add))
    plot_data.update(price(o, add))
    checks = pd.DataFrame(rows)
    for col in ("value", "benchmark"):
        checks[col] = pd.to_numeric(checks[col]).round(4)
    return checks, plot_data


def colors(cats):
    return [CATEGORY_COLORS[c] for c in cats]


def make_figures(df, ref, d, checks):
    cats = CATEGORIES
    x = np.arange(len(cats))
    labels = [SHORT[c] for c in cats]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    axes[0].plot(range(7), d["k_dow"].values, color="black", lw=3, marker="s", label="Kaggle")
    for c in cats:
        axes[0].plot(range(7), d["cat_dow"].loc[c].reindex(range(7)).values, lw=1.2, marker="o",
                     ms=3, color=CATEGORY_COLORS[c], label=SHORT[c])
    axes[0].set_xticks(range(7), DOW_NAMES)
    axes[0].set(title="Weekly shape: categories vs Kaggle", ylabel="Index (1 = average)")
    axes[0].legend(ncols=2)
    axes[1].bar(x, d["cat_up"][cats].values, 0.6, color=colors(cats))
    axes[1].axhline(ref["promo_uplift"], color="black", ls="--", lw=1,
                    label=f"Kaggle {ref['promo_uplift']:+.0%}")
    axes[1].set_xticks(x, labels)
    axes[1].set(title="Promo uplift by category (units)", ylabel="Uplift")
    axes[1].legend()
    save(fig, "eda_15_realism_weekly_shape_and_promo")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    months = np.arange(1, 13)
    axes[0].plot(months, ref["month_index"].reindex(months).values, color="black", lw=3,
                 marker="s", label="Kaggle")
    for c in cats:
        axes[0].plot(months, d["cat_month"].loc[c].reindex(months).values, lw=1.2, marker="o",
                     ms=3, color=CATEGORY_COLORS[c], label=SHORT[c])
    axes[0].set_xticks(months, list("JFMAMJJASOND"))
    axes[0].set(title="Monthly index and December peak", ylabel="Index (1 = average)")
    axes[0].legend(ncols=2)
    axes[1].plot(LAGS, [ref["acf"][lag] for lag in LAGS], color="black", lw=2.5, marker="s",
                 label="Kaggle")
    for c in cats:
        axes[1].plot(LAGS, [d["acfs"][c][lag] for lag in LAGS], lw=1.2, marker="o",
                     color=CATEGORY_COLORS[c], label=SHORT[c])
    axes[1].set_xticks(LAGS)
    axes[1].set(title="Autocorrelation at lags 1/7/14/28", xlabel="Lag (days)", ylabel="ACF")
    axes[1].legend(ncols=2)
    save(fig, "eda_16_realism_december_peak_and_acf")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    bins = np.linspace(0, 3, 61)
    k = open_days(ref["store_day_sales"])
    axes[0].hist(k["sales"] / k.groupby("store")["sales"].transform("mean"), bins=bins,
                 density=True, color="grey", alpha=0.3, label="Kaggle store sales")
    o = df[df["open"] == 1]
    for c in cats:
        g = o[o["category_id"] == c]
        h, e = np.histogram(g["units_demand"] / g.groupby("store")["units_demand"].transform("mean"),
                            bins=bins, density=True)
        axes[0].plot((e[1:] + e[:-1]) / 2, h, lw=1.2, color=CATEGORY_COLORS[c], label=SHORT[c])
    axes[0].set(title="Demand relative to its own store mean (open days)",
                xlabel="Demand / store mean", ylabel="Density")
    axes[0].legend()
    axes[1].bar(x, d["cv_cat"][cats].values, 0.6, color=colors(cats))
    axes[1].axhline(ref["store_cv"], color="black", ls="--", lw=1, label=f"Kaggle {ref['store_cv']:.2f}")
    axes[1].set_xticks(x, labels)
    axes[1].set(title="Median CV per store x category", ylabel="CV")
    axes[1].legend()
    save(fig, "eda_17_realism_distribution_and_cv")

    fig, ax = plt.subplots(figsize=(12, 4.5))
    monthly = d["monthly_share"]
    for c in cats:
        ax.plot(monthly.index.to_timestamp(), monthly[c].values, color=CATEGORY_COLORS[c], lw=1.8,
                label=SHORT[c])
        ax.axhline(CM.loc[c, "sales_share"], color=CATEGORY_COLORS[c], lw=0.8, ls=":")
    ax.set(title="Monthly category share of store sales (dotted = target table)",
           ylabel="Share of store sales")
    ax.legend(ncols=3)
    save(fig, "eda_18_realism_category_shares")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    s = d["weather_shares"]
    for ax, c in zip(axes[:2], ["skin_care_cosmetics", "health_vitamins"]):
        g = s[s["category_id"] == c]
        m = g.groupby(pd.cut(g["temp_c"], np.arange(-10, 36, 3)), observed=True)["share"].agg(["mean", "size"])
        m = m[m["size"] >= 30]
        ax.plot([iv.mid for iv in m.index], m["mean"], marker="o", color=CATEGORY_COLORS[c])
        ax.axhline(CM.loc[c, "sales_share"], color="grey", ls=":", lw=1)
        ax.set(title=f"{SHORT[c]} share vs temperature", xlabel="Temperature (C)",
               ylabel="Share of store sales")
    rain = s.groupby(["category_id", "is_rainy"], observed=True)["share"].mean().unstack()
    axes[2].bar(x, ((rain[1] - rain[0]) * 100)[cats].values, 0.6, color=colors(cats))
    axes[2].axhline(0, color="black", lw=0.8)
    axes[2].set_xticks(x, labels, rotation=20)
    axes[2].set(title="Rainy minus dry day share", ylabel="Percentage points")
    save(fig, "eda_19_realism_weather_effect")

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.axhspan(*T["stockout_pass"], color=STATUS["PASS"], alpha=0.1, label="PASS band 2-8%")
    ax.bar(x, d["stockout_rate"][cats].values, 0.6, color=colors(cats))
    ax.set_xticks(x, labels)
    ax.set(title="Stockout rate per category (open days with demand)", ylabel="Share of days")
    ax.legend()
    save(fig, "eda_20_realism_stockout_rate")

    fig, ax = plt.subplots(figsize=(10, 4.2))
    pp = d["promo_days"]
    for c in cats:
        g = pp[pp["category_id"] == c]
        b = g.groupby(g["discount_pct"].round(0))["uplift"].mean()
        ax.plot(b.index, b.values, marker="o", ms=3, lw=1.2, color=CATEGORY_COLORS[c], label=SHORT[c])
    ax.axhline(0, color="black", lw=0.8)
    ax.set(title="Units uplift vs discount depth (promo days)", xlabel="discount_pct (%)",
           ylabel="Uplift vs same store/weekday base")
    ax.legend(ncols=2)
    save(fig, "eda_21_realism_discount_elasticity")

    fig, ax = plt.subplots(figsize=(12, 0.3 * len(checks) + 1.2))
    ax.set_axis_off()
    for i, r in enumerate(checks.itertuples()):
        y = len(checks) - i
        ax.add_patch(plt.Rectangle((0, y - 0.4), 0.07, 0.8, color=STATUS[r.status]))
        ax.text(0.035, y, r.status, ha="center", va="center", fontsize=7.5, color="white", weight="bold")
        ax.text(0.085, y, f"[{r.group}] {r.check}", va="center", fontsize=8.5)
        ax.text(1.0, y, f"{r.value:.3f}", va="center", ha="right", fontsize=8.5)
    ax.set(xlim=(0, 1), ylim=(0.3, len(checks) + 0.7))
    n = checks["status"].value_counts()
    ax.set_title("Realism scorecard: " + ", ".join(f"{n.get(k, 0)} {k}" for k in STATUS))
    save(fig, "eda_22_realism_scorecard")


def main():
    raw, weather, injected = load_synthetic()
    joined, train, _, _ = load_kaggle()
    TABLES.mkdir(parents=True, exist_ok=True)
    errors = injected_vs_detected(raw, train, injected)
    errors.to_csv(TABLES / "injected_vs_detected.csv", index=False)
    print(errors.to_string(index=False))

    df = prepare(raw)
    print(f"Realism prep: {len(raw):,} raw rows -> {len(df):,} rows used")
    del raw
    ref = kaggle_reference(joined, df["store"].unique())
    checks, plot_data = run_checks(df, ref, weather)
    checks.to_csv(TABLES / "realism_checks.csv", index=False)
    make_figures(df, ref, plot_data, checks)
    print(checks[["group", "check", "status", "value", "benchmark"]].to_string(index=False))
    print(checks["status"].value_counts().to_string())


if __name__ == "__main__":
    main()
