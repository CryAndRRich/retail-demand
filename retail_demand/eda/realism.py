"""Part B: automated realism check of the synthetic category data.

Every check returns a CheckResult graded PASS / WARN / FAIL with the metric,
the benchmark it was compared to and the rule used. Benchmarks come from the
Kaggle data of the *same stores* when train.csv is available, otherwise from
the frozen numbers in config.KAGGLE_BENCHMARKS.

Groups:
  consistency - categories add up to Kaggle sales, closed days are zero
  temporal    - weekly shape, promo uplift, December peak, ACF, weekend ratio
  distribution- zero inflation, CV, skew / heavy tails
  artifacts   - flatlines, impossible spikes, unnaturally smooth series
  category    - shares match the table and stay stable, seasonal direction
  weather     - skin care up with heat, vitamins up with cold / rain
  inventory   - stockout rate per category, stock never negative
  price       - discount ranges, negative discount elasticity
"""
from __future__ import annotations

import logging
from dataclasses import asdict, dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import acf

from . import config as C
from . import plotting as P

log = logging.getLogger(__name__)
T = C.THRESHOLDS
LAGS = (1, 7, 14, 28)
CM = C.CATEGORY_TABLE.set_index("category_id")
DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


@dataclass
class CheckResult:
    group: str
    check: str
    status: str
    value: float | str | None
    benchmark: float | str | None
    rule: str
    detail: str = ""
    dataset: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("value", "benchmark"):
            if isinstance(d[k], (float, np.floating)):
                d[k] = None if np.isnan(d[k]) else round(float(d[k]), 4)
        return d


def calendar_acf(daily: pd.Series, lags=LAGS) -> dict:
    """ACF on a calendar-complete daily series (days with no open store = NaN).

    Without reindexing, dropping Sundays would make "lag 7" mean 8 calendar days.
    """
    s = daily.sort_index().asfreq("D")
    a = acf(s.values, nlags=max(lags), missing="conservative")
    return {lag: float(a[lag]) for lag in lags}


def _grade_upper(x: float, pass_max: float, warn_max: float) -> str:
    if x is None or np.isnan(x):
        return "WARN"
    return "PASS" if x <= pass_max else ("WARN" if x <= warn_max else "FAIL")


def _grade_band(x: float, pass_band: tuple, warn_band: tuple) -> str:
    if x is None or np.isnan(x):
        return "WARN"
    if pass_band[0] <= x <= pass_band[1]:
        return "PASS"
    return "WARN" if warn_band[0] <= x <= warn_band[1] else "FAIL"


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------
def prepare(cat: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Minimal fixes so injected errors do not distort the *signal* checks.

    Realism is about the generated behaviour, not the injected errors (those are
    counted in quality.py). Here we drop exact duplicates, unknown labels and
    negative units only.
    """
    n0 = len(cat)
    df = cat.drop_duplicates()
    df = df[df["category_id"].isin(C.CATEGORIES)].copy()
    df["category_id"] = pd.Categorical(df["category_id"], categories=C.CATEGORIES)
    neg = df["units_demand"] < 0
    if "units_sold" in df.columns:
        neg |= df["units_sold"] < 0
    df = df[~neg]
    df["dow"] = df["date"].dt.day_of_week
    df["month"] = df["date"].dt.month
    return df.reset_index(drop=True), {"rows_in": n0, "rows_used": len(df)}


def kaggle_reference(kaggle: pd.DataFrame | None, stores) -> dict:
    """Benchmarks from Kaggle restricted to the same stores (or frozen numbers)."""
    if kaggle is None:
        ref = dict(C.KAGGLE_BENCHMARKS)
        ref["source"] = "frozen benchmarks (train.csv not available)"
        return ref
    k = kaggle[kaggle["store"].isin(stores)]
    o = k[(k["open"] == 1) & (k["sales"] > 0)]
    mean = o["sales"].mean()
    dow = o.groupby(o["date"].dt.day_of_week)["sales"].mean() / mean
    month = o.groupby(o["date"].dt.month)["sales"].mean() / mean
    k_acf = calendar_acf(o.groupby("date")["sales"].mean())
    cv = o.groupby("store")["sales"].agg(lambda s: s.std() / s.mean())
    weekday = o.loc[o["date"].dt.day_of_week < 5, "sales"].mean()
    ratio = o.sort_values("date").groupby("store")["sales"].agg(
        lambda s: s.diff().std() / s.std())
    return {
        "source": f"Kaggle train.csv, same {k['store'].nunique()} stores",
        "dow_index": dow.to_dict(),
        "month_index": month.to_dict(),
        "promo_uplift": o.loc[o["promo"] == 1, "sales"].mean() /
        o.loc[o["promo"] == 0, "sales"].mean() - 1,
        "december_index": float(month.get(12, np.nan)),
        "saturday_weekday_ratio": o.loc[o["date"].dt.day_of_week == 5, "sales"].mean() / weekday,
        "acf_open_daily_mean": k_acf,
        "store_cv_median": float(cv.median()),
        "skewness": float(o["sales"].skew()),
        "p99_p50": float(o["sales"].quantile(.99) / o["sales"].median()),
        "diff_std_ratio_median": float(ratio.median()),
        "store_day_sales": k[["store", "date", "sales", "open"]],
    }


# ---------------------------------------------------------------------------
# The suite
# ---------------------------------------------------------------------------
class RealismSuite:
    def __init__(self, cat: pd.DataFrame, ref: dict, dataset: str,
                 weather: pd.DataFrame | None = None):
        self.df, self.prep_info = prepare(cat)
        self.ref, self.dataset, self.weather = ref, dataset, weather
        self.results: list[CheckResult] = []
        self.metrics: dict = {"prep": self.prep_info, "reference_source": ref["source"]}
        d = self.df
        self.open = d[d["open"] == 1]
        # store-day totals (re-aggregated categories)
        self.store_day = d.groupby(["store", "date"], observed=True).agg(
            demand_eur=("demand_eur", "sum"), open=("open", "max"), promo=("promo", "max")
        ).reset_index()
        self.sd_open = self.store_day[(self.store_day["open"] == 1) &
                                      (self.store_day["demand_eur"] > 0)]

    def add(self, group, check, status, value, benchmark, rule, detail=""):
        self.results.append(CheckResult(group, check, status, value, benchmark, rule, detail,
                                        self.dataset))

    # -- consistency --------------------------------------------------------
    def consistency(self):
        sd = self.ref.get("store_day_sales")
        if sd is not None:
            m = self.store_day.merge(sd, on=["store", "date"], how="inner",
                                     suffixes=("", "_k"))
            ok = (m["demand_eur"] - m["sales"]).abs() <= T.sum_match_tol_eur
            share = ok.mean() if len(m) else np.nan
            st = ("PASS" if share >= T.sum_match_share_pass else
                  "WARN" if share >= 0.99 else "FAIL")
            self.add("consistency", "6 categories add up to Kaggle Sales (store-day)", st, share,
                     1.0, f">= {T.sum_match_share_pass:.1%} of store-days within €{T.sum_match_tol_eur}",
                     f"{(~ok).sum():,} of {len(m):,} store-days differ; max diff "
                     f"€{(m['demand_eur'] - m['sales']).abs().max():,.2f}")
            self.metrics["sum_match_share"] = float(share)
        closed = self.df[self.df["open"] == 0]
        bad = ((closed["demand_eur"] > 0) | (closed["units_demand"] > 0)).mean() if len(closed) else 0
        self.add("consistency", "zero demand when open = 0", "PASS" if bad == 0 else "FAIL",
                 bad, 0.0, "share of closed rows with demand > 0 must be 0")

    # -- temporal -----------------------------------------------------------
    def temporal(self, figs: P.FigureRegistry | None):
        o, sd = self.open, self.sd_open
        k_dow = pd.Series(self.ref["dow_index"]).astype(float)
        k_dow.index = k_dow.index.astype(int)
        k_dow = k_dow.reindex(range(7))
        s_dow = sd.groupby(sd["date"].dt.day_of_week)["demand_eur"].mean() / sd["demand_eur"].mean()
        diff = (s_dow - k_dow).abs().max()
        both = pd.concat([s_dow, k_dow], axis=1).dropna()
        corr = np.corrcoef(both.iloc[:, 0], both.iloc[:, 1])[0, 1]
        st = "PASS" if diff <= T.dow_index_max_abs_diff_pass and corr >= T.dow_corr_pass else (
            "WARN" if diff <= T.dow_index_max_abs_diff_warn else "FAIL")
        self.add("temporal", "weekly shape: store total vs Kaggle", st, diff, 0.0,
                 f"max |index diff| <= {T.dow_index_max_abs_diff_pass} and corr >= {T.dow_corr_pass}",
                 f"corr = {corr:.3f}")
        cat_dow = (o.groupby(["category_id", "dow"], observed=True)["units_demand"].mean()
                   / o.groupby("category_id", observed=True)["units_demand"].mean()).unstack()
        cat_diff = (cat_dow - k_dow).abs().max(axis=1)
        worst = cat_diff.idxmax()
        self.add("temporal", "weekly shape: every category vs Kaggle",
                 _grade_upper(cat_diff.max(), T.dow_index_max_abs_diff_pass,
                              T.dow_index_max_abs_diff_warn),
                 cat_diff.max(), 0.0, f"max |index diff| <= {T.dow_index_max_abs_diff_pass}",
                 f"worst: {worst} ({cat_diff.max():.3f})")
        self.metrics["dow_index_synthetic"] = s_dow.round(4).to_dict()
        self.metrics["dow_index_by_category"] = cat_dow.round(4).to_dict(orient="index")

        # promo uplift
        up = sd.loc[sd["promo"] == 1, "demand_eur"].mean() / sd.loc[sd["promo"] == 0, "demand_eur"].mean() - 1
        rel = abs(up / self.ref["promo_uplift"] - 1)
        self.add("temporal", "promo uplift: store total vs Kaggle",
                 _grade_upper(rel, T.promo_uplift_rel_diff_pass, T.promo_uplift_rel_diff_warn),
                 up, self.ref["promo_uplift"],
                 f"|synthetic / Kaggle - 1| <= {T.promo_uplift_rel_diff_pass:.0%}")
        cu = o.groupby(["category_id", "promo"], observed=True)["units_demand"].mean().unstack()
        cat_up = cu[1] / cu[0] - 1
        self.add("temporal", "promo uplift positive in every category",
                 "PASS" if (cat_up > 0).all() else "FAIL", cat_up.min(), 0.0, "min uplift > 0",
                 ", ".join(f"{c}: {v:+.0%}" for c, v in cat_up.items()))
        sens = CM["promo_sensitivity"].reindex(cat_up.index)
        g = cat_up.groupby(sens).mean()
        hi, me, lo = g.get("high", np.nan), g.get("medium", np.nan), g.get("low", np.nan)
        st = "PASS" if hi > me > lo else ("WARN" if hi > lo else "FAIL")
        self.add("temporal", "promo uplift ordered by promo_sensitivity (high > medium > low)",
                 st, hi - lo, 0.0, "high > medium > low",
                 f"high {hi:+.1%}, medium {me:+.1%}, low {lo:+.1%}")
        self.metrics["promo_uplift_total"] = float(up)
        self.metrics["promo_uplift_by_category"] = cat_up.round(4).to_dict()

        # December peak
        mean = sd["demand_eur"].mean()
        s_month = sd.groupby(sd["date"].dt.month)["demand_eur"].mean() / mean
        dec = s_month.get(12, np.nan)
        self.add("temporal", "December peak: store total vs Kaggle",
                 _grade_upper(abs(dec - self.ref["december_index"]),
                              T.december_index_abs_diff_pass, T.december_index_abs_diff_warn),
                 dec, self.ref["december_index"],
                 f"|Dec index diff| <= {T.december_index_abs_diff_pass}")
        cm_ = (o.groupby(["category_id", "month"], observed=True)["units_demand"].mean()
               / o.groupby("category_id", observed=True)["units_demand"].mean()).unstack()
        cat_dec = cm_.get(12, pd.Series(dtype=float))
        self.add("temporal", "December peak present in every category",
                 "PASS" if (cat_dec > 1.05).all() else "WARN", cat_dec.min(), 1.05,
                 "every category Dec index > 1.05",
                 ", ".join(f"{c}: {v:.2f}" for c, v in cat_dec.items()))
        self.metrics["month_index_synthetic"] = s_month.round(4).to_dict()
        self.metrics["month_index_by_category"] = cm_.round(4).to_dict(orient="index")

        # ACF, per category, on mean daily units per open store
        k_acf = {int(k): v for k, v in self.ref["acf_open_daily_mean"].items()}
        acfs = {}
        for cat, g in o.groupby("category_id", observed=True):
            acfs[cat] = calendar_acf(g.groupby("date")["units_demand"].mean())
        acfs["store_total"] = calendar_acf(sd.groupby("date")["demand_eur"].mean())
        kag = ", ".join(f"lag{l}={k_acf[l]:.2f}" for l in LAGS)
        tot_diff = max(abs(acfs["store_total"][l] - k_acf[l]) for l in LAGS)
        self.add("temporal", "ACF at lags 1/7/14/28: store total vs Kaggle",
                 _grade_upper(tot_diff, T.acf_abs_diff_pass, T.acf_abs_diff_warn), tot_diff, 0.0,
                 f"max |ACF diff| <= {T.acf_abs_diff_pass}",
                 "synthetic " + ", ".join(f"lag{l}={acfs['store_total'][l]:.2f}" for l in LAGS)
                 + f"; Kaggle {kag}")
        worst = max(((c, lag, abs(v[lag] - k_acf[lag])) for c, v in acfs.items()
                     if c != "store_total" for lag in LAGS), key=lambda x: x[2])
        self.add("temporal", "ACF at lags 1/7/14/28: each category vs Kaggle",
                 "PASS" if worst[2] <= T.acf_abs_diff_warn else "WARN", worst[2], 0.0,
                 f"max |ACF diff| <= {T.acf_abs_diff_warn} (WARN only)",
                 f"worst: {worst[0]} lag {worst[1]} ({acfs[worst[0]][worst[1]]:.2f} vs "
                 f"{k_acf[worst[1]]:.2f}). A category with its own seasonality may "
                 "legitimately have higher ACF than store totals")
        self.metrics["acf"] = {str(c): {str(l): round(v, 4) for l, v in d.items()}
                               for c, d in acfs.items()}
        self.metrics["acf_kaggle"] = {str(l): round(v, 4) for l, v in k_acf.items()}

        wk = sd.loc[sd["date"].dt.day_of_week < 5, "demand_eur"].mean()
        sat = sd.loc[sd["date"].dt.day_of_week == 5, "demand_eur"].mean() / wk
        kr = self.ref["saturday_weekday_ratio"]
        self.add("temporal", "weekend/weekday ratio (Sat vs Mon-Fri) vs Kaggle",
                 _grade_upper(abs(sat - kr), 0.05, 0.10), sat, kr, "|diff| <= 0.05")

        if figs is not None:
            self._fig_temporal(figs, s_dow, k_dow, cat_dow, cat_up, s_month, cm_, acfs, k_acf)

    # -- distribution -------------------------------------------------------
    def distribution(self, figs: P.FigureRegistry | None):
        o = self.open
        zero = (o["units_demand"] == 0).groupby(o["category_id"], observed=True).mean()
        self.add("distribution", "zero-inflation: zero demand on open days",
                 _grade_upper(zero.max(), T.zero_open_share_pass, T.zero_open_share_warn),
                 zero.max(), 0.0001, f"<= {T.zero_open_share_pass:.0%} per category",
                 "Kaggle has 54 open days with 0 sales (0.006%)")
        cv = o.groupby(["store", "category_id"], observed=True)["units_demand"].agg(
            lambda s: s.std() / s.mean() if s.mean() > 0 else np.nan)
        cv_cat = cv.groupby(level="category_id", observed=True).median()
        ratio = cv_cat / self.ref["store_cv_median"]
        worst = ratio.sub(1).abs().idxmax()
        self.add("distribution", "coefficient of variation vs Kaggle store CV",
                 _grade_band(ratio[worst], T.cv_ratio_pass, T.cv_ratio_warn), ratio[worst], 1.0,
                 f"synthetic CV / Kaggle CV in {T.cv_ratio_pass}",
                 f"Kaggle median store CV {self.ref['store_cv_median']:.3f}; "
                 + ", ".join(f"{c}: {v:.3f}" for c, v in cv_cat.items()))
        sk = o.groupby("category_id", observed=True)["demand_eur"].skew()
        tail = o.groupby("category_id", observed=True)["demand_eur"].agg(
            lambda s: s.quantile(.99) / s.median())
        k_tail = self.ref["p99_p50"]
        tail_ratio = tail / k_tail
        st = ("PASS" if (sk > 0).all() and tail_ratio.between(0.7, 1.5).all() else
              "WARN" if (sk > 0).all() else "FAIL")
        self.add("distribution", "right skew and heavy tail (p99/p50) like Kaggle", st,
                 tail.max(), k_tail, "skew > 0 and p99/p50 within 0.7-1.5x Kaggle",
                 f"Kaggle skew {self.ref['skewness']:.2f}; synthetic skew "
                 + ", ".join(f"{c}: {v:.2f}" for c, v in sk.items()))
        self.metrics.update({"zero_share_open": zero.round(5).to_dict(),
                             "cv_median_by_category": cv_cat.round(4).to_dict(),
                             "skew_by_category": sk.round(3).to_dict(),
                             "p99_p50_by_category": tail.round(3).to_dict()})
        if figs is not None:
            self._fig_distribution(figs, cv, cv_cat)

    # -- artifacts ----------------------------------------------------------
    def artifacts(self):
        o = self.open.sort_values(["store", "category_id", "date"])
        key = o["store"].astype(str) + "|" + o["category_id"].astype(str)
        v = o["units_demand"]
        same = (v == v.shift()) & (key == key.shift()) & (v > 0)
        block = (~same).cumsum()
        run = same.groupby(block).transform("size")
        flat = (same & (run >= T.flatline_run_days - 1)).mean()
        self.add("artifacts", f"flatlines (>= {T.flatline_run_days} identical non-zero days)",
                 _grade_upper(flat, T.flatline_share_pass, T.flatline_share_warn), flat, 0.0,
                 f"share of open rows <= {T.flatline_share_pass:.1%}")

        grp = [o["store"], o["category_id"], o["dow"]]
        med = v.groupby(grp, observed=True).transform("median")
        mad = (v - med).abs().groupby(grp, observed=True).transform("median")
        rz = (v - med) / (1.4826 * mad.replace(0, np.nan))
        spike = (rz.abs() > T.spike_robust_z).mean()
        dec = o["date"].dt.month == 12
        spike_nodec = ((rz.abs() > T.spike_robust_z) & ~dec).mean()
        self.add("artifacts", f"impossible spikes (robust z > {T.spike_robust_z:.0f})",
                 _grade_upper(spike_nodec, T.spike_share_pass, T.spike_share_warn), spike_nodec,
                 0.0, f"share of open rows outside December <= {T.spike_share_pass:.1%}",
                 f"incl. December: {spike:.3%}")

        ratio = o.groupby(key.values)["units_demand"].agg(
            lambda s: s.diff().std() / s.std() if s.std() > 0 else np.nan)
        med_ratio = float(ratio.median())
        k = self.ref["diff_std_ratio_median"]
        self.add("artifacts", "not unnaturally smooth (diff-std / level-std)",
                 "PASS" if med_ratio >= T.smooth_ratio_min_pass * k else "FAIL",
                 med_ratio, k, f">= {T.smooth_ratio_min_pass:.0%} of Kaggle ratio",
                 "a smooth fake series has a ratio far below Kaggle's")
        const = (o.groupby(key.values)["units_demand"].std() == 0).sum()
        self.add("artifacts", "constant store x category series", "PASS" if const == 0 else "FAIL",
                 const, 0, "no series without variation")
        self.metrics.update({"flatline_share": flat, "spike_share_excl_dec": spike_nodec,
                             "diff_std_ratio_median": med_ratio})

    # -- category -----------------------------------------------------------
    def _shares(self) -> pd.DataFrame:
        o = self.open[self.open["demand_eur"] > 0]
        tot = o.groupby(["store", "date"])["demand_eur"].transform("sum")
        return o.assign(share=o["demand_eur"] / tot)

    def category(self, figs: P.FigureRegistry | None):
        s = self._shares()
        mean_share = s.groupby("category_id", observed=True)["share"].mean()
        diff = (mean_share - CM["sales_share"]).abs()
        self.add("category", "mean category shares match the table",
                 _grade_upper(diff.max(), T.share_abs_diff_pass, T.share_abs_diff_warn),
                 diff.max(), 0.0, f"max |share - table| <= {T.share_abs_diff_pass}",
                 ", ".join(f"{c}: {v:.3f}" for c, v in mean_share.items()))
        monthly = s.groupby([s["date"].dt.to_period("M"), "category_id"], observed=True
                            )["share"].mean().unstack()
        std = monthly.std()
        self.add("category", "category shares stable month to month",
                 _grade_upper(std.max(), T.monthly_share_std_pass, T.monthly_share_std_warn),
                 std.max(), 0.0, f"max std of monthly share <= {T.monthly_share_std_pass}",
                 f"most variable: {std.idxmax()} ({std.max():.4f})")
        summer = s[s["month"].isin([6, 7, 8])].groupby("category_id", observed=True)["share"].mean()
        winter = s[s["month"].isin([12, 1, 2])].groupby("category_id", observed=True)["share"].mean()
        sw = summer - winter
        checks = {
            "skin_care_cosmetics summer > winter": sw.get("skin_care_cosmetics", np.nan) > 0,
            "health_vitamins winter > summer": sw.get("health_vitamins", np.nan) < 0,
            "baby_care stable (|diff| < 0.01)": abs(sw.get("baby_care", np.nan)) < 0.01,
        }
        n_ok = sum(bool(v) for v in checks.values())
        self.add("category", "seasonal share direction (skin care summer, vitamins winter)",
                 "PASS" if n_ok == 3 else ("WARN" if n_ok == 2 else "FAIL"), n_ok, 3,
                 "all 3 rules hold", "; ".join(f"{k}: {'yes' if v else 'NO'}"
                                               for k, v in checks.items()))
        self.metrics.update({"mean_share": mean_share.round(4).to_dict(),
                             "monthly_share_std": std.round(5).to_dict(),
                             "summer_minus_winter_share": sw.round(4).to_dict()})
        if figs is not None:
            self._fig_shares(figs, monthly, mean_share)
        return s

    # -- weather ------------------------------------------------------------
    def weather_checks(self, figs: P.FigureRegistry | None, shares: pd.DataFrame):
        if "temp_c" not in shares.columns or shares["temp_c"].isna().all():
            self.add("weather", "weather columns available", "WARN", None, None,
                     "temp_c needed", "no weather data - weather checks skipped")
            return
        s = shares.dropna(subset=["temp_c"])
        # remove store x month level so we test weather, not just the season
        grp = [s["store"], s["date"].dt.to_period("M"), s["category_id"]]
        s = s.assign(share_dev=s["share"] - s.groupby(grp, observed=True)["share"].transform("mean"),
                     temp_dev=s["temp_c"] - s.groupby(grp, observed=True)["temp_c"].transform("mean"))
        res = {}
        for cat, g in s.groupby("category_id", observed=True):
            res[cat] = {"corr_temp": g["share"].corr(g["temp_c"]),
                        "corr_temp_within_month": g["share_dev"].corr(g["temp_dev"]),
                        "rainy_minus_dry": g.loc[g["is_rainy"] == 1, "share"].mean()
                        - g.loc[g["is_rainy"] == 0, "share"].mean()}
        r = pd.DataFrame(res).T
        sk, vit = r.loc["skin_care_cosmetics"], r.loc["health_vitamins"]
        m = T.weather_corr_min_pass

        def grade_pos(x):
            return "PASS" if x >= m else ("WARN" if x > 0 else "FAIL")

        self.add("weather", "skin care share rises with temperature", grade_pos(sk["corr_temp"]),
                 sk["corr_temp"], m, f"corr(share, temp) >= {m}",
                 f"within-month corr {sk['corr_temp_within_month']:.3f}")
        self.add("weather", "skin care reacts to daily heat (within month)",
                 grade_pos(sk["corr_temp_within_month"] * 2), sk["corr_temp_within_month"],
                 m / 2, f"within-month corr >= {m / 2}",
                 "separates the weather effect from normal seasonality")
        self.add("weather", "health & vitamins share rises with cold",
                 grade_pos(-vit["corr_temp"]), vit["corr_temp"], -m, f"corr(share, temp) <= -{m}",
                 f"within-month corr {vit['corr_temp_within_month']:.3f}")
        self.add("weather", "health & vitamins share higher on rainy days",
                 "PASS" if vit["rainy_minus_dry"] > 0 else "WARN", vit["rainy_minus_dry"], 0.0,
                 "rainy share - dry share > 0")
        low = [c for c in C.CATEGORIES if CM.loc[c, "weather_sensitivity"] == "low"]
        mx = r.loc[low, "corr_temp_within_month"].abs().max()
        self.add("weather", "low-sensitivity categories barely react to weather",
                 "PASS" if mx < 0.2 else "WARN", mx, 0.2, "|within-month corr| < 0.2",
                 ", ".join(low))
        if self.weather is not None:
            w = self.weather
            lo, hi = T.temp_range
            out = ((w["temp_c"] < lo) | (w["temp_c"] > hi)).mean()
            self.add("weather", "temperature realistic for Germany",
                     "PASS" if out < 0.001 else ("WARN" if out < 0.01 else "FAIL"), out, 0.0,
                     f"share outside [{lo}, {hi}] °C < 0.1%",
                     f"range {w['temp_c'].min():.1f} .. {w['temp_c'].max():.1f} °C")
            cover = len(w.drop_duplicates(["state", "date"]))
            exp = C.N_STATES * C.N_DAYS
            self.add("weather", "weather covers 12 states x 942 days",
                     "PASS" if cover == exp else "FAIL", cover, exp, "no gaps")
            rain_m = w.groupby(w["date"].dt.month)["is_rainy"].mean()
            autumn = rain_m.loc[[9, 10, 11]].mean() - rain_m.loc[[4, 5, 6]].mean()
            self.add("weather", "more rainy days in autumn than spring",
                     "PASS" if autumn > 0 else "WARN", autumn, 0.0, "autumn - spring > 0")
        self.metrics["weather"] = r.round(4).to_dict(orient="index")
        if figs is not None:
            self._fig_weather(figs, s)

    # -- inventory ----------------------------------------------------------
    def inventory(self, figs: P.FigureRegistry | None):
        o = self.open
        if "is_stockout" not in o.columns:
            self.add("inventory", "inventory columns available", "WARN", None, None,
                     "is_stockout needed", "no inventory data - stockout checks skipped")
            return
        o = o[o["units_demand"] > 0]
        rate = o.groupby("category_id", observed=True)["is_stockout"].mean()
        for cat, r in rate.items():
            self.add("inventory", f"stockout rate {cat}",
                     _grade_band(r, T.stockout_pass, T.stockout_warn), r, 0.05,
                     f"{T.stockout_pass[0]:.0%}-{T.stockout_pass[1]:.0%} of open days")
        lost = 1 - o["units_sold"].sum() / o["units_demand"].sum()
        self.add("inventory", "lost sales share (units)", _grade_band(lost, (0.002, 0.05),
                 (0.0005, 0.10)), lost, 0.02, "0.2%-5% of demand lost to stockouts")
        if "stock_end" in o.columns:
            neg = (self.df[["stock_start", "stock_end"]] < 0).any(axis=1).mean()
            self.add("inventory", "stock never negative", "PASS" if neg == 0 else "FAIL", neg, 0,
                     "share of rows with negative stock = 0")
            cover = (o["stock_start"] / o.groupby(["store", "category_id"], observed=True)
                     ["units_demand"].transform("mean")).median()
            self.add("inventory", "median stock cover (days of demand)",
                     _grade_band(cover, (3, 30), (1, 60)), cover, 14,
                     "3-30 days (rule targets lead time + 7 days + safety stock)")
            self.metrics["median_stock_cover_days"] = float(cover)
        self.metrics["stockout_rate"] = rate.round(4).to_dict()
        self.metrics["lost_sales_share"] = float(lost)
        if figs is not None:
            self._fig_stockout(figs, rate)

    # -- price / discount ---------------------------------------------------
    def price(self, figs: P.FigureRegistry | None):
        o = self.open
        if "discount_pct" not in o.columns:
            return
        p = o[o["promo"] == 1].dropna(subset=["discount_pct"])
        sens = p["category_id"].map(CM["promo_sensitivity"]).astype(str)
        lo = sens.map(lambda s: C.DISCOUNT_RANGES[s][0])
        hi = sens.map(lambda s: C.DISCOUNT_RANGES[s][1])
        out = ((p["discount_pct"] < lo - 1e-9) | (p["discount_pct"] > hi + 1e-9)).mean()
        self.add("price", "discount_pct within the range of its promo_sensitivity",
                 "PASS" if out == 0 else ("WARN" if out < 0.01 else "FAIL"), out, 0.0,
                 "high 20-30%, medium 10-20%, low 5-10%")
        np_ = (o.loc[o["promo"] == 0, "discount_pct"].fillna(0) > 0).mean()
        self.add("price", "no discount on non-promo days", "PASS" if np_ == 0 else "FAIL",
                 np_, 0.0, "share = 0")
        # arc elasticity: %change units / %change price
        base = o[o["promo"] == 0].groupby(["store", "category_id", "dow"], observed=True
                                          )["units_demand"].mean().rename("base")
        pp = p.join(base, on=["store", "category_id", "dow"]).dropna(subset=["base"])
        pp = pp[pp["base"] > 0]
        pp["uplift"] = pp["units_demand"] / pp["base"] - 1
        el = {}
        corr = {}
        for cat, g in pp.groupby("category_id", observed=True):
            el[cat] = g["uplift"].mean() / -(g["discount_pct"].mean() / 100)
            corr[cat] = g["uplift"].corr(g["discount_pct"])
        el, corr = pd.Series(el), pd.Series(corr)
        st = "PASS" if (el < 0).all() and el.between(-6, -0.5).all() else (
            "WARN" if (el < 0).all() else "FAIL")
        self.add("price", "negative price elasticity in every category", st, el.max(), -2.0,
                 "elasticity < 0 (typical FMCG promo elasticity -0.5 to -6)",
                 ", ".join(f"{c}: {v:.2f}" for c, v in el.items()))
        self.add("price", "deeper discount -> more units (within promo days)",
                 "PASS" if (corr > 0.05).all() else "WARN", corr.min(), 0.05,
                 "corr(discount_pct, uplift) > 0.05 in every category",
                 "WARN means discount depth is random and does not drive demand")
        self.metrics["discount_elasticity"] = el.round(3).to_dict()
        self.metrics["discount_uplift_corr"] = corr.round(4).to_dict()
        if figs is not None:
            self._fig_discount(figs, pp)

    def run(self, figs: P.FigureRegistry | None = None) -> list[CheckResult]:
        for name, fn in [("consistency", lambda: self.consistency()),
                         ("temporal", lambda: self.temporal(figs)),
                         ("distribution", lambda: self.distribution(figs)),
                         ("artifacts", lambda: self.artifacts()),
                         ("category", lambda: self.weather_checks(figs, self.category(figs))),
                         ("inventory", lambda: self.inventory(figs)),
                         ("price", lambda: self.price(figs))]:
            log.info("Realism [%s]: %s", self.dataset, name)
            try:
                fn()
            except Exception as exc:  # one broken group must not hide the others
                log.exception("Realism group %s failed", name)
                self.add(name, f"{name} checks ran", "FAIL", None, None, "no exception",
                         f"{type(exc).__name__}: {exc}")
        if figs is not None:
            self._fig_scorecard(figs)
        return self.results

    # ======================================================================
    # Figures
    # ======================================================================
    def _save(self, figs, fig, name, caption):
        figs.save(fig, f"realism_{name}", "Q5", caption, watermark=True)

    def _fig_temporal(self, figs, s_dow, k_dow, cat_dow, cat_up, s_month, cm_, acfs, k_acf):
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
        x = np.arange(7)
        axes[0].plot(x, k_dow.values, color=P.INK, lw=3, marker="s", label="Kaggle", zorder=5)
        for cat in C.CATEGORIES:
            if cat in cat_dow.index:
                axes[0].plot(x, cat_dow.loc[cat].reindex(range(7)).values, lw=1.2, marker="o",
                             ms=3, color=P.CATEGORY_COLORS[cat], label=P.SHORT[cat])
        axes[0].set_xticks(x, DOW)
        axes[0].set(title="Weekly shape: categories vs Kaggle", ylabel="Index (1 = average)")
        axes[0].legend(fontsize=7.5, ncols=2, loc="lower left")
        cats = [c for c in C.CATEGORIES if c in cat_up.index]
        bars = axes[1].bar(range(len(cats)), cat_up[cats].values, 0.6,
                           color=[P.CATEGORY_COLORS[c] for c in cats])
        P.bar_labels(axes[1], bars, "{:.0%}")
        axes[1].axhline(self.ref["promo_uplift"], color=P.INK, ls="--", lw=1)
        axes[1].annotate(f"Kaggle {self.ref['promo_uplift']:+.0%}",
                         (len(cats) - 0.5, self.ref["promo_uplift"]), ha="right",
                         xytext=(0, 4), textcoords="offset points", fontsize=9)
        axes[1].set_xticks(range(len(cats)), [P.SHORT[c] for c in cats], fontsize=8)
        axes[1].set(title="Promo uplift by category (units)", ylabel="Uplift")
        P.pct_formatter(axes[1])
        self._save(figs, fig, "weekly_shape_and_promo",
                   "Synthetic categories keep the Kaggle weekly shape; promo uplift by category.")

        fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
        k_m = pd.Series(self.ref.get("month_index", {})).astype(float)
        m = np.arange(1, 13)
        if len(k_m):
            axes[0].plot(m, k_m.reindex(m).values, color=P.INK, lw=3, marker="s",
                         label="Kaggle", zorder=5)
        else:
            axes[0].axhline(self.ref["december_index"], color=P.SERIES[0], ls=":",
                            label="Kaggle Dec index")
        for cat in C.CATEGORIES:
            if cat in cm_.index:
                axes[0].plot(m, cm_.loc[cat].reindex(m).values, lw=1.2, marker="o", ms=3,
                             color=P.CATEGORY_COLORS[cat], label=P.SHORT[cat])
        axes[0].set_xticks(m, ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
        axes[0].set(title="Monthly index and December peak", ylabel="Index (1 = average)")
        axes[0].legend(fontsize=7.5, ncols=2, loc="upper center")
        xl = np.array(LAGS)
        axes[1].plot(xl, [k_acf[l] for l in LAGS], color=P.INK, lw=2.5, marker="s",
                     label="Kaggle")
        for cat in C.CATEGORIES:
            if cat in acfs:
                axes[1].plot(xl, [acfs[cat][l] for l in LAGS], lw=1.2, marker="o", ms=4,
                             color=P.CATEGORY_COLORS[cat], label=P.SHORT[cat])
        axes[1].set_xticks(xl)
        axes[1].set(title="Autocorrelation at lags 1/7/14/28", xlabel="Lag (days)", ylabel="ACF")
        axes[1].legend(fontsize=7.5, ncols=2)
        self._save(figs, fig, "december_peak_and_acf",
                   "December peak and ACF of synthetic categories next to Kaggle.")

    def _fig_distribution(self, figs, cv, cv_cat):
        o = self.open
        k = self.ref.get("store_day_sales")
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
        bins = np.linspace(0, 3, 61)
        if k is not None:
            ko = k[(k["open"] == 1) & (k["sales"] > 0)]
            kn = ko["sales"] / ko.groupby("store")["sales"].transform("mean")
            axes[0].hist(kn, bins=bins, density=True, color=P.SERIES[0], alpha=0.25,
                         label="Kaggle store sales")
        for cat in C.CATEGORIES:
            g = o[(o["category_id"] == cat)]
            n = g["units_demand"] / g.groupby("store")["units_demand"].transform("mean")
            h, e = np.histogram(n.dropna(), bins=bins, density=True)
            axes[0].plot((e[1:] + e[:-1]) / 2, h, lw=1.2, color=P.CATEGORY_COLORS[cat],
                         label=P.SHORT[cat])
        axes[0].set(title="Demand relative to its own store mean (open days)",
                    xlabel="Demand / store mean", ylabel="Density")
        axes[0].legend(fontsize=7.5)
        cats = [c for c in C.CATEGORIES if c in cv_cat.index]
        bars = axes[1].bar(range(len(cats)), cv_cat[cats].values, 0.6,
                           color=[P.CATEGORY_COLORS[c] for c in cats])
        P.bar_labels(axes[1], bars, "{:.2f}")
        axes[1].axhline(self.ref["store_cv_median"], color=P.INK, ls="--", lw=1)
        axes[1].annotate(f"Kaggle {self.ref['store_cv_median']:.2f}",
                         (len(cats) - 0.5, self.ref["store_cv_median"]), ha="right",
                         xytext=(0, 4), textcoords="offset points", fontsize=9)
        axes[1].set_xticks(range(len(cats)), [P.SHORT[c] for c in cats], fontsize=8)
        axes[1].set(title="Median CV per store x category", ylabel="CV")
        self._save(figs, fig, "distribution_and_cv",
                   "Synthetic demand has a similar shape to Kaggle sales; CV per category.")

    def _fig_shares(self, figs, monthly, mean_share):
        fig, ax = plt.subplots(figsize=(12, 4.5))
        x = monthly.index.to_timestamp()
        for cat in C.CATEGORIES:
            if cat in monthly.columns:
                c = P.CATEGORY_COLORS[cat]
                ax.plot(x, monthly[cat].values, color=c, lw=1.8)
                ax.axhline(CM.loc[cat, "sales_share"], color=c, lw=0.8, ls=":")
                ax.annotate(P.SHORT[cat], (x[-1], monthly[cat].iloc[-1]), xytext=(5, 0),
                            textcoords="offset points", fontsize=8, color=P.INK_2, va="center")
        ax.set(title="Monthly category share of store sales (dotted = target table)",
               ylabel="Share of store sales")
        P.pct_formatter(ax)
        ax.set_xlim(x[0], x[-1] + pd.Timedelta(days=150))
        self._save(figs, fig, "category_shares_over_time",
                   "Category shares stay close to the table; skin care peaks in summer, "
                   "vitamins in winter.")

    def _fig_weather(self, figs, s):
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), layout="constrained")
        bins = np.arange(-10, 36, 3)
        for ax, cat in zip(axes[:2], ["skin_care_cosmetics", "health_vitamins"]):
            g = s[s["category_id"] == cat]
            b = pd.cut(g["temp_c"], bins)
            m = g.groupby(b, observed=True)["share"].agg(["mean", "size"])
            m = m[m["size"] >= 30]
            mids = [iv.mid for iv in m.index]
            ax.plot(mids, m["mean"], marker="o", color=P.CATEGORY_COLORS[cat])
            ax.axhline(CM.loc[cat, "sales_share"], color=P.MUTED, ls=":", lw=1)
            ax.set(title=f"{P.SHORT[cat].capitalize()} share vs temperature",
                   xlabel="Temperature (°C)",
                   ylabel="Share of store sales")
            P.pct_formatter(ax, decimals=1)
        rain = s.groupby(["category_id", "is_rainy"], observed=True)["share"].mean().unstack()
        diff = (rain[1] - rain[0]) * 100
        cats = [c for c in C.CATEGORIES if c in diff.index]
        bars = axes[2].bar(range(len(cats)), diff[cats].values, 0.6,
                           color=[P.CATEGORY_COLORS[c] for c in cats])
        P.bar_labels(axes[2], bars, "{:+.2f}")
        axes[2].axhline(0, color=P.INK_2, lw=0.8)
        axes[2].set_xticks(range(len(cats)), [P.SHORT[c] for c in cats], fontsize=8,
                           rotation=20)
        axes[2].set(title="Rainy minus dry day share", ylabel="Percentage points")
        self._save(figs, fig, "weather_effect",
                   "Skin care share rises with heat; vitamins rise with cold and rain.")

    def _fig_stockout(self, figs, rate):
        fig, ax = plt.subplots(figsize=(10, 4))
        cats = [c for c in C.CATEGORIES if c in rate.index]
        ax.axhspan(*T.stockout_pass, color=P.STATUS["PASS"], alpha=0.1, lw=0)
        ax.annotate("target band 2-8%", (len(cats) - 0.5, T.stockout_pass[1]), ha="right",
                    va="bottom", fontsize=8.5, color=P.INK_2)
        bars = ax.bar(range(len(cats)), rate[cats].values, 0.6,
                      color=[P.CATEGORY_COLORS[c] for c in cats])
        P.bar_labels(ax, bars, "{:.1%}")
        ax.set_xticks(range(len(cats)), [P.SHORT[c] for c in cats], fontsize=8)
        ax.set(title="Stockout rate per category (open days with demand)",
               ylabel="Share of days with stockout")
        P.pct_formatter(ax)
        self._save(figs, fig, "stockout_rate", "Stockout rate per category vs the 2-8% band.")

    def _fig_discount(self, figs, pp):
        fig, ax = plt.subplots(figsize=(10, 4.2))
        for cat in C.CATEGORIES:
            g = pp[pp["category_id"] == cat]
            if g.empty:
                continue
            b = g.groupby(g["discount_pct"].round(0))["uplift"].mean()
            ax.plot(b.index, b.values, marker="o", ms=3, lw=1.2, color=P.CATEGORY_COLORS[cat],
                    label=P.SHORT[cat])
        ax.axhline(0, color=P.INK_2, lw=0.8)
        ax.set(title="Units uplift vs discount depth (promo days)", xlabel="discount_pct (%)",
               ylabel="Uplift vs same store/weekday base")
        P.pct_formatter(ax)
        ax.legend(fontsize=7.5, ncols=2)
        self._save(figs, fig, "discount_elasticity",
                   "Flat lines inside a category mean discount depth does not drive demand.")

    def _fig_scorecard(self, figs):
        res = self.results
        fig, ax = plt.subplots(figsize=(12, 0.3 * len(res) + 1.2))
        ax.set_axis_off()
        for i, r in enumerate(res):
            y = len(res) - i
            ax.add_patch(plt.Rectangle((0, y - 0.4), 0.07, 0.8, color=P.STATUS[r.status]))
            ax.text(0.035, y, r.status, ha="center", va="center", fontsize=7.5,
                    color=P.INK if r.status == "WARN" else "white", weight="bold")
            ax.text(0.085, y, f"[{r.group}] {r.check}", va="center", fontsize=8.5, color=P.INK)
            v = r.value
            vs = f"{v:.3f}" if isinstance(v, (float, np.floating)) else str(v)
            ax.text(1.0, y, vs, va="center", ha="right", fontsize=8.5, color=P.INK_2)
        ax.set_xlim(0, 1)
        ax.set_ylim(0.3, len(res) + 0.7)
        counts = pd.Series([r.status for r in res]).value_counts()
        ax.set_title(f"Realism scorecard - {self.dataset}: "
                     + ", ".join(f"{counts.get(s, 0)} {s}" for s in ("PASS", "WARN", "FAIL")))
        self._save(figs, fig, "scorecard", "One line per realism check with its grade.")


def results_frame(results: list[CheckResult]) -> pd.DataFrame:
    return pd.DataFrame([r.to_dict() for r in results])
