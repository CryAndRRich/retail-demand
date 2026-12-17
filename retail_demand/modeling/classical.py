# Owner: Duong
import warnings

import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

from retail_demand.config import CATEGORIES, HORIZON, ORIGINS, PROCESSED, SEED, TABLES
from retail_demand.plots import GREY, MAIN, plt, save
from retail_demand.modeling.metrics import score_table

TRAIN_DAYS = 730
SAMPLE_PER_CATEGORY = 5
EXOG = ["promo", "open", "holiday"]


def complete_stores() -> np.ndarray:
    k = pd.read_parquet(PROCESSED / "rossmann_clean.parquet", columns=["store", "days_missing"])
    return np.sort(k.loc[k["days_missing"] == 0, "store"].unique())


def build_series(stores: np.ndarray) -> dict:
    cols = ["store", "date", "category_id", "open", "promo", "units_demand"]
    s = pd.read_parquet(PROCESSED / "sales_clean.parquet", columns=cols)
    s = s[s["store"].isin(stores)]
    k = pd.read_parquet(PROCESSED / "rossmann_clean.parquet", columns=["store", "date", "state_holiday"])
    s = s.merge(k, on=["store", "date"], how="left")
    s["holiday"] = (s["state_holiday"].astype(str) != "0").astype(int)
    s["category_id"] = s["category_id"].astype(str)

    series = {}
    for cat, g in s.groupby("category_id"):
        d = g.groupby("date").agg(y=("units_demand", "sum"), promo=("promo", "mean"),
                                  open=("open", "mean"), holiday=("holiday", "mean"))
        series[("total", cat)] = d.asfreq("D")
    rng = np.random.default_rng(SEED)
    for cat in CATEGORIES:
        for store in rng.choice(stores, SAMPLE_PER_CATEGORY, replace=False):
            g = s[(s["store"] == store) & (s["category_id"] == cat)].set_index("date")
            series[(int(store), cat)] = g[["units_demand", *EXOG]].rename(
                columns={"units_demand": "y"}).astype(float).asfreq("D")
    return series


def fit_forecast(d: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    train = d.loc[origin - pd.Timedelta(days=TRAIN_DAYS - 1):origin]
    future = d.loc[origin + pd.Timedelta(days=1):origin + pd.Timedelta(days=HORIZON)]
    out = pd.DataFrame({"date": future.index, "y": future["y"].to_numpy(),
                        "open": future["open"].to_numpy()})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", UserWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        ets = ExponentialSmoothing(train["y"], trend="add", damped_trend=True, seasonal="add",
                                   seasonal_periods=7).fit()
        out["ets"] = ets.forecast(HORIZON).to_numpy()
        exog = train[EXOG]
        keep = exog.columns[exog.std() > 0]
        sarima = SARIMAX(train["y"], exog=exog[keep], order=(1, 0, 1),
                         seasonal_order=(1, 1, 1, 7)).fit(disp=False, maxiter=100)
        out["sarimax"] = sarima.forecast(HORIZON, exog=future[keep]).to_numpy()
    for m in ("ets", "sarimax"):
        out[m] = np.where(out["open"] > 0, np.clip(out[m], 0, None), 0)
    return out


def lgbm_for(series_key, stores: np.ndarray, pred: pd.DataFrame) -> pd.DataFrame:
    store, cat = series_key
    p = pred[pred["category_id"].astype(str) == cat]
    p = p[p["store"].isin(stores)] if store == "total" else p[p["store"] == store]
    return p.groupby(["origin", "date"])[["lgbm", "rule_28d"]].sum().reset_index()


def main() -> None:
    stores = complete_stores()
    pred = pd.read_parquet(TABLES / "backtest_predictions.parquet")
    series = build_series(stores)
    rows = []
    for n, (key, d) in enumerate(series.items()):
        print(f"series {n + 1}/{len(series)}: {key}", flush=True)
        ref = lgbm_for(key, stores, pred)
        for origin in ORIGINS:
            out = fit_forecast(d, origin)
            out = out.merge(ref[ref["origin"] == origin].drop(columns="origin"), on="date",
                            how="left")
            out["series"] = "category total" if key[0] == "total" else "store x category"
            out["category_id"] = key[1]
            out["store"] = key[0]
            out["origin"] = origin
            rows.append(out)
    res = pd.concat(rows, ignore_index=True)
    res = res[res["open"] > 0].fillna({"lgbm": 0, "rule_28d": 0})
    res.drop(columns="store").to_csv(TABLES / "classical_predictions.csv", index=False)

    models = ["rule_28d", "ets", "sarimax", "lgbm"]
    table = score_table(res, models, by="series")
    table.to_csv(TABLES / "classical_vs_lgbm.csv", index=False)
    print(table.to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=False)
    names = {"rule_28d": "Current rule", "ets": "ETS", "sarimax": "SARIMAX", "lgbm": "LightGBM"}
    for ax, (name, g) in zip(axes, table.groupby("series")):
        ax.bar([names[m] for m in g["model"]], g["wape"],
               color=[GREY, "#f4a261", "#8d6e63", MAIN])
        for i, v in enumerate(g["wape"]):
            ax.text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
        ax.set(title=name, ylabel="WAPE (%)")
    fig.suptitle("Classical models vs LightGBM (8 backtest folds)")
    save(fig, "modeling_05_classical_vs_lgbm")


if __name__ == "__main__":
    main()
