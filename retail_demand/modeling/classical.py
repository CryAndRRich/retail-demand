"""Author: Tran Mai Duong"""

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
    stores = pd.read_parquet(PROCESSED / "rossmann_clean.parquet", columns=["store", "days_missing"])
    return np.sort(stores.loc[stores["days_missing"] == 0, "store"].unique())


def build_series(stores: np.ndarray) -> dict:
    cols = ["store", "date", "category_id", "open", "promo", "units_demand"]
    sales = pd.read_parquet(PROCESSED / "sales_clean.parquet", columns=cols)
    sales = sales[sales["store"].isin(stores)]
    holidays = pd.read_parquet(PROCESSED / "rossmann_clean.parquet", columns=["store", "date", "state_holiday"])
    sales = sales.merge(holidays, on=["store", "date"], how="left")
    sales["holiday"] = (sales["state_holiday"].astype(str) != "0").astype(int)
    sales["category_id"] = sales["category_id"].astype(str)

    series = {}
    for category, group in sales.groupby("category_id"):
        daily = group.groupby("date").agg(y=("units_demand", "sum"), promo=("promo", "mean"),
                                          open=("open", "mean"), holiday=("holiday", "mean"))
        series[("total", category)] = daily.asfreq("D")
    rng = np.random.default_rng(SEED)
    for category in CATEGORIES:
        for store in rng.choice(stores, SAMPLE_PER_CATEGORY, replace=False):
            group = sales[(sales["store"] == store) & (sales["category_id"] == category)].set_index("date")
            series[(int(store), category)] = group[["units_demand", *EXOG]].rename(
                columns={"units_demand": "y"}).astype(float).asfreq("D")
    return series


def fit_forecast(series: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    train = series.loc[origin - pd.Timedelta(days=TRAIN_DAYS - 1):origin]
    future = series.loc[origin + pd.Timedelta(days=1):origin + pd.Timedelta(days=HORIZON)]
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
    for model in ("ets", "sarimax"):
        out[model] = np.where(out["open"] > 0, np.clip(out[model], 0, None), 0)
    return out


def lgbm_for(series_key, stores: np.ndarray, pred: pd.DataFrame) -> pd.DataFrame:
    store, category = series_key
    rows = pred[pred["category_id"].astype(str) == category]
    rows = rows[rows["store"].isin(stores)] if store == "total" else rows[rows["store"] == store]
    return rows.groupby(["origin", "date"])[["lgbm", "rule_28d"]].sum().reset_index()


def main() -> None:
    stores = complete_stores()
    pred = pd.read_parquet(TABLES / "backtest_predictions.parquet")
    series = build_series(stores)
    rows = []
    for number, (key, frame) in enumerate(series.items()):
        print(f"series {number + 1}/{len(series)}: {key}", flush=True)
        ref = lgbm_for(key, stores, pred)
        for origin in ORIGINS:
            out = fit_forecast(frame, origin)
            out = out.merge(ref[ref["origin"] == origin].drop(columns="origin"), on="date",
                            how="left")
            out["series"] = "category total" if key[0] == "total" else "store x category"
            out["category_id"] = key[1]
            out["store"] = key[0]
            out["origin"] = origin
            rows.append(out)
    result = pd.concat(rows, ignore_index=True)
    result = result[result["open"] > 0].fillna({"lgbm": 0, "rule_28d": 0})
    result.drop(columns="store").to_csv(TABLES / "classical_predictions.csv", index=False)

    models = ["rule_28d", "ets", "sarimax", "lgbm"]
    table = score_table(result, models, by="series")
    table.to_csv(TABLES / "classical_vs_lgbm.csv", index=False)
    print(table.to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=False)
    names = {"rule_28d": "Current rule", "ets": "ETS", "sarimax": "SARIMAX", "lgbm": "LightGBM"}
    for ax, (name, group) in zip(axes, table.groupby("series")):
        ax.bar([names[model] for model in group["model"]], group["wape"],
               color=[GREY, "#f4a261", "#8d6e63", MAIN])
        for index, value in enumerate(group["wape"]):
            ax.text(index, value, f"{value:.1f}", ha="center", va="bottom", fontsize=8)
        ax.set(title=name, ylabel="WAPE (%)")
    fig.suptitle("Classical models vs LightGBM (8 backtest folds)")
    save(fig, "modeling_05_classical_vs_lgbm")


if __name__ == "__main__":
    main()
