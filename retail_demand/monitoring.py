"""Author: Tran Nam Hai"""

import json
import warnings

import numpy as np
import pandas as pd

from retail_demand.config import (DEV_END, FIGURES, MONITORING_REPORTS, PROCESSED, PROD_START, SEED,
                                  TABLES, WAPE_FACTOR)
from retail_demand.plots import ACCENT, CATEGORY_COLORS, GOOD, GREY, MAIN, plt, save
from retail_demand.features import assemble, load_history, weather_normals
from retail_demand.modeling import lgbm
from retail_demand.modeling.metrics import scores
from retail_demand.modeling.predict import load_model

BIAS_LIMIT = 10.0
DRIFT_SHARE = 0.5
SCHEDULE_WEEKS = 4
DRIFT_FEATURES = ["lag_14", "lag_28", "roll_mean_28", "roll_mean_91", "dow_mean_8w",
                  "promo", "discount_pct", "promo_ratio_91"]
SHOCK = {"category": "food_drinks", "start": "2015-06-15", "factor": 0.75}
SAMPLE_ROWS = 20000


def week_of(dates: pd.Series) -> pd.Series:
    return (dates - pd.Timestamp(PROD_START)).dt.days // 7 + 1


def weekly_metrics(df: pd.DataFrame, by=None) -> pd.DataFrame:
    keys = ["week"] + ([by] if by else [])
    rows = []
    for key, group in df.groupby(keys, observed=True):
        key = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip(keys, key)), **scores(group["actual"], group["forecast"])})
    return pd.DataFrame(rows).round(3)


def check_triggers(by_cat: pd.DataFrame, reference: pd.Series, drift: dict) -> pd.DataFrame:
    rows = []
    for category, group in by_cat.groupby("category_id", observed=True):
        group = group.sort_values("week").reset_index(drop=True)
        for index, row in group.iterrows():
            last2 = group.iloc[max(0, index - 1):index + 1]
            wape2 = (last2["wape"] * last2["n"]).sum() / last2["n"].sum()
            accuracy_fired = index >= 1 and wape2 > WAPE_FACTOR * reference[category]
            bias_fired = index >= 1 and (last2["bias"].abs() > BIAS_LIMIT).all()
            drift_fired = drift.get(int(row["week"]), 0) > DRIFT_SHARE
            scheduled = int(row["week"]) % SCHEDULE_WEEKS == 0
            rows.append({"week": int(row["week"]), "category_id": category,
                         "wape_2w": round(wape2, 2), "limit": round(WAPE_FACTOR * reference[category], 2),
                         "bias": row["bias"], "T1_accuracy": accuracy_fired, "T2_bias": bias_fired,
                         "T3_drift": drift_fired, "T4_schedule": scheduled, "retrain": accuracy_fired or bias_fired})
    return pd.DataFrame(rows)


def evidently_week(reference: pd.DataFrame, current: pd.DataFrame, name: str,
                   html: bool = True) -> float:
    from evidently import DataDefinition, Dataset, Regression, Report
    from evidently.metrics import DriftedColumnsCount, MAE
    from evidently.presets import DataDriftPreset, RegressionPreset
    from evidently.tests import lt, lte

    cols = DRIFT_FEATURES + ["actual", "forecast"]
    ref = reference[cols].sample(min(SAMPLE_ROWS, len(reference)), random_state=SEED)
    recent = current[cols].sample(min(SAMPLE_ROWS, len(current)), random_state=SEED)
    definition = DataDefinition(regression=[Regression(target="actual", prediction="forecast")],
                                numerical_columns=cols)
    ref_mae = np.mean(np.abs(ref["actual"] - ref["forecast"]))
    report = Report([
        DataDriftPreset(columns=DRIFT_FEATURES),
        DriftedColumnsCount(columns=DRIFT_FEATURES, drift_share=DRIFT_SHARE,
                            tests=[lt(DRIFT_SHARE)]),
        RegressionPreset(),
        MAE(mean_tests=[lte(WAPE_FACTOR * ref_mae)]),
    ])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        snap = report.run(Dataset.from_pandas(recent, data_definition=definition),
                          Dataset.from_pandas(ref, data_definition=definition))
    MONITORING_REPORTS.mkdir(parents=True, exist_ok=True)
    if html:
        snap.save_html(str(MONITORING_REPORTS / f"{name}.html"))
    result = snap.dict()
    tests = [{"test": test["name"], "status": str(test["status"].value)} for test in result["tests"]
             if test["name"].startswith(("Count of Drifted", "Mean Absolute Error"))]
    drift_scores = {metric["config"]["column"]: round(float(metric["value"]), 3) for metric in result["metrics"]
                    if metric["metric_name"].startswith("ValueDrift")}
    (MONITORING_REPORTS / f"{name}_tests.json").write_text(json.dumps({"tests": tests, "drift_score": drift_scores},
                                                           indent=2))
    share = [metric["value"]["share"] for metric in result["metrics"]
             if metric["metric_name"].startswith("DriftedColumnsCount")][0]
    return float(share)


def with_forecast(rows: pd.DataFrame, model) -> pd.DataFrame:
    out = rows.copy()
    out["forecast"] = lgbm.predict(model, rows)
    out["actual"] = out["target"]
    return out


def load_stream(features: pd.DataFrame, model) -> tuple:
    prod = with_forecast(features[features["date"] >= PROD_START], model)
    ref_start = pd.Timestamp(DEV_END) - pd.Timedelta(weeks=8) + pd.Timedelta(days=1)
    ref = features[(features["date"] >= ref_start) & (features["date"] <= DEV_END)].copy()
    backtest = pd.read_parquet(TABLES / "backtest_predictions.parquet",
                               columns=["store", "category_id", "date", "origin", "lgbm"])
    backtest = backtest[backtest["origin"] >= ref_start - pd.Timedelta(days=14)]
    for frame in (ref, backtest):
        frame["store"] = frame["store"].astype(int)
        frame["category_id"] = frame["category_id"].astype(str)
    ref = ref.merge(backtest[["store", "category_id", "date", "lgbm"]],
                    on=["store", "category_id", "date"], how="inner")
    ref = ref.rename(columns={"lgbm": "forecast"})
    ref["actual"] = ref["target"]
    return prod, ref


def shocked_features() -> pd.DataFrame:
    sales, kaggle = load_history()
    normals = weather_normals(sales)
    shocked = (sales["category_id"].astype(str) == SHOCK["category"]) & (sales["date"] >= SHOCK["start"])
    for col in ("units_demand", "units_sold"):
        sales[col] = sales[col].astype("float64")
    sales.loc[shocked, "units_demand"] = np.round(sales.loc[shocked, "units_demand"] * SHOCK["factor"])
    sales["units_sold"] = np.fmin(sales["units_sold"], sales["units_demand"])
    return assemble(sales, kaggle, normals)


def monitor(stream: pd.DataFrame, ref: pd.DataFrame, reference_wape: pd.Series, label: str):
    stream = stream.assign(week=week_of(stream["date"]))
    drift = {}
    weeks = sorted(stream["week"].unique())
    for week, group in stream.groupby("week"):
        html = week == weeks[-1] or (label == "real" and week == weeks[0])
        drift[int(week)] = evidently_week(ref, group, f"{label}_week{int(week):02d}", html)
    by_cat = weekly_metrics(stream, "category_id")
    trig = check_triggers(by_cat, reference_wape, drift)
    trig["drift_share"] = trig["week"].map(drift)
    return stream, by_cat, trig


def retrain_after(features: pd.DataFrame, stream: pd.DataFrame, week: int) -> np.ndarray:
    end = pd.Timestamp(PROD_START) + pd.Timedelta(days=7 * week - 1)
    model = lgbm.train(features[(features["date"] <= end) & (features["train_ok"] == 1)], "tweedie")
    later = (stream["date"] > end).to_numpy()
    out = stream["forecast"].to_numpy().copy()
    out[later] = lgbm.predict(model, stream.loc[later])
    return out


def level_corrected(stream: pd.DataFrame, col: str, first: int) -> np.ndarray:
    weekly = stream.groupby("week")[["actual", col]].sum()
    factor = (weekly["actual"] / weekly[col]).shift(1)
    factor[factor.index <= first] = 1.0
    return stream[col].to_numpy() * stream["week"].map(factor).to_numpy()


def main() -> None:
    for folder in (TABLES, MONITORING_REPORTS, FIGURES):
        folder.mkdir(parents=True, exist_ok=True)
    model = load_model()
    bt_cat = pd.read_csv(TABLES / "backtest_by_category.csv")
    reference_wape = bt_cat[bt_cat["model"] == "lgbm"].set_index("category_id")["wape"]

    features = pd.read_parquet(PROCESSED / "features.parquet")
    prod, ref = load_stream(features, model)
    del features
    stream, by_cat, trig = monitor(prod, ref, reference_wape, "real")
    overall = weekly_metrics(stream)
    overall.to_csv(TABLES / "weekly_metrics.csv", index=False)
    by_cat.to_csv(TABLES / "weekly_by_category.csv", index=False)
    weekly_metrics(stream, "store_type").to_csv(TABLES / "weekly_by_store_type.csv", index=False)
    trig.to_csv(TABLES / "triggers.csv", index=False)
    print(overall.to_string(index=False))
    print("real stream: week x category rows with a retrain flag:", int(trig["retrain"].sum()))
    make_figures(by_cat, trig, reference_wape)
    del prod, stream

    shock_features = shocked_features()
    s_stream, _, s_trig = monitor(with_forecast(shock_features[shock_features["date"] >= PROD_START], model),
                                      ref, reference_wape, "shock")
    s_trig.to_csv(TABLES / "triggers_shock.csv", index=False)
    fired = s_trig[(s_trig["category_id"] == SHOCK["category"]) & s_trig["retrain"]]
    first = int(fired["week"].min()) if len(fired) else None
    print("shock scenario: first retrain flag for", SHOCK["category"], "in week", first)
    if first is None:
        return
    s_stream["forecast_retrained"] = retrain_after(shock_features, s_stream, first)
    food = s_stream[s_stream["category_id"].astype(str) == SHOCK["category"]].copy()
    food["forecast_corrected"] = level_corrected(food, "forecast_retrained", first)
    comp = pd.concat([
        weekly_metrics(food).assign(model="not retrained"),
        weekly_metrics(food.assign(forecast=food["forecast_retrained"])).assign(model="retrained"),
        weekly_metrics(food.assign(forecast=food["forecast_corrected"])).assign(
            model="retrained + level correction"),
    ])
    comp.to_csv(TABLES / "shock_retrain_effect.csv", index=False)
    print(comp.to_string(index=False))
    make_shock_figure(comp, first)


def make_figures(by_cat: pd.DataFrame, trig: pd.DataFrame, reference_wape: pd.Series) -> None:
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for category, group in by_cat.groupby("category_id", observed=True):
        ax.plot(group["week"], group["wape"], marker="o", ms=3, color=CATEGORY_COLORS[str(category)],
                label=str(category))
    ax.axhline(WAPE_FACTOR * reference_wape.max(), color=ACCENT, ls="--", lw=1,
               label="highest T1 limit")
    ax.set(title="Weekly WAPE in production (June-July 2015)", xlabel="production week",
           ylabel="WAPE (%)")
    ax.legend(ncol=2)
    save(fig, "monitoring_01_weekly_wape")

    fig, ax = plt.subplots(figsize=(8, 3.6))
    for category, group in by_cat.groupby("category_id", observed=True):
        ax.plot(group["week"], group["bias"], marker="o", ms=3, color=CATEGORY_COLORS[str(category)],
                label=str(category))
    ax.axhspan(-BIAS_LIMIT, BIAS_LIMIT, color=GREY, alpha=0.12, lw=0, label="T2 band +/-10%")
    ax.set(title="Weekly bias in production", xlabel="production week", ylabel="bias (%)")
    ax.legend(ncol=2)
    save(fig, "monitoring_02_weekly_bias")


def make_shock_figure(comp: pd.DataFrame, first: int) -> None:
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for name, color in [("not retrained", GREY), ("retrained", MAIN),
                        ("retrained + level correction", GOOD)]:
        group = comp[comp["model"] == name]
        ax.plot(group["week"], group["wape"], marker="o", color=color, label=name)
    ax.axvline(first, color=ACCENT, ls="--", lw=1, label="trigger fires")
    ax.axvline(week_of(pd.Series([pd.Timestamp(SHOCK["start"])])).iloc[0], color="black", lw=0.8,
               ls=":", label="demand drops 25%")
    ax.set(title="Shock scenario: food_drinks weekly WAPE", xlabel="production week",
           ylabel="WAPE (%)")
    ax.legend()
    save(fig, "monitoring_03_shock_retrain")


if __name__ == "__main__":
    main()
