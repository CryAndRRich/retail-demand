"""Author: Ngo Nguyen Ngoc"""

import numpy as np
import pandas as pd

from retail_demand.config import DATE_START, DEV_END, HORIZON, MODEL_DIR, ORIGINS, PROCESSED, TABLES
from retail_demand.plots import ACCENT, GREY, MAIN, plt, save
from retail_demand.modeling import lgbm
from retail_demand.modeling.metrics import score_table
from retail_demand.series import series_index

MODELS = ["rule_28d", "seasonal_naive", "last_year", "lgbm"]
LABELS = {"rule_28d": "Current rule (28-day mean)", "seasonal_naive": "Seasonal naive",
          "last_year": "Same weekday last year", "lgbm": "LightGBM",
          "lgbm_log_l2": "LightGBM (log L2)", "lgbm_censored": "LightGBM on censored sales"}


def history_matrix(features: pd.DataFrame):
    keys, row, day = series_index(features, DATE_START)
    observed = np.full((len(keys), day.max() + 1), np.nan)
    usable = features["train_ok"].to_numpy() == 1
    observed[row[usable], day[usable]] = features["target"].to_numpy()[usable]
    return observed, row, day


def baselines(observed, row, day, origin_idx: int) -> pd.DataFrame:
    with np.errstate(invalid="ignore"), np.testing.suppress_warnings() as suppressed:
        suppressed.filter(RuntimeWarning)
        rule = np.nanmean(observed[:, origin_idx - 27:origin_idx + 1], axis=1)
    weeks_back = np.ceil((day - origin_idx) / 7).astype(int) * 7
    naive = observed[row, day - weeks_back]
    naive2 = observed[row, day - weeks_back - 7]
    naive = np.where(np.isnan(naive), naive2, naive)
    naive = np.where(np.isnan(naive), rule[row], naive)
    last_year = observed[row, day - 364]
    return pd.DataFrame({"rule_28d": rule[row], "seasonal_naive": naive,
                         "last_year": np.where(np.isnan(last_year), rule[row], last_year)})


def run_backtest(features: pd.DataFrame) -> tuple:
    observed, row, day = history_matrix(features)
    preds, importance = [], None
    for fold, origin in enumerate(ORIGINS):
        print(f"fold {fold + 1}/{len(ORIGINS)}: origin {origin.date()}", flush=True)
        train = features[(features["date"] <= origin) & (features["train_ok"] == 1)]
        test_mask = (features["date"] > origin) & (features["date"] <= origin + pd.Timedelta(days=HORIZON))
        test = features[test_mask]
        out = test[["store", "category_id", "date", "promo", "is_stockout"]].copy()
        out["origin"] = origin
        out["h"] = (test["date"] - origin).dt.days
        out["y"] = test["target"]
        base = baselines(observed, row[test_mask.to_numpy()], day[test_mask.to_numpy()],
                         (origin - pd.Timestamp(DATE_START)).days)
        out[base.columns] = base.to_numpy()

        model = lgbm.train(train, "tweedie")
        out["lgbm"] = lgbm.predict(model, test)
        if fold == len(ORIGINS) - 1:
            importance = pd.DataFrame({"feature": model.feature_name(),
                                       "gain": model.feature_importance("gain")})
        if fold >= len(ORIGINS) - 3:
            out["lgbm_log_l2"] = lgbm.predict(lgbm.train(train, "log_l2"), test)
        if fold >= len(ORIGINS) - 2:
            censored = features[(features["date"] <= origin) & features["units_sold"].notna()]
            censored = censored.assign(sales=censored["units_sold"].astype(float))
            out["lgbm_censored"] = lgbm.predict(lgbm.train(censored, "tweedie", "sales"), test)
        preds.append(out)
        del train, model
    return pd.concat(preds, ignore_index=True), importance


def make_figures(pred: pd.DataFrame, importance: pd.DataFrame) -> None:
    by_h = score_table(pred, MODELS, by="h")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    colors = {"rule_28d": GREY, "seasonal_naive": "#f4a261", "last_year": "#8d6e63", "lgbm": MAIN}
    for model in MODELS:
        rows = by_h[by_h["model"] == model]
        ax.plot(rows["h"], rows["wape"], marker="o", ms=3, color=colors[model], label=LABELS[model])
    ax.set(title="Backtest error by horizon day (8 folds)", xlabel="days after the order day",
           ylabel="WAPE (%)")
    ax.legend()
    save(fig, "modeling_01_wape_by_horizon")

    by_cat = score_table(pred, ["rule_28d", "lgbm"], by="category_id")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    cats = by_cat["category_id"].unique()
    positions = np.arange(len(cats))
    for index, model in enumerate(["rule_28d", "lgbm"]):
        rows = by_cat[by_cat["model"] == model].set_index("category_id").loc[cats]
        ax.bar(positions + (index - 0.5) * 0.38, rows["wape"], 0.38, color=[GREY, MAIN][index], label=LABELS[model])
    ax.set_xticks(positions, cats, rotation=20)
    ax.set(title="Backtest WAPE by category", ylabel="WAPE (%)")
    ax.legend()
    save(fig, "modeling_02_wape_by_category")

    top = importance.sort_values("gain").tail(20)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top["feature"], top["gain"] / top["gain"].sum() * 100, color=MAIN)
    ax.set(title="LightGBM feature importance (gain, last fold, top 20)", xlabel="% of gain")
    save(fig, "modeling_03_feature_importance")

    daily = pred[(pred["origin"] == ORIGINS[-1])].groupby("date")[["y", "rule_28d", "lgbm"]].sum()
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(daily.index, daily["y"], color="black", lw=2, label="True demand")
    ax.plot(daily.index, daily["rule_28d"], color=GREY, ls="--", label=LABELS["rule_28d"])
    ax.plot(daily.index, daily["lgbm"], color=ACCENT, label=LABELS["lgbm"])
    ax.set(title=f"All stores, last fold (origin {ORIGINS[-1].date()})", ylabel="units per day")
    ax.legend()
    save(fig, "modeling_04_last_fold_total")


def train_final(features: pd.DataFrame) -> None:
    print("training the final model on all development data", flush=True)
    dev = features[(features["date"] <= DEV_END) & (features["train_ok"] == 1)]
    model = lgbm.train(dev, "tweedie")
    model.save_model(str(MODEL_DIR / "lgbm_final.txt"))
    print("saved", MODEL_DIR / "lgbm_final.txt")


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    features = pd.read_parquet(PROCESSED / "features.parquet")
    pred, importance = run_backtest(features)
    pred.to_parquet(TABLES / "backtest_predictions.parquet", index=False)
    importance.sort_values("gain", ascending=False).to_csv(TABLES / "feature_importance.csv",
                                                          index=False)

    tables = {
        "backtest_overall.csv": score_table(pred, MODELS),
        "backtest_by_fold.csv": score_table(pred, MODELS, by="origin"),
        "backtest_by_category.csv": score_table(pred, MODELS, by="category_id"),
        "backtest_by_promo.csv": score_table(pred, MODELS, by="promo"),
    }
    last3 = pred[pred["lgbm_log_l2"].notna()]
    tables["objective_last3_folds.csv"] = score_table(last3, ["lgbm", "lgbm_log_l2"])
    last2 = pred[pred["lgbm_censored"].notna()]
    tables["censoring_last2_folds.csv"] = score_table(last2, ["lgbm", "lgbm_censored"])
    for name, table in tables.items():
        table.to_csv(TABLES / name, index=False)
    print(tables["backtest_overall.csv"].to_string(index=False))
    make_figures(pred, importance)
    train_final(features)


if __name__ == "__main__":
    main()
