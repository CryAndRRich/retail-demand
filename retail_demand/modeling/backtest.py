# Owner: Ngoc
import numpy as np
import pandas as pd

from retail_demand.config import DATE_START, DEV_END, HORIZON, MODEL_DIR, ORIGINS, PROCESSED, TABLES
from retail_demand.plots import ACCENT, GREY, MAIN, plt, save
from retail_demand.modeling import lgbm
from retail_demand.modeling.metrics import score_table

MODELS = ["rule_28d", "seasonal_naive", "last_year", "lgbm"]
LABELS = {"rule_28d": "Current rule (28-day mean)", "seasonal_naive": "Seasonal naive",
          "last_year": "Same weekday last year", "lgbm": "LightGBM",
          "lgbm_log_l2": "LightGBM (log L2)", "lgbm_censored": "LightGBM on censored sales"}


def history_matrix(f: pd.DataFrame):
    keys = f[["store", "category_id"]].drop_duplicates().sort_values(["store", "category_id"])
    keys = keys.reset_index(drop=True)
    s_idx = f[["store", "category_id"]].merge(keys.reset_index(), how="left")["index"].to_numpy()
    d_idx = (f["date"] - pd.Timestamp(DATE_START)).dt.days.to_numpy()
    obs = np.full((len(keys), d_idx.max() + 1), np.nan)
    ok = f["train_ok"].to_numpy() == 1
    obs[s_idx[ok], d_idx[ok]] = f["target"].to_numpy()[ok]
    return obs, s_idx, d_idx


def baselines(obs, s_idx, d_idx, origin_idx: int) -> pd.DataFrame:
    with np.errstate(invalid="ignore"), np.testing.suppress_warnings() as sup:
        sup.filter(RuntimeWarning)
        rule = np.nanmean(obs[:, origin_idx - 27:origin_idx + 1], axis=1)
    weeks_back = np.ceil((d_idx - origin_idx) / 7).astype(int) * 7
    naive = obs[s_idx, d_idx - weeks_back]
    naive2 = obs[s_idx, d_idx - weeks_back - 7]
    naive = np.where(np.isnan(naive), naive2, naive)
    naive = np.where(np.isnan(naive), rule[s_idx], naive)
    last_year = obs[s_idx, d_idx - 364]
    return pd.DataFrame({"rule_28d": rule[s_idx], "seasonal_naive": naive,
                         "last_year": np.where(np.isnan(last_year), rule[s_idx], last_year)})


def run_backtest(f: pd.DataFrame) -> tuple:
    obs, s_idx, d_idx = history_matrix(f)
    preds, importance = [], None
    for i, origin in enumerate(ORIGINS):
        print(f"fold {i + 1}/{len(ORIGINS)}: origin {origin.date()}", flush=True)
        train = f[(f["date"] <= origin) & (f["train_ok"] == 1)]
        test_mask = (f["date"] > origin) & (f["date"] <= origin + pd.Timedelta(days=HORIZON))
        test = f[test_mask]
        out = test[["store", "category_id", "date", "promo", "is_stockout"]].copy()
        out["origin"] = origin
        out["h"] = (test["date"] - origin).dt.days
        out["y"] = test["target"]
        base = baselines(obs, s_idx[test_mask.to_numpy()], d_idx[test_mask.to_numpy()],
                         (origin - pd.Timestamp(DATE_START)).days)
        out[base.columns] = base.to_numpy()

        model = lgbm.train(train, "tweedie")
        out["lgbm"] = lgbm.predict(model, test)
        if i == len(ORIGINS) - 1:
            importance = pd.DataFrame({"feature": model.feature_name(),
                                       "gain": model.feature_importance("gain")})
        if i >= len(ORIGINS) - 3:
            out["lgbm_log_l2"] = lgbm.predict(lgbm.train(train, "log_l2"), test)
        if i >= len(ORIGINS) - 2:
            censored = f[(f["date"] <= origin) & f["units_sold"].notna()]
            censored = censored.assign(sales=censored["units_sold"].astype(float))
            out["lgbm_censored"] = lgbm.predict(lgbm.train(censored, "tweedie", "sales"), test)
        preds.append(out)
        del train, model
    return pd.concat(preds, ignore_index=True), importance


def make_figures(pred: pd.DataFrame, importance: pd.DataFrame) -> None:
    by_h = score_table(pred, MODELS, by="h")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    colors = {"rule_28d": GREY, "seasonal_naive": "#f4a261", "last_year": "#8d6e63", "lgbm": MAIN}
    for m in MODELS:
        d = by_h[by_h["model"] == m]
        ax.plot(d["h"], d["wape"], marker="o", ms=3, color=colors[m], label=LABELS[m])
    ax.set(title="Backtest error by horizon day (8 folds)", xlabel="days after the order day",
           ylabel="WAPE (%)")
    ax.legend()
    save(fig, "modeling_01_wape_by_horizon")

    by_cat = score_table(pred, ["rule_28d", "lgbm"], by="category_id")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    cats = by_cat["category_id"].unique()
    x = np.arange(len(cats))
    for j, m in enumerate(["rule_28d", "lgbm"]):
        d = by_cat[by_cat["model"] == m].set_index("category_id").loc[cats]
        ax.bar(x + (j - 0.5) * 0.38, d["wape"], 0.38, color=[GREY, MAIN][j], label=LABELS[m])
    ax.set_xticks(x, cats, rotation=20)
    ax.set(title="Backtest WAPE by category", ylabel="WAPE (%)")
    ax.legend()
    save(fig, "modeling_02_wape_by_category")

    top = importance.sort_values("gain").tail(20)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top["feature"], top["gain"] / top["gain"].sum() * 100, color=MAIN)
    ax.set(title="LightGBM feature importance (gain, last fold, top 20)", xlabel="% of gain")
    save(fig, "modeling_03_feature_importance")

    day = pred[(pred["origin"] == ORIGINS[-1])].groupby("date")[["y", "rule_28d", "lgbm"]].sum()
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(day.index, day["y"], color="black", lw=2, label="True demand")
    ax.plot(day.index, day["rule_28d"], color=GREY, ls="--", label=LABELS["rule_28d"])
    ax.plot(day.index, day["lgbm"], color=ACCENT, label=LABELS["lgbm"])
    ax.set(title=f"All stores, last fold (origin {ORIGINS[-1].date()})", ylabel="units per day")
    ax.legend()
    save(fig, "modeling_04_last_fold_total")


def train_final(f: pd.DataFrame) -> None:
    print("training the final model on all development data", flush=True)
    dev = f[(f["date"] <= DEV_END) & (f["train_ok"] == 1)]
    model = lgbm.train(dev, "tweedie")
    model.save_model(str(MODEL_DIR / "lgbm_final.txt"))
    print("saved", MODEL_DIR / "lgbm_final.txt")


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    f = pd.read_parquet(PROCESSED / "features.parquet")
    pred, importance = run_backtest(f)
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
    for name, t in tables.items():
        t.to_csv(TABLES / name, index=False)
    print(tables["backtest_overall.csv"].to_string(index=False))
    make_figures(pred, importance)
    train_final(f)


if __name__ == "__main__":
    main()
