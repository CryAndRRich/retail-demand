# Owner: Ngoc
import numpy as np
import pandas as pd

from retail_demand.config import LEAD_TIME, ORIGINS, REVIEW_DAYS, TABLES
from retail_demand.plots import CATEGORY_COLORS, plt, save

LEVELS = [0.90, 0.95, 0.99]


def daily_ratios(pred: pd.DataFrame) -> pd.DataFrame:
    d = pred[pred["lgbm"] > 0].copy()
    d["week"] = np.where(d["h"] <= 7, 1, 2)
    d["ratio"] = d["y"] / d["lgbm"]
    return d


def daily_table(d: pd.DataFrame) -> pd.DataFrame:
    g = d.groupby(["category_id", "week"], observed=True)["ratio"]
    return pd.DataFrame({"lo_p05": g.quantile(0.05), "hi_p95": g.quantile(0.95)}).reset_index()


def protection_sums(pred: pd.DataFrame) -> pd.DataFrame:
    p = pred.copy()
    p["window"] = p["category_id"].astype(str).map(LEAD_TIME) + REVIEW_DAYS
    p = p[(p["h"] >= 2) & (p["h"] <= p["window"] + 1)]
    s = p.groupby(["origin", "store", "category_id"], observed=True)[["y", "lgbm"]].sum().reset_index()
    s = s[s["lgbm"] > 0]
    s["ratio"] = s["y"] / s["lgbm"]
    return s


def order_table(s: pd.DataFrame) -> pd.DataFrame:
    g = s.groupby("category_id", observed=True)["ratio"]
    return pd.DataFrame({f"q{int(l * 100)}": g.quantile(l) for l in LEVELS}).reset_index()


def coverage(pred: pd.DataFrame) -> pd.DataFrame:
    calib, test = pred[pred["origin"] < ORIGINS[-2]], pred[pred["origin"] >= ORIGINS[-2]]
    d = daily_ratios(test).merge(daily_table(daily_ratios(calib)), on=["category_id", "week"])
    inside = (d["ratio"] >= d["lo_p05"]) & (d["ratio"] <= d["hi_p95"])
    rows = [{"interval": "daily P5-P95", "level": 0.90, "coverage": inside.mean()}]
    s = protection_sums(test).merge(order_table(protection_sums(calib)), on="category_id")
    for l in LEVELS:
        rows.append({"interval": "protection-period sum", "level": l,
                     "coverage": (s["ratio"] <= s[f"q{int(l * 100)}"]).mean()})
    return pd.DataFrame(rows).round(3)


def main() -> None:
    pred = pd.read_parquet(TABLES / "backtest_predictions.parquet")
    cov = coverage(pred)
    daily = daily_table(daily_ratios(pred)).round(4)
    order = order_table(protection_sums(pred)).round(4)
    cov.to_csv(TABLES / "interval_coverage.csv", index=False)
    daily.to_csv(TABLES / "interval_daily.csv", index=False)
    order.to_csv(TABLES / "interval_order.csv", index=False)
    print(cov.to_string(index=False))
    print(order.to_string(index=False))

    s = protection_sums(pred)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for cat, g in s.groupby("category_id", observed=True):
        ax.hist(g["ratio"].clip(0.5, 1.5), bins=60, histtype="step", lw=1.4,
                color=CATEGORY_COLORS[str(cat)], label=str(cat))
    ax.axvline(1, color="black", lw=0.8)
    ax.set(title="True / forecast demand over the protection period (backtest)",
           xlabel="ratio (1 = perfect forecast)", ylabel="series x folds")
    ax.legend(ncol=2)
    save(fig, "modeling_06_protection_ratio")


if __name__ == "__main__":
    main()
