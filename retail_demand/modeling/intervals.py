"""Author: Ngo Nguyen Ngoc"""

import numpy as np
import pandas as pd

from retail_demand.config import LEAD_TIME, ORIGINS, REVIEW_DAYS, TABLES
from retail_demand.plots import CATEGORY_COLORS, plt, save

LEVELS = [0.90, 0.95, 0.99]


def daily_ratios(pred: pd.DataFrame) -> pd.DataFrame:
    rows = pred[pred["lgbm"] > 0].copy()
    rows["week"] = np.where(rows["h"] <= 7, 1, 2)
    rows["ratio"] = rows["y"] / rows["lgbm"]
    return rows


def daily_table(ratios: pd.DataFrame) -> pd.DataFrame:
    groups = ratios.groupby(["category_id", "week"], observed=True)["ratio"]
    return pd.DataFrame({"lo_p05": groups.quantile(0.05), "hi_p95": groups.quantile(0.95)}).reset_index()


def protection_sums(pred: pd.DataFrame) -> pd.DataFrame:
    rows = pred.copy()
    rows["window"] = rows["category_id"].astype(str).map(LEAD_TIME) + REVIEW_DAYS
    rows = rows[(rows["h"] >= 2) & (rows["h"] <= rows["window"] + 1)]
    sums = rows.groupby(["origin", "store", "category_id"], observed=True)[["y", "lgbm"]].sum().reset_index()
    sums = sums[sums["lgbm"] > 0]
    sums["ratio"] = sums["y"] / sums["lgbm"]
    return sums


def order_table(sums: pd.DataFrame) -> pd.DataFrame:
    groups = sums.groupby("category_id", observed=True)["ratio"]
    return pd.DataFrame({f"q{int(level * 100)}": groups.quantile(level) for level in LEVELS}).reset_index()


def coverage(pred: pd.DataFrame) -> pd.DataFrame:
    calib, test = pred[pred["origin"] < ORIGINS[-2]], pred[pred["origin"] >= ORIGINS[-2]]
    daily = daily_ratios(test).merge(daily_table(daily_ratios(calib)), on=["category_id", "week"])
    inside = (daily["ratio"] >= daily["lo_p05"]) & (daily["ratio"] <= daily["hi_p95"])
    rows = [{"interval": "daily P5-P95", "level": 0.90, "coverage": inside.mean()}]
    sums = protection_sums(test).merge(order_table(protection_sums(calib)), on="category_id")
    for level in LEVELS:
        rows.append({"interval": "protection-period sum", "level": level,
                     "coverage": (sums["ratio"] <= sums[f"q{int(level * 100)}"]).mean()})
    return pd.DataFrame(rows).round(3)


def main() -> None:
    pred = pd.read_parquet(TABLES / "backtest_predictions.parquet")
    result = coverage(pred)
    daily = daily_table(daily_ratios(pred)).round(4)
    order = order_table(protection_sums(pred)).round(4)
    result.to_csv(TABLES / "interval_coverage.csv", index=False)
    daily.to_csv(TABLES / "interval_daily.csv", index=False)
    order.to_csv(TABLES / "interval_order.csv", index=False)
    print(result.to_string(index=False))
    print(order.to_string(index=False))

    sums = protection_sums(pred)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for category, group in sums.groupby("category_id", observed=True):
        ax.hist(group["ratio"].clip(0.5, 1.5), bins=60, histtype="step", lw=1.4,
                color=CATEGORY_COLORS[str(category)], label=str(category))
    ax.axvline(1, color="black", lw=0.8)
    ax.set(title="True / forecast demand over the protection period (backtest)",
           xlabel="ratio (1 = perfect forecast)", ylabel="series x folds")
    ax.legend(ncol=2)
    save(fig, "modeling_06_protection_ratio")


if __name__ == "__main__":
    main()
