"""Author: Tran Nam Hai"""

import shutil

import pandas as pd

from retail_demand.config import MODEL_DIR, PROCESSED, ROOT, TABLES

DATA = ROOT / "app" / "data"
HISTORY_DAYS = 120
ROW_GROUP = 6000
COPY = {
    MODEL_DIR / "lgbm_final.txt": "model.txt",
    TABLES / "interval_daily.csv": "interval_daily.csv",
    TABLES / "interval_order.csv": "interval_order.csv",
    TABLES / "backtest_overall.csv": "backtest_overall.csv",
    TABLES / "policy_kpis.csv": "policy_kpis.csv",
    TABLES / "weekly_metrics.csv": "weekly_metrics.csv",
    TABLES / "weekly_by_category.csv": "weekly_by_category.csv",
    TABLES / "triggers.csv": "triggers.csv",
    TABLES / "triggers_shock.csv": "triggers_shock.csv",
    TABLES / "shock_retrain_effect.csv": "shock_retrain_effect.csv",
}


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    future = pd.read_parquet(PROCESSED / "future.parquet")
    future = future.sort_values(["store", "category_id", "date"])
    future.to_parquet(DATA / "future_features.parquet", index=False, row_group_size=ROW_GROUP)
    stores = future["store"].astype(int).unique()

    cols = ["store", "date", "category_id", "open", "promo", "units_demand", "units_sold",
            "stock_end"]
    history = pd.read_parquet(PROCESSED / "sales_clean.parquet", columns=cols)
    history["date"] = pd.to_datetime(history["date"])
    recent = history["date"] > history["date"].max() - pd.Timedelta(days=HISTORY_DAYS)
    history = history[recent & history["store"].isin(stores)]
    history["category_id"] = history["category_id"].astype(str)
    history = history.sort_values(["store", "category_id", "date"])
    history.to_parquet(DATA / "history.parquet", index=False, row_group_size=ROW_GROUP)

    for source, name in COPY.items():
        if source.exists():
            shutil.copy(source, DATA / name)
        else:
            print("missing (run its stage first):", source.relative_to(ROOT))
    size = sum(file.stat().st_size for file in DATA.iterdir()) / 1e6
    print(f"app data ready: {size:.1f} MB in {DATA.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
