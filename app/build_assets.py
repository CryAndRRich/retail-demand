# Owner: Hai
import shutil

import pandas as pd

from retail_demand.config import MODEL_DIR, PROCESSED, ROOT, TABLES

DATA = ROOT / "app" / "data"
HISTORY_DAYS = 120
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
    fut = pd.read_parquet(PROCESSED / "future.parquet")
    fut.to_parquet(DATA / "future_features.parquet", index=False)
    stores = fut["store"].astype(int).unique()

    cols = ["store", "date", "category_id", "open", "promo", "units_demand", "units_sold",
            "stock_end"]
    h = pd.read_parquet(PROCESSED / "sales_clean.parquet", columns=cols)
    h["date"] = pd.to_datetime(h["date"])
    h = h[(h["date"] > h["date"].max() - pd.Timedelta(days=HISTORY_DAYS)) & h["store"].isin(stores)]
    h["category_id"] = h["category_id"].astype(str)
    h.to_parquet(DATA / "history.parquet", index=False)

    for src, name in COPY.items():
        if src.exists():
            shutil.copy(src, DATA / name)
        else:
            print("missing (run its stage first):", src.relative_to(ROOT))
    size = sum(p.stat().st_size for p in DATA.iterdir()) / 1e6
    print(f"app data ready: {size:.1f} MB in {DATA.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
