"""Author: Ngo Nguyen Ngoc"""

import lightgbm as lgb
import numpy as np
import pandas as pd

from retail_demand.config import MODEL_DIR, PROCESSED, PROD_START, TABLES
from retail_demand.modeling import lgbm


def load_model() -> lgb.Booster:
    return lgb.Booster(model_file=str(MODEL_DIR / "lgbm_final.txt"))


def add_intervals(df: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    daily = pd.read_csv(TABLES / "interval_daily.csv")
    week = np.where((df["date"] - origin).dt.days <= 7, 1, 2)
    rows = df.assign(week=week, category_id=df["category_id"].astype(str))
    rows = rows.merge(daily, on=["category_id", "week"], how="left")
    rows["lo"] = rows["forecast"] * rows["lo_p05"]
    rows["hi"] = rows["forecast"] * rows["hi_p95"]
    return rows.drop(columns=["week", "lo_p05", "hi_p95"])


def forecast(model: lgb.Booster, rows: pd.DataFrame) -> pd.DataFrame:
    out = rows[["store", "category_id", "date", "promo"]].copy()
    out["store"] = out["store"].astype(int)
    out["forecast"] = lgbm.predict(model, rows)
    if "units_demand" in rows:
        out["actual"] = rows["units_demand"].to_numpy()
    return out


def main() -> None:
    model = load_model()
    features = pd.read_parquet(PROCESSED / "features.parquet")
    prod = forecast(model, features[features["date"] >= PROD_START])
    prod.to_parquet(TABLES / "forecast_prod.parquet", index=False)
    print("production forecasts:", len(prod), "rows")

    future = pd.read_parquet(PROCESSED / "future.parquet")
    origin = future["date"].min() - pd.Timedelta(days=1)
    out = add_intervals(forecast(model, future).drop(columns="actual"), origin)
    out.to_parquet(TABLES / "forecast_future.parquet", index=False)
    print("future forecasts:", len(out), "rows,", out["store"].nunique(), "stores")


if __name__ == "__main__":
    main()
