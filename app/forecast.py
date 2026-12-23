"""Author: Tran Nam Hai"""

from functools import lru_cache
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from retail_demand.config import LEAD_TIME, REVIEW_DAYS

DATA = Path(__file__).resolve().parent / "data"
SERVICE_LEVELS = {0.90: "q90", 0.95: "q95", 0.99: "q99"}
FEATURES = DATA / "future_features.parquet"
HISTORY = DATA / "history.parquet"


@lru_cache(maxsize=1)
def model() -> lgb.Booster:
    return lgb.Booster(model_file=str(DATA / "model.txt"))


@lru_cache(maxsize=1)
def assets() -> dict:
    keys = pd.read_parquet(FEATURES, columns=["store", "date"])
    return {"stores": sorted(keys["store"].astype(int).unique().tolist()),
            "origin": keys["date"].min() - pd.Timedelta(days=1),
            "daily": pd.read_csv(DATA / "interval_daily.csv"),
            "order": pd.read_csv(DATA / "interval_order.csv").set_index("category_id")}


def rows(path: Path, store: int, category: str, columns: list = None) -> pd.DataFrame:
    return pd.read_parquet(path, columns=columns, use_threads=False,
                           filters=[("store", "==", store), ("category_id", "==", category)])


def stores() -> list:
    return assets()["stores"]


def forecast(store: int, category: str, days: int = 14) -> pd.DataFrame:
    data = assets()
    booster = model()
    names = booster.feature_name()
    frame = rows(FEATURES, store, category, list(dict.fromkeys(names + ["date", "promo"])))
    frame["forecast"] = np.clip(booster.predict(frame[names], num_threads=1), 0, None) if len(frame) else []
    frame["week"] = np.where((frame["date"] - data["origin"]).dt.days <= 7, 1, 2)
    frame["category_id"] = category
    frame = frame.merge(data["daily"], on=["category_id", "week"], how="left")
    frame["lo"] = frame["forecast"] * frame["lo_p05"]
    frame["hi"] = frame["forecast"] * frame["hi_p95"]
    dates = pd.date_range(data["origin"] + pd.Timedelta(days=1), periods=days, freq="D")
    out = pd.DataFrame({"date": dates}).merge(frame[["date", "promo", "forecast", "lo", "hi"]],
                                              on="date", how="left")
    out["open"] = out["forecast"].notna().astype(int)
    return out.fillna(0)


def history(store: int, category: str) -> pd.DataFrame:
    return rows(HISTORY, store, category).sort_values("date").reset_index(drop=True)


def stock_on_hand(store: int, category: str) -> float:
    past = history(store, category).dropna(subset=["stock_end"])
    return float(past["stock_end"].iloc[-1]) if len(past) else 0.0


def reorder(store: int, category: str, stock: float = None, on_order: float = 0.0,
            service_level: float = 0.95) -> dict:
    if stock is None:
        stock = stock_on_hand(store, category)
    window = LEAD_TIME[category] + REVIEW_DAYS
    expected = float(forecast(store, category, window)["forecast"].sum())
    factor = float(assets()["order"].loc[category, SERVICE_LEVELS[service_level]])
    target = expected * factor
    quantity = max(0, int(np.ceil(target - stock - on_order)))
    return {
        "store": store, "category": category, "order_date": str(assets()["origin"].date()),
        "lead_time_days": LEAD_TIME[category], "protection_days": window,
        "expected_demand": round(expected, 1), "service_level": service_level,
        "safety_stock": round(target - expected, 1), "order_up_to": round(target, 1),
        "stock_on_hand": stock, "on_order": on_order, "order_quantity": quantity,
    }
