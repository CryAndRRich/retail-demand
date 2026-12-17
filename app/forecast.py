# Owner: Hai
from functools import lru_cache
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
LEAD_TIME = {"baby_care": 4, "hair_body_care": 3, "skin_care_cosmetics": 5,
             "household_cleaning": 3, "food_drinks": 2, "health_vitamins": 6}
REVIEW_DAYS = 7
SERVICE_LEVELS = {0.90: "q90", 0.95: "q95", 0.99: "q99"}


@lru_cache(maxsize=1)
def assets() -> dict:
    model = lgb.Booster(model_file=str(DATA / "model.txt"))
    feats = pd.read_parquet(DATA / "future_features.parquet")
    feats["store_id"] = feats["store"].astype(int)
    feats["category_id"] = feats["category_id"].astype(str)
    pred = model.predict(feats[model.feature_name()])
    out = feats[["store_id", "category_id", "date", "promo"]].rename(columns={"store_id": "store"})
    out["forecast"] = np.clip(pred, 0, None)
    origin = out["date"].min() - pd.Timedelta(days=1)
    out["week"] = np.where((out["date"] - origin).dt.days <= 7, 1, 2)
    daily = pd.read_csv(DATA / "interval_daily.csv")
    out = out.merge(daily, on=["category_id", "week"], how="left")
    out["lo"] = out["forecast"] * out["lo_p05"]
    out["hi"] = out["forecast"] * out["hi_p95"]
    history = pd.read_parquet(DATA / "history.parquet")
    order = pd.read_csv(DATA / "interval_order.csv").set_index("category_id")
    return {"forecast": out.drop(columns=["week", "lo_p05", "hi_p95"]), "history": history,
            "order": order, "origin": origin}


def stores() -> list:
    return sorted(assets()["forecast"]["store"].unique().tolist())


def forecast(store: int, category: str, days: int = 14) -> pd.DataFrame:
    a = assets()
    f = a["forecast"]
    f = f[(f["store"] == store) & (f["category_id"] == category)]
    dates = pd.date_range(a["origin"] + pd.Timedelta(days=1), periods=days, freq="D")
    out = pd.DataFrame({"date": dates}).merge(f[["date", "promo", "forecast", "lo", "hi"]],
                                              on="date", how="left")
    out["open"] = out["forecast"].notna().astype(int)
    return out.fillna(0)


def history(store: int, category: str) -> pd.DataFrame:
    h = assets()["history"]
    return h[(h["store"] == store) & (h["category_id"] == category)].sort_values("date")


def stock_on_hand(store: int, category: str) -> float:
    h = history(store, category).dropna(subset=["stock_end"])
    return float(h["stock_end"].iloc[-1]) if len(h) else 0.0


def reorder(store: int, category: str, stock: float = None, on_order: float = 0.0,
            service_level: float = 0.95) -> dict:
    if stock is None:
        stock = stock_on_hand(store, category)
    window = LEAD_TIME[category] + REVIEW_DAYS
    expected = float(forecast(store, category, window)["forecast"].sum())
    factor = float(assets()["order"].loc[category, SERVICE_LEVELS[service_level]])
    target = expected * factor
    qty = max(0, int(np.ceil(target - stock - on_order)))
    return {
        "store": store, "category": category, "order_date": str(assets()["origin"].date()),
        "lead_time_days": LEAD_TIME[category], "protection_days": window,
        "expected_demand": round(expected, 1), "service_level": service_level,
        "safety_stock": round(target - expected, 1), "order_up_to": round(target, 1),
        "stock_on_hand": stock, "on_order": on_order, "order_quantity": qty,
    }
