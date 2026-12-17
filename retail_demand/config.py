# Owners: Ngoc, Duong, Hai, Duc, Hieu
from pathlib import Path

import pandas as pd

SEED = 42

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
FIGURES = ROOT / "reports" / "figures"
TABLES = ROOT / "reports" / "tables"
MONITORING_REPORTS = ROOT / "reports" / "monitoring"

DATE_START = "2013-01-01"
DATE_END = "2015-07-31"
N_STATES = 12

HORIZON = 14
REVIEW_DAYS = 7
Z = 1.65

DEV_END = "2015-05-31"
PROD_START = "2015-06-01"

HISTORY_DAYS = 28
LEAD_JITTER = 1
LATE_PROB = 0.05
LATE_DAYS = 3
ORIGINS = pd.date_range(end="2015-05-17", periods=8, freq="14D")

CATEGORY_TABLE = pd.DataFrame(
    [
        ("baby_care", 0.15, 6.0, 365, 0, "low", "medium", 4),
        ("hair_body_care", 0.20, 3.5, 730, 0, "low", "high", 3),
        ("skin_care_cosmetics", 0.25, 7.0, 540, 0, "high", "high", 5),
        ("household_cleaning", 0.15, 3.0, 1095, 0, "low", "medium", 3),
        ("food_drinks", 0.15, 2.5, 120, 1, "medium", "medium", 2),
        ("health_vitamins", 0.10, 8.0, 365, 0, "high", "low", 6),
    ],
    columns=[
        "category_id", "sales_share", "avg_unit_price_eur", "shelf_life_days",
        "is_perishable", "weather_sensitivity", "promo_sensitivity", "lead_time_mean_days",
    ],
)
CATEGORIES = list(CATEGORY_TABLE["category_id"])
PRICE = dict(zip(CATEGORY_TABLE["category_id"], CATEGORY_TABLE["avg_unit_price_eur"]))
LEAD_TIME = dict(zip(CATEGORY_TABLE["category_id"], CATEGORY_TABLE["lead_time_mean_days"]))

DISCOUNT_RANGE = {"high": (20, 30), "medium": (10, 20), "low": (5, 10)}

ERRORS = {
    "duplicate_row": (1000, "Exact copy of a row, placed next to the original"),
    "category_label": (2000, "category_id written as 'Baby Care', 'baby care ' or 'BABY_CARE' "
                             "instead of 'baby_care' (one third each)"),
    "missing_day": (500, "Store x category x day row removed (open days only)"),
    "missing_discount": (1000, "discount_pct empty on an open promo day"),
    "negative_units": (200, "units_sold written with a minus sign (open days with units_sold > 0)"),
}

KEY = ["store", "date", "category_id"]
SALES_COLS = ["store", "date", "open", "category_id", "promo", "discount_pct",
              "demand_eur", "units_demand"]
INVENTORY_COLS = ["store", "date", "category_id", "stock_start", "units_delivered",
                  "units_demand", "units_sold", "stock_end", "is_stockout"]
WEATHER_COLS = ["state", "date", "temp_c", "rain_mm", "is_rainy"]
SYNTHETIC_COLS = ["store", "date", "state", "category_id", "open", "promo", "discount_pct",
                  "demand_eur", "units_demand", "stock_start", "units_delivered", "units_sold",
                  "stock_end", "is_stockout", "temp_c", "rain_mm", "is_rainy"]
