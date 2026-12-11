"""Shared settings for the EDA + realism check module (Member 4).

Everything here comes from docs/WORK_SPLIT.md ("Fixed settings") or from the
real Kaggle data. Change values here, not inside the analysis code.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SEED = 42

# ---------------------------------------------------------------------------
# Default paths (all can be overridden from the CLI)
# ---------------------------------------------------------------------------
DEFAULT_RAW_DIR = REPO_ROOT / "data" / "raw"
DEFAULT_PROCESSED_DIR = REPO_ROOT / "data" / "processed"
DEFAULT_SYNTHETIC_DIR = REPO_ROOT / "data" / "synthetic"
DEFAULT_FIGURES_DIR = REPO_ROOT / "eda" / "figures"          # WORK_SPLIT: eda/figures/
DEFAULT_REPORT_PATH = REPO_ROOT / "eda" / "REALISM_REPORT.md"
DEFAULT_MOCK_DIR = REPO_ROOT / "eda" / ".mock_upstream"        # git-ignored
DEFAULT_DRYRUN_OUT = REPO_ROOT / "eda" / "_dryrun"             # git-ignored

# ---------------------------------------------------------------------------
# Fixed decisions
# ---------------------------------------------------------------------------
DATE_START = pd.Timestamp("2013-01-01")
DATE_END = pd.Timestamp("2015-07-31")
N_DAYS = (DATE_END - DATE_START).days + 1  # 942
N_STORES = 1115
N_STATES = 12

CATEGORY_TABLE = pd.DataFrame(
    [
        # category_id, sales_share, avg_unit_price_eur, shelf_life_days, is_perishable,
        # weather_sensitivity, promo_sensitivity, lead_time_mean_days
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

# Discount ranges (percent) on promo days, by promo sensitivity
DISCOUNT_RANGES = {"high": (20, 30), "medium": (10, 20), "low": (5, 10)}

# Errors Member 3 injects on purpose (error_type -> rows)
INJECTED_ERRORS = {
    "duplicate_row": 1000,
    "category_label": 2000,
    "missing_day": 500,
    "missing_discount": 1000,
    "negative_units": 200,
}

# ---------------------------------------------------------------------------
# Expected file schemas (snake_case, after loaders.normalise_columns)
# ---------------------------------------------------------------------------
SALES_COLS = ["store", "date", "open", "category_id", "promo", "discount_pct",
              "demand_eur", "units_demand"]
INVENTORY_COLS = ["store", "date", "category_id", "stock_start", "units_delivered",
                  "units_demand", "units_sold", "stock_end", "is_stockout"]
WEATHER_COLS = ["state", "date", "temp_c", "rain_mm", "is_rainy"]
SYNTHETIC_RAW_COLS = sorted(set(SALES_COLS) | set(INVENTORY_COLS) | set(WEATHER_COLS))

SCHEMAS = {
    "synthetic/category_master.csv": list(CATEGORY_TABLE.columns),
    "synthetic/sales_category_daily.parquet": SALES_COLS,
    "synthetic/weather_daily.parquet": WEATHER_COLS,
    "synthetic/supplier.csv": ["supplier_id", "category_id", "lead_time_mean_days",
                               "lead_time_std_days", "late_delivery_prob"],
    "synthetic/inventory_daily.parquet": INVENTORY_COLS,
    "synthetic/sales_synthetic_raw.parquet": SYNTHETIC_RAW_COLS,
    "synthetic/injected_errors.csv": ["error_type", "rows_affected", "description"],
    "processed/rossmann_clean.parquet": ["store", "date", "sales", "open", "promo"],
    "processed/sales_clean.parquet": SYNTHETIC_RAW_COLS,
    "processed/cleaning_log.csv": ["step", "problem", "rule", "rows_affected",
                                   "value_before", "value_after", "reason"],
}

# ---------------------------------------------------------------------------
# Frozen Kaggle benchmarks (computed from data/raw/train.csv, open days only).
# Used when train.csv is not available; otherwise recomputed live.
# ---------------------------------------------------------------------------
KAGGLE_BENCHMARKS = {
    "dow_index": {0: 1.181, 1: 1.019, 2: 0.967, 3: 0.973, 4: 1.017, 5: 0.845, 6: 1.182},
    "promo_uplift": 0.388,
    "december_index": 1.238,          # mean Dec sales / mean sales (open days)
    "saturday_weekday_ratio": 0.819,
    "acf_open_daily_mean": {1: 0.429, 7: 0.152, 14: 0.581, 28: 0.481},
    "store_cv_median": 0.264,
    "skewness": 1.594,
    "p99_p50": 2.793,
    "diff_std_ratio_median": 1.04,
}


# ---------------------------------------------------------------------------
# Realism thresholds. Each check: PASS inside `pass`, WARN inside `warn`, else FAIL.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Thresholds:
    # comparison with Kaggle
    dow_index_max_abs_diff_pass: float = 0.08
    dow_index_max_abs_diff_warn: float = 0.15
    dow_corr_pass: float = 0.95
    promo_uplift_rel_diff_pass: float = 0.25      # |syn/kaggle - 1|
    promo_uplift_rel_diff_warn: float = 0.50
    december_index_abs_diff_pass: float = 0.05
    december_index_abs_diff_warn: float = 0.12
    acf_abs_diff_pass: float = 0.15
    acf_abs_diff_warn: float = 0.30
    # categories
    share_abs_diff_pass: float = 0.02
    share_abs_diff_warn: float = 0.04
    monthly_share_std_pass: float = 0.02          # stability of each category share
    monthly_share_std_warn: float = 0.04
    # weather
    weather_corr_min_pass: float = 0.10
    # stockouts (share of open store-category-days)
    stockout_pass: tuple = (0.02, 0.08)
    stockout_warn: tuple = (0.005, 0.15)
    # distribution / artifacts
    cv_ratio_pass: tuple = (0.8, 2.0)             # synthetic CV / Kaggle store CV
    cv_ratio_warn: tuple = (0.6, 3.0)
    zero_open_share_pass: float = 0.01            # zero demand on open days
    zero_open_share_warn: float = 0.05
    flatline_run_days: int = 7
    flatline_share_pass: float = 0.001
    flatline_share_warn: float = 0.01
    spike_robust_z: float = 10.0
    spike_share_pass: float = 0.001
    spike_share_warn: float = 0.005
    smooth_ratio_min_pass: float = 0.5            # diff-std/level-std, Kaggle median ~1.04
    sum_match_tol_eur: float = 1.0
    sum_match_share_pass: float = 0.999
    temp_range: tuple = (-10.0, 35.0)
    temp_range_warn: tuple = (-20.0, 40.0)


THRESHOLDS = Thresholds()


@dataclass
class RunConfig:
    raw_dir: Path = DEFAULT_RAW_DIR
    processed_dir: Path = DEFAULT_PROCESSED_DIR
    synthetic_dir: Path = DEFAULT_SYNTHETIC_DIR
    figures_dir: Path = DEFAULT_FIGURES_DIR
    report_path: Path = DEFAULT_REPORT_PATH
    dry_run: bool = False
    sample_stores: int | None = None
    skip_kaggle: bool = False
    extra: dict = field(default_factory=dict)
