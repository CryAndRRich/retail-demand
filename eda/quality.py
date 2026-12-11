"""Data quality and schema validation.

Every check returns one row with: dataset, dimension (lecture 4.1: accuracy,
completeness, consistency, timeliness, validity, uniqueness, integrity), check,
rows_affected, status and a short detail. Member 4 only *reports* problems;
fixing them is Member 5's job (hand-off via the findings list).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .loaders import normalise_category_label, validate_schema

COLUMNS = ["dataset", "dimension", "check", "rows_affected", "total_rows",
           "pct", "status", "detail"]


class _Collector:
    def __init__(self, dataset: str, total_rows: int):
        self.dataset, self.total, self.rows = dataset, total_rows, []

    def add(self, dimension: str, check: str, n: int, status: str | None = None,
            detail: str = "", total: int | None = None, expected: int | None = None):
        total = self.total if total is None else total
        n = int(n)
        if status is None:
            if expected is not None:
                status = "PASS" if n == expected else "WARN"
            else:
                status = "PASS" if n == 0 else "WARN"
        if expected is not None:
            detail = f"{detail} (expected {expected:,})".strip()
        self.rows.append({
            "dataset": self.dataset, "dimension": dimension, "check": check,
            "rows_affected": n, "total_rows": int(total),
            "pct": round(100 * n / total, 4) if total else np.nan,
            "status": status, "detail": detail,
        })


def _date_gaps(df: pd.DataFrame, full_range: pd.DatetimeIndex) -> pd.DataFrame:
    """Per store: number of missing days and the missing date blocks."""
    n_full = len(full_range)
    counts = df.groupby("store")["date"].nunique()
    short = counts[counts < n_full]
    rows = []
    for store in short.index:
        have = pd.DatetimeIndex(df.loc[df["store"] == store, "date"].unique())
        missing = full_range.difference(have)
        if len(missing) == 0:
            continue
        blocks = (missing.to_series().diff() != pd.Timedelta(days=1)).cumsum()
        for _, blk in missing.to_series().groupby(blocks.values):
            rows.append({"store": store, "gap_start": blk.min(), "gap_end": blk.max(),
                         "gap_days": len(blk)})
    return pd.DataFrame(rows, columns=["store", "gap_start", "gap_end", "gap_days"])


# ---------------------------------------------------------------------------
# Kaggle raw data
# ---------------------------------------------------------------------------
def check_kaggle(raw) -> tuple[pd.DataFrame, dict]:
    """Quality checks for train/test/store/store_states. Returns (table, extras)."""
    extras: dict = {}
    out: list[dict] = []

    st, ss = raw.store, raw.store_states
    c = _Collector("store.csv", len(st))
    for col in st.columns:
        n = st[col].isna().sum()
        if n:
            c.add("completeness", f"missing `{col}`", n, "INFO" if col.startswith("promo2") or
                  col.startswith("promo_interval") else "WARN")
    c.add("uniqueness", "duplicate `store`", st["store"].duplicated().sum(), status=None)
    p2_empty = (st["promo2"] == 0) & st["promo2_since_week"].isna()
    c.add("consistency", "Promo2 fields empty when promo2 = 0 (expected, not an error)",
          p2_empty.sum(), "INFO")
    p2_bad = (st["promo2"] == 1) & st["promo2_since_week"].isna()
    c.add("consistency", "Promo2 = 1 but Promo2 fields empty", p2_bad.sum())
    old = st["competition_open_since_year"].lt(1990)
    c.add("validity", "competition_open_since_year < 1990",
          old.sum(), detail=", ".join(map(str, st.loc[old, "competition_open_since_year"]
                                          .astype(int).tolist())))
    sept = st["promo_interval"].astype("string").str.contains("Sept", na=False)
    c.add("consistency", "'Sept' instead of 'Sep' in promo_interval", sept.sum())
    c.add("validity", "competition_distance <= 0",
          (st["competition_distance"] <= 0).sum())
    out += c.rows

    c = _Collector("store_states.csv", len(ss))
    c.add("uniqueness", "duplicate `store`", ss["store"].duplicated().sum())
    c.add("integrity", "stores in store.csv without a state",
          (~st["store"].isin(ss["store"])).sum(), total=len(st))
    c.add("validity", f"number of state codes (expected {C.N_STATES})",
          ss["state"].nunique(), "PASS" if ss["state"].nunique() == C.N_STATES else "WARN",
          detail=", ".join(sorted(ss["state"].unique())), total=ss["state"].nunique())
    out += c.rows

    for name, df in (("train.csv", raw.train), ("test.csv", raw.test)):
        if df is None:
            out.append({"dataset": name, "dimension": "completeness", "check": "file present",
                        "rows_affected": 0, "total_rows": 0, "pct": np.nan,
                        "status": "WARN", "detail": "file not found"})
            continue
        c = _Collector(name, len(df))
        for col in df.columns:
            n = df[col].isna().sum()
            if n:
                c.add("completeness", f"missing `{col}`", n,
                      detail=f"stores: {sorted(df.loc[df[col].isna(), 'store'].unique().tolist())}")
        c.add("uniqueness", "duplicate (store, date)",
              df.duplicated(["store", "date"]).sum())
        c.add("integrity", "store not in store.csv", (~df["store"].isin(st["store"])).sum())
        c.add("integrity", "store not in store_states.csv",
              (~df["store"].isin(ss["store"])).sum())
        c.add("validity", "unparseable date", df["date"].isna().sum())
        dow = df["date"].dt.day_of_week + 1
        c.add("consistency", "day_of_week does not match date", (dow != df["day_of_week"]).sum())
        c.add("validity", "open not in {0, 1}",
              (~df["open"].isin([0, 1]) & df["open"].notna()).sum())
        sh = df["state_holiday"].astype("string")
        c.add("validity", "state_holiday not in {0, a, b, c}",
              (~sh.isin(["0", "a", "b", "c"])).sum(),
              detail="raw CSV mixes numeric 0 and text '0'; read as text here")
        if "sales" in df.columns:
            c.add("validity", "negative sales", (df["sales"] < 0).sum())
            c.add("validity", "negative customers", (df["customers"] < 0).sum())
            c.add("consistency", "closed (open = 0) but sales > 0",
                  ((df["open"] == 0) & (df["sales"] > 0)).sum())
            c.add("consistency", "closed days with sales = 0 (not real demand)",
                  ((df["open"] == 0) & (df["sales"] == 0)).sum(), "INFO")
            c.add("accuracy", "open (open = 1) but sales = 0",
                  ((df["open"] == 1) & (df["sales"] == 0)).sum())
            c.add("consistency", "sales > 0 but customers = 0",
                  ((df["sales"] > 0) & (df["customers"] == 0)).sum())
            full = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
            gaps = _date_gaps(df, full)
            extras["train_date_gaps"] = gaps
            n_stores = gaps["store"].nunique()
            top = (gaps.groupby(["gap_start", "gap_end"]).size()
                   .sort_values(ascending=False).head(3))
            desc = "; ".join(f"{a:%Y-%m-%d}..{b:%Y-%m-%d}: {n} stores"
                             for (a, b), n in top.items())
            c.add("completeness", "stores with missing dates (timeliness/continuity)",
                  n_stores, total=df["store"].nunique(), detail=desc)
            c.add("completeness", "missing store-days in total",
                  gaps["gap_days"].sum(), total=df["store"].nunique() * len(full))
        out += c.rows

    return pd.DataFrame(out, columns=COLUMNS), extras


# ---------------------------------------------------------------------------
# Synthetic / processed category data
# ---------------------------------------------------------------------------
def check_category_table(df: pd.DataFrame, dataset: str, stage: str,
                         file_key: str, reference_days: pd.DataFrame | None = None,
                         injected: pd.DataFrame | None = None) -> pd.DataFrame:
    """Checks for sales_synthetic_raw (stage='raw') or sales_clean (stage='clean').

    In the raw stage the planned errors are expected, so counts are compared with
    the WORK_SPLIT error table. In the clean stage every problem must be 0.
    """
    c = _Collector(dataset, len(df))
    clean = stage == "clean"

    def expect(err: str) -> int | None:
        if clean:
            return 0
        if injected is not None and err in set(injected["error_type"]):
            return int(injected.loc[injected["error_type"] == err, "rows_affected"].iloc[0])
        return C.INJECTED_ERRORS.get(err)

    sch = validate_schema(df, file_key)
    c.add("validity", "schema: missing columns", len(sch["missing_columns"]),
          "FAIL" if sch["missing_columns"] else "PASS",
          detail=", ".join(sch["missing_columns"]) or "all expected columns present",
          total=len(C.SCHEMAS[file_key]))
    for col in df.columns:
        n = df[col].isna().sum()
        if n and col != "discount_pct":
            c.add("completeness", f"missing `{col}`", n, "FAIL" if clean else "WARN")

    # duplicates: exact copies, then key duplicates
    key = ["store", "date", "category_id"]
    n_dup = df.duplicated().sum()
    c.add("uniqueness", "duplicate_row (exact copies)", n_dup, expected=expect("duplicate_row"),
          status="FAIL" if clean and n_dup else None)

    raw_labels = df["category_id"].astype("string")
    bad_label = ~raw_labels.isin(C.CATEGORIES)
    fixable = bad_label & normalise_category_label(raw_labels).isin(C.CATEGORIES)
    c.add("consistency", "category_label (non-canonical spelling)", bad_label.sum(),
          expected=expect("category_label"), status="FAIL" if clean and bad_label.sum() else None,
          detail=f"{fixable.sum():,} fixable by normalising; variants: "
                 + ", ".join(repr(v) for v in raw_labels[bad_label].value_counts().index[:6]))
    norm = df.assign(category_id=normalise_category_label(raw_labels))
    unknown = ~norm["category_id"].isin(C.CATEGORIES)
    c.add("integrity", "unknown category after normalising", unknown.sum(),
          "FAIL" if unknown.sum() else "PASS")
    key_dup = norm.duplicated(key).sum() - norm.duplicated().sum()
    c.add("uniqueness", "duplicate key (store, date, category) with different values",
          key_dup, "FAIL" if key_dup else "PASS")

    # missing days: compare with the store-day grid
    if reference_days is not None:
        grid = len(reference_days) * len(C.CATEGORIES)
        present = norm.drop_duplicates(key)
        present = present.merge(reference_days[["store", "date"]], on=["store", "date"])
        n_missing = grid - len(present)
        c.add("completeness", "missing_day (store x category x day rows absent)",
              n_missing, expected=expect("missing_day"), total=grid,
              status="FAIL" if clean and n_missing else None)

    if {"promo", "discount_pct"} <= set(df.columns):
        miss_disc = (df["promo"] == 1) & df["discount_pct"].isna()
        c.add("completeness", "missing_discount (empty discount_pct on promo day)",
              miss_disc.sum(), expected=expect("missing_discount"),
              status="FAIL" if clean and miss_disc.sum() else None)
        c.add("consistency", "discount_pct > 0 on a non-promo day",
              ((df["promo"] == 0) & (df["discount_pct"] > 0)).sum())
        c.add("validity", "discount_pct outside [0, 100]",
              ((df["discount_pct"] < 0) | (df["discount_pct"] > 100)).sum(), )

    neg = pd.Series(False, index=df.index)
    for col in ("units_sold", "units_demand"):
        if col in df.columns:
            neg |= df[col] < 0
    c.add("validity", "negative_units (units_sold or units_demand < 0)", neg.sum(),
          expected=expect("negative_units"), status="FAIL" if clean and neg.sum() else None)
    if "demand_eur" in df.columns:
        c.add("validity", "negative demand_eur", (df["demand_eur"] < 0).sum())
    for col in ("stock_start", "stock_end"):
        if col in df.columns:
            c.add("validity", f"negative `{col}`", (df[col] < 0).sum())

    if "open" in df.columns:
        closed_pos = (df["open"] == 0) & ((df.get("demand_eur", 0) > 0) |
                                         (df.get("units_demand", 0) > 0))
        c.add("consistency", "closed (open = 0) but demand > 0", closed_pos.sum(),
              "FAIL" if closed_pos.sum() else "PASS")
        if "units_sold" in df.columns:
            c.add("consistency", "closed (open = 0) but units_sold > 0",
                  ((df["open"] == 0) & (df["units_sold"] > 0)).sum())

    if {"units_sold", "units_demand"} <= set(df.columns):
        c.add("consistency", "units_sold > units_demand",
              (df["units_sold"] > df["units_demand"]).sum())
    if {"is_stockout", "units_sold", "units_demand"} <= set(df.columns):
        valid = df["units_sold"] >= 0  # injected negative units are counted elsewhere
        flag = df["is_stockout"] == 1
        short = df["units_sold"] < df["units_demand"]
        c.add("consistency", "is_stockout flag disagrees with units_sold < units_demand",
              ((flag != short) & valid).sum())
    inv = {"stock_start", "units_delivered", "units_sold", "stock_end"}
    if inv <= set(df.columns):
        ok = df["units_sold"] >= 0  # rows with injected negative units break the balance
        # stock_start may be recorded before (A) or after (B) the day's delivery
        bal_a = (df["stock_start"] + df["units_delivered"] - df["units_sold"]
                 - df["stock_end"]).abs() <= 0.5
        bal_b = (df["stock_start"] - df["units_sold"] - df["stock_end"]).abs() <= 0.5
        conv = ("stock_start before delivery: start + delivered - sold = end"
                if (bal_a & ok).mean() >= (bal_b & ok).mean() else
                "stock_start after delivery: start - sold = end")
        c.add("accuracy", "stock balance does not hold (either convention)",
              (~(bal_a | bal_b) & ok).sum(), detail=f"convention found: {conv}")
    if {"demand_eur", "units_demand"} <= set(df.columns):
        price = norm["category_id"].map(C.CATEGORY_TABLE.set_index("category_id")
                                        ["avg_unit_price_eur"])
        expected_units = (df["demand_eur"] / price).round()
        off = (expected_units - df["units_demand"]).abs() > 1
        c.add("accuracy", "units_demand != round(demand_eur / avg_unit_price_eur)",
              (off & (df["units_demand"] >= 0)).sum())
    if "temp_c" in df.columns:
        lo, hi = C.THRESHOLDS.temp_range_warn
        c.add("validity", f"temp_c outside [{lo}, {hi}] °C",
              ((df["temp_c"] < lo) | (df["temp_c"] > hi)).sum())
    if {"rain_mm", "is_rainy"} <= set(df.columns):
        c.add("validity", "negative rain_mm", (df["rain_mm"] < 0).sum())
        c.add("consistency", "is_rainy != (rain_mm > 1)",
              ((df["rain_mm"] > 1).astype(int) != df["is_rainy"]).sum())
    return pd.DataFrame(c.rows, columns=COLUMNS)


def check_category_master(cm: pd.DataFrame) -> pd.DataFrame:
    c = _Collector("category_master.csv", len(cm))
    sch = validate_schema(cm, "synthetic/category_master.csv")
    c.add("validity", "schema: missing columns", len(sch["missing_columns"]),
          "FAIL" if sch["missing_columns"] else "PASS",
          detail=", ".join(sch["missing_columns"]))
    if "avg_unit_price_eur" in cm.columns:
        c.add("validity", "avg_unit_price_eur <= 0 (zero/negative price)",
              (cm["avg_unit_price_eur"] <= 0).sum(), "FAIL"
              if (cm["avg_unit_price_eur"] <= 0).any() else "PASS")
        merged = cm.merge(C.CATEGORY_TABLE, on="category_id", suffixes=("", "_ref"))
        diff = sum((merged[col] != merged[f"{col}_ref"]).sum()
                   for col in C.CATEGORY_TABLE.columns if col != "category_id"
                   and col in cm.columns)
        c.add("consistency", "values differ from WORK_SPLIT category table", diff)
    if "sales_share" in cm.columns:
        tot = cm["sales_share"].sum()
        c.add("validity", "sales_share does not sum to 1", int(abs(tot - 1) > 1e-6),
              detail=f"sum = {tot:.4f}", total=1)
    return pd.DataFrame(c.rows, columns=COLUMNS)


def check_weather(w: pd.DataFrame) -> pd.DataFrame:
    c = _Collector("weather_daily.parquet", len(w))
    expected = C.N_STATES * C.N_DAYS
    c.add("completeness", f"rows vs {C.N_STATES} states x {C.N_DAYS} days",
          abs(len(w) - expected), total=expected)
    c.add("uniqueness", "duplicate (state, date)", w.duplicated(["state", "date"]).sum())
    lo, hi = C.THRESHOLDS.temp_range
    c.add("validity", f"temp_c outside Germany range [{lo}, {hi}] °C",
          ((w["temp_c"] < lo) | (w["temp_c"] > hi)).sum(),
          detail=f"observed {w['temp_c'].min():.1f} .. {w['temp_c'].max():.1f} °C")
    return pd.DataFrame(c.rows, columns=COLUMNS)


def check_rossmann_clean(df: pd.DataFrame) -> pd.DataFrame:
    c = _Collector("rossmann_clean.parquet", len(df))
    sch = validate_schema(df, "processed/rossmann_clean.parquet")
    c.add("validity", "schema: missing columns", len(sch["missing_columns"]),
          "FAIL" if sch["missing_columns"] else "PASS", detail=", ".join(sch["missing_columns"]))
    c.add("uniqueness", "duplicate (store, date)", df.duplicated(["store", "date"]).sum(),
          status="FAIL" if df.duplicated(["store", "date"]).any() else "PASS")
    optional = ("promo2_since", "promo_interval", "competition_open_since")
    for col in df.columns:
        n = df[col].isna().sum()
        if n:
            c.add("completeness", f"missing `{col}`", n,
                  "INFO" if col.startswith(optional) else "WARN",
                  detail="allowed: field is empty when the store has no Promo2 / "
                         "unknown competitor date" if col.startswith(optional) else "")
    if "sales" in df.columns:
        c.add("validity", "negative sales", (df["sales"] < 0).sum(),
              "FAIL" if (df["sales"] < 0).any() else "PASS")
        c.add("consistency", "open = 1 and sales = 0 still present",
              ((df["open"] == 1) & (df["sales"] == 0)).sum())
    if "state_holiday" in df.columns:
        n_types = df["state_holiday"].map(type).nunique()
        c.add("consistency", "state_holiday has mixed Python types", int(n_types > 1),
              total=1)
    return pd.DataFrame(c.rows, columns=COLUMNS)


def compare_with_injected(quality: pd.DataFrame, injected: pd.DataFrame | None) -> pd.DataFrame:
    """Side-by-side: errors Member 3 says were injected vs what the EDA detects."""
    rows = []
    found = {
        "duplicate_row": "duplicate_row",
        "category_label": "category_label",
        "missing_day": "missing_day",
        "missing_discount": "missing_discount",
        "negative_units": "negative_units",
    }
    for err, prefix in found.items():
        hit = quality[quality["check"].str.startswith(prefix)]
        n_found = int(hit["rows_affected"].iloc[0]) if len(hit) else np.nan
        n_inj = C.INJECTED_ERRORS[err]
        if injected is not None and err in set(injected["error_type"]):
            n_inj = int(injected.loc[injected["error_type"] == err, "rows_affected"].iloc[0])
        rows.append({"error_type": err, "injected": n_inj, "detected_by_eda": n_found,
                     "status": "PASS" if n_found == n_inj else "WARN"})
    return pd.DataFrame(rows)
