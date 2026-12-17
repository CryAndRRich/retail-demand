"""Member 3 - join sales + inventory + weather into one table and add the planned errors.

Input  (data/synthetic/): sales_category_daily.parquet, inventory_daily.parquet,
                          weather_daily.parquet (Member 1), data/raw/store_states.csv
Output (data/synthetic/): sales_synthetic_raw.parquet, injected_errors.csv

If weather_daily.parquet does not exist yet, a placeholder weather table is used so
the other members can start. Run the script again when the real weather file arrives.

Run from the repo root:  python data_generation/merge.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SYN = ROOT / "data" / "synthetic"

KEY = ["store", "date", "category_id"]
OUTPUT_COLS = ["store", "date", "state", "category_id", "open", "promo", "discount_pct",
               "demand_eur", "units_demand", "stock_start", "units_delivered", "units_sold",
               "stock_end", "is_stockout", "temp_c", "rain_mm", "is_rainy"]

ERRORS = {
    "duplicate_row": (1000, "Exact copy of a row, placed next to the original"),
    "category_label": (2000, "category_id written as 'Baby Care', 'baby care ' or 'BABY_CARE' "
                             "instead of 'baby_care' (one third each)"),
    "missing_day": (500, "Store x category x day row removed (open days only)"),
    "missing_discount": (1000, "discount_pct empty on an open promo day"),
    "negative_units": (200, "units_sold written with a minus sign (open days with units_sold > 0)"),
}


def placeholder_weather(states: list[str], dates: pd.Series) -> pd.DataFrame:
    """Temporary weather until Member 1's weather_daily.parquet arrives."""
    rng = np.random.default_rng(SEED)
    days = pd.to_datetime(pd.Series(sorted(dates.unique())))
    doy = days.dt.dayofyear.to_numpy()
    out = []
    for state in sorted(states):
        temp = 9.5 + 9.5 * np.sin(2 * np.pi * (doy - 110) / 365.25) + rng.normal(0, 2.5, len(days))
        p_rain = 0.40 + 0.10 * np.sin(2 * np.pi * (doy - 200) / 365.25)
        rain = np.where(rng.random(len(days)) < p_rain, rng.gamma(1.5, 3.0, len(days)), 0.0)
        out.append(pd.DataFrame({"state": state, "date": days.dt.strftime("%Y-%m-%d"),
                                 "temp_c": temp.round(1), "rain_mm": rain.round(1)}))
    w = pd.concat(out, ignore_index=True)
    w["is_rainy"] = (w["rain_mm"] > 1).astype(np.int8)
    return w


def load_weather(states: list[str], dates: pd.Series) -> tuple[pd.DataFrame, bool]:
    path = SYN / "weather_daily.parquet"
    if not path.exists():
        print("WARNING: weather_daily.parquet not found - using placeholder weather")
        return placeholder_weather(states, dates), False
    w = pd.read_parquet(path)
    w["date"] = pd.to_datetime(w["date"]).dt.strftime("%Y-%m-%d")
    return w[["state", "date", "temp_c", "rain_mm", "is_rainy"]], True


def merge_all() -> tuple[pd.DataFrame, bool]:
    sales = pd.read_parquet(SYN / "sales_category_daily.parquet")
    inv = pd.read_parquet(SYN / "inventory_daily.parquet")
    states = pd.read_csv(RAW / "store_states.csv").rename(columns={"Store": "store",
                                                                    "State": "state"})
    weather, real_weather = load_weather(states["state"].unique().tolist(), sales["date"])

    inv = inv.rename(columns={"units_demand": "units_demand_inv"})
    df = sales.merge(inv, on=KEY, how="left", validate="1:1")
    assert df["stock_start"].notna().all(), "sales rows without inventory"
    assert (df["units_demand"] == df["units_demand_inv"]).all(), "units_demand differs"
    df = df.merge(states, on="store", how="left", validate="m:1")
    assert df["state"].notna().all(), "store without state"
    df = df.merge(weather, on=["state", "date"], how="left", validate="m:1")
    assert df["temp_c"].notna().all(), "weather missing for some state-days"
    return df[OUTPUT_COLS], real_weather


def inject_errors(clean: pd.DataFrame, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add exactly the planned errors. Each error hits different rows, so counts stay exact."""
    rng = np.random.default_rng(seed)
    df = clean.copy()
    df["category_id"] = df["category_id"].astype(object)
    used = np.zeros(len(df), dtype=bool)

    def pick(mask: np.ndarray, n: int) -> np.ndarray:
        idx = rng.choice(np.flatnonzero(mask & ~used), n, replace=False)
        used[idx] = True
        return np.sort(idx)

    n = {k: v[0] for k, v in ERRORS.items()}
    open_ = df["open"].to_numpy() == 1

    drop = pick(open_, n["missing_day"])
    idx = pick(open_ & (df["promo"].to_numpy() == 1), n["missing_discount"])
    df.loc[idx, "discount_pct"] = np.nan
    idx = pick(open_ & (df["units_sold"].to_numpy() > 0), n["negative_units"])
    df.loc[idx, "units_sold"] = -df.loc[idx, "units_sold"]
    idx = pick(np.ones(len(df), dtype=bool), n["category_label"])
    variants = [lambda c: c.replace("_", " ").title(),
                lambda c: c.replace("_", " ") + " ",
                lambda c: c.upper()]
    df.loc[idx, "category_id"] = [variants[i % 3](c)
                                  for i, c in enumerate(df.loc[idx, "category_id"])]
    dup = pick(np.ones(len(df), dtype=bool), n["duplicate_row"])

    df["_order"] = np.arange(len(df), dtype=float)
    copies = df.loc[dup].assign(_order=lambda x: x["_order"] + 0.5)
    df = pd.concat([df.drop(index=drop), copies]).sort_values("_order")
    df = df.drop(columns="_order").reset_index(drop=True)

    log = pd.DataFrame({"error_type": list(ERRORS),
                        "rows_affected": [v[0] for v in ERRORS.values()],
                        "description": [v[1] for v in ERRORS.values()]})
    return df, log


def check_errors(clean: pd.DataFrame, raw: pd.DataFrame) -> None:
    """Count every error type again from the output file."""
    cats = set(clean["category_id"])
    found = {
        "duplicate_row": int(raw.duplicated().sum()),
        "category_label": int((~raw["category_id"].isin(cats)).sum()),
        "missing_day": len(clean) - len(raw.drop_duplicates()),
        "missing_discount": int(raw["discount_pct"].isna().sum()),
        "negative_units": int((raw["units_sold"] < 0).sum()),
    }
    for err, (n, _) in ERRORS.items():
        assert found[err] == n, f"{err}: {found[err]} != {n}"
    assert len(raw) == len(clean) - ERRORS["missing_day"][0] + ERRORS["duplicate_row"][0]
    print("errors check OK:", found)


if __name__ == "__main__":
    clean, real_weather = merge_all()
    assert not clean.duplicated(KEY).any() and clean["discount_pct"].notna().all()
    assert (clean[["units_sold", "stock_start", "stock_end"]] >= 0).all().all()
    print("merged:", len(clean), "rows,", clean.shape[1], "columns,",
          "real weather" if real_weather else "placeholder weather")

    raw, log = inject_errors(clean)
    check_errors(clean, raw)
    raw.to_parquet(SYN / "sales_synthetic_raw.parquet", index=False)
    log.to_csv(SYN / "injected_errors.csv", index=False)
    print("saved", len(raw), "rows to", SYN / "sales_synthetic_raw.parquet")
