# Owner: Hai
import numpy as np
import pandas as pd

from retail_demand.config import ERRORS, INTERIM, KEY, RAW, SEED, WEATHER_COLS
from retail_demand.config import SYNTHETIC_COLS as OUTPUT_COLS


def load_weather() -> pd.DataFrame:
    w = pd.read_parquet(INTERIM / "weather_daily.parquet")
    w["date"] = pd.to_datetime(w["date"]).dt.strftime("%Y-%m-%d")
    return w[WEATHER_COLS]


def merge_all() -> pd.DataFrame:
    sales = pd.read_parquet(INTERIM / "sales_category_daily.parquet")
    inv = pd.read_parquet(INTERIM / "inventory_daily.parquet")
    states = pd.read_csv(RAW / "store_states.csv").rename(columns={"Store": "store",
                                                                    "State": "state"})
    weather = load_weather()

    inv = inv.rename(columns={"units_demand": "units_demand_inv"})
    df = sales.merge(inv, on=KEY, how="left", validate="1:1")
    assert df["stock_start"].notna().all(), "sales rows without inventory"
    assert (df["units_demand"] == df["units_demand_inv"]).all(), "units_demand differs"
    df = df.merge(states, on="store", how="left", validate="m:1")
    assert df["state"].notna().all(), "store without state"
    df = df.merge(weather, on=["state", "date"], how="left", validate="m:1")
    assert df["temp_c"].notna().all(), "weather missing for some state-days"
    return df[OUTPUT_COLS]


def inject_errors(clean: pd.DataFrame, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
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
    clean = merge_all()
    assert not clean.duplicated(KEY).any() and clean["discount_pct"].notna().all()
    assert (clean[["units_sold", "stock_start", "stock_end"]] >= 0).all().all()
    print("merged:", len(clean), "rows,", clean.shape[1], "columns")

    raw, log = inject_errors(clean)
    check_errors(clean, raw)
    raw.to_parquet(INTERIM / "sales_synthetic_raw.parquet", index=False)
    log.to_csv(INTERIM / "injected_errors.csv", index=False)
    print("saved", len(raw), "rows to", INTERIM / "sales_synthetic_raw.parquet")
