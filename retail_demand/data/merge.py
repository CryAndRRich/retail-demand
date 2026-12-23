"""Author: Tran Nam Hai"""

import numpy as np
import pandas as pd

from retail_demand.config import ERRORS, INTERIM, KEY, RAW, SEED, SYNTHETIC_COLS, WEATHER_COLS


def load_weather() -> pd.DataFrame:
    weather = pd.read_parquet(INTERIM / "weather_daily.parquet")
    weather["date"] = pd.to_datetime(weather["date"]).dt.strftime("%Y-%m-%d")
    return weather[WEATHER_COLS]


def merge_all() -> pd.DataFrame:
    sales = pd.read_parquet(INTERIM / "sales_category_daily.parquet")
    inventory = pd.read_parquet(INTERIM / "inventory_daily.parquet")
    states = pd.read_csv(RAW / "store_states.csv").rename(columns={"Store": "store",
                                                                    "State": "state"})
    weather = load_weather()

    inventory = inventory.rename(columns={"units_demand": "units_demand_inv"})
    df = sales.merge(inventory, on=KEY, how="left", validate="1:1")
    assert df["stock_start"].notna().all(), "sales rows without inventory"
    assert (df["units_demand"] == df["units_demand_inv"]).all(), "units_demand differs"
    df = df.merge(states, on="store", how="left", validate="m:1")
    assert df["state"].notna().all(), "store without state"
    df = df.merge(weather, on=["state", "date"], how="left", validate="m:1")
    assert df["temp_c"].notna().all(), "weather missing for some state-days"
    return df[SYNTHETIC_COLS]


def inject_errors(clean: pd.DataFrame, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    df = clean.copy()
    df["category_id"] = df["category_id"].astype(object)
    used = np.zeros(len(df), dtype=bool)

    def pick(mask: np.ndarray, count: int) -> np.ndarray:
        picked = rng.choice(np.flatnonzero(mask & ~used), count, replace=False)
        used[picked] = True
        return np.sort(picked)

    counts = {name: spec[0] for name, spec in ERRORS.items()}
    open_ = df["open"].to_numpy() == 1

    drop = pick(open_, counts["missing_day"])
    picked = pick(open_ & (df["promo"].to_numpy() == 1), counts["missing_discount"])
    df.loc[picked, "discount_pct"] = np.nan
    picked = pick(open_ & (df["units_sold"].to_numpy() > 0), counts["negative_units"])
    df.loc[picked, "units_sold"] = -df.loc[picked, "units_sold"]
    picked = pick(np.ones(len(df), dtype=bool), counts["category_label"])
    variants = [lambda category: category.replace("_", " ").title(),
                lambda category: category.replace("_", " ") + " ",
                lambda category: category.upper()]
    df.loc[picked, "category_id"] = [variants[index % 3](category)
                                     for index, category in enumerate(df.loc[picked, "category_id"])]
    duplicated = pick(np.ones(len(df), dtype=bool), counts["duplicate_row"])

    df["_order"] = np.arange(len(df), dtype=float)
    copies = df.loc[duplicated].assign(_order=lambda frame: frame["_order"] + 0.5)
    df = pd.concat([df.drop(index=drop), copies]).sort_values("_order")
    df = df.drop(columns="_order").reset_index(drop=True)

    log = pd.DataFrame({"error_type": list(ERRORS),
                        "rows_affected": [spec[0] for spec in ERRORS.values()],
                        "description": [spec[1] for spec in ERRORS.values()]})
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
    for error, (expected, _) in ERRORS.items():
        assert found[error] == expected, f"{error}: {found[error]} != {expected}"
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
