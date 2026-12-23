"""Author: Pham Trung Hieu"""

import numpy as np
import pandas as pd

from retail_demand.config import (CATEGORIES, CATEGORY_TABLE, DISCOUNT_RANGE, INTERIM, KEY, PRICE,
                                  PROCESSED, SYNTHETIC_COLS, TABLES)
from retail_demand.data.clean_sales import LOG_COLS
from retail_demand.plots import CATEGORY_COLORS, GOOD, GREY, MAIN, plt, save

INVENTORY = ["stock_start", "units_delivered", "units_sold", "stock_end", "is_stockout"]
WEATHER = ["temp_c", "rain_mm", "is_rainy"]
FLAGS = ["inventory_missing", "discount_imputed", "units_sold_fixed", "label_fixed"]
SENSITIVITY = dict(zip(CATEGORY_TABLE["category_id"], CATEGORY_TABLE["promo_sensitivity"]))


def load_raw():
    df = pd.read_parquet(INTERIM / "sales_synthetic_raw.parquet")
    df["date"] = pd.to_datetime(df["date"])
    df["state"] = df["state"].astype("category")
    return df


def fix_duplicates(df):
    duplicated = df.duplicated()
    return df[~duplicated].reset_index(drop=True), int(duplicated.sum())


def normalise_label(labels):
    return labels.astype(str).str.strip().str.lower().str.replace(r"[\s\-]+", "_", regex=True)


def fix_labels(df):
    labels = pd.Series(df["category_id"].unique())
    new = df["category_id"].map(dict(zip(labels, normalise_label(labels))))
    df = df.assign(category_id=new, label_fixed=(new != df["category_id"]).astype("int8"))
    bad = ~df["category_id"].isin(CATEGORIES)
    out = df[~bad].reset_index(drop=True)
    out["category_id"] = pd.Categorical(out["category_id"], categories=sorted(CATEGORIES))
    return out, int(out["label_fixed"].sum()), df[bad]


def discount_medians(df):
    promo = df[(df["promo"] == 1) & df["discount_pct"].notna()]
    by_store = promo.groupby(["store", "category_id"], observed=True)["discount_pct"].median()
    by_cat = promo.groupby("category_id", observed=True)["discount_pct"].median()
    return by_store, by_cat


def impute_discount(rows, medians):
    by_store, by_cat = medians
    keys = pd.MultiIndex.from_frame(rows[["store", "category_id"]].astype({"category_id": str}))
    value = by_store.reindex(keys).to_numpy()
    return np.where(np.isnan(value), rows["category_id"].map(by_cat).astype(float), value)


def in_discount_range(df):
    low = df["category_id"].map(lambda category: DISCOUNT_RANGE[SENSITIVITY[category]][0]).astype(float)
    high = df["category_id"].map(lambda category: DISCOUNT_RANGE[SENSITIVITY[category]][1]).astype(float)
    return df["discount_pct"].between(low, high)


def fix_missing_discount(df):
    miss = df["discount_pct"].isna()
    promo = miss & (df["promo"] == 1)
    df["discount_imputed"] = miss.astype("int8")
    df.loc[promo, "discount_pct"] = impute_discount(df[promo], discount_medians(df))
    df.loc[miss & (df["promo"] == 0), "discount_pct"] = 0.0
    assert in_discount_range(df[promo]).all(), "imputed discount outside the category range"
    return df, int(miss.sum())


def fix_negative_units(df):
    negative = df["units_sold"] < 0
    fixed = df["units_sold"].abs()
    balanced = df["stock_start"] + df["units_delivered"] - fixed == df["stock_end"]
    df["units_sold_fixed"] = negative.astype("int8")
    df.loc[negative, "units_sold"] = fixed[negative]
    bad = negative & ~balanced
    return df[~bad].reset_index(drop=True), int((negative & balanced).sum()), df[bad]


def fix_missing_days(df, kaggle):
    grid = kaggle[["store", "date", "open", "promo", "sales", "state"]].merge(
        pd.DataFrame({"category_id": CATEGORIES}), how="cross")
    have = pd.MultiIndex.from_frame(df[KEY].astype({"category_id": str}))
    new = grid[~pd.MultiIndex.from_frame(grid[KEY]).isin(have)].copy()
    df["inventory_missing"] = np.int8(0)
    if new.empty:
        return df, 0
    known = df.groupby(["store", "date"])["demand_eur"].sum().rename("known")
    new = new.join(known, on=["store", "date"])
    share = new["category_id"].map(CATEGORY_TABLE.set_index("category_id")["sales_share"])
    rest = new["sales"] - new["known"].fillna(0)
    new["demand_eur"] = np.floor(rest * share / share.groupby([new.store, new.date]).transform("sum"))
    first = ~new.duplicated(["store", "date"])
    left = rest - new.groupby(["store", "date"])["demand_eur"].transform("sum")
    new.loc[first, "demand_eur"] += left[first]
    assert (new["demand_eur"] >= 0).all(), "Kaggle Sales smaller than the known categories"
    new["units_demand"] = np.rint(new["demand_eur"] / new["category_id"].map(PRICE))
    weather = df[["state", "date"] + WEATHER].drop_duplicates().astype({"state": str})
    assert not weather.duplicated(["state", "date"]).any(), "two weathers for one state-date"
    weather = weather.set_index(["state", "date"])
    new = new.join(weather, on=["state", "date"])
    new["discount_pct"] = 0.0
    promo = new["promo"] == 1
    new.loc[promo, "discount_pct"] = impute_discount(new[promo], discount_medians(df))
    new = new.assign(inventory_missing=1, discount_imputed=promo.astype(int), units_sold_fixed=0, label_fixed=0)
    new[INVENTORY] = np.nan
    new = new[SYNTHETIC_COLS + FLAGS]
    out = pd.concat([df, new], ignore_index=True)
    for col in INVENTORY:
        out[col] = out[col].astype("Int8" if col == "is_stockout" else "Int32")
    return out, len(new)


def stockout_table(df):
    open_rows = df[df["open"] == 1]
    table = open_rows.groupby("category_id", observed=True).agg(open_days=("is_stockout", "count"),
                                                                stockout_days=("is_stockout", "sum"))
    table["stockout_rate_pct"] = (100 * table["stockout_days"] / table["open_days"]).round(2)
    table["zero_sales_stockouts"] = (
        open_rows[open_rows["units_sold"] == 0].groupby("category_id", observed=True)["is_stockout"].sum()
    )
    return table.reset_index()


def finalize(df):
    df["category_id"] = pd.Categorical(df["category_id"], categories=sorted(CATEGORIES))
    df["state"] = df["state"].astype("category")
    df = df.sort_values(KEY, ignore_index=True)
    ints = {"store": "int32", "open": "int8", "promo": "int8", "demand_eur": "int32",
            "units_demand": "int32", "is_rainy": "int8", **dict.fromkeys(FLAGS, "int8")}
    return df.astype(ints)[SYNTHETIC_COLS + FLAGS]


def check_clean(df, kaggle):
    assert not df.duplicated(KEY).any(), "duplicate keys"
    assert df["category_id"].isin(CATEGORIES).all(), "unknown labels"
    nums = ["discount_pct", "demand_eur", "units_demand", "rain_mm"] + INVENTORY
    assert not (df[nums] < 0).any().any(), "negative values"
    promo = df["promo"] == 1
    assert df.loc[promo, "discount_pct"].notna().all() and in_discount_range(df[promo]).all()
    assert (df.loc[~promo, "discount_pct"] == 0).all()
    assert len(df) == 6 * len(kaggle), "row count"
    expected = kaggle.sort_values(["store", "date"])
    assert (df["store"].to_numpy()[::6] == expected["store"].to_numpy()).all()
    assert (df["date"].to_numpy()[::6] == expected["date"].to_numpy()).all()
    sums = df["demand_eur"].to_numpy().reshape(-1, 6).sum(axis=1)
    assert (sums == expected["sales"].to_numpy()).all(), "demand does not add up to Kaggle Sales"
    observed = df[df["inventory_missing"] == 0]
    assert (observed.stock_start + observed.units_delivered - observed.units_sold == observed.stock_end).all()
    print("final checks OK:", f"{len(df):,} rows")


def make_figures(df, check, stock):
    fig, ax = plt.subplots(figsize=(8, 3.2))
    positions = np.arange(len(check))
    ax.bar(positions - 0.2, check["found"], 0.4, color=GREY, label="found in raw")
    ax.bar(positions + 0.2, check["left_after"], 0.4, color=GOOD, label="left after cleaning")
    ax.set(xticks=positions, ylabel="rows", title="B01-B05: errors before / after cleaning")
    ax.set_xticklabels(check["error_type"])
    ax.legend()
    save(fig, "cleaning_04_errors_before_after")

    promo = df[df["promo"] == 1]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    bins = np.arange(4, 31, 0.5)
    ax.hist(promo.loc[promo.discount_imputed == 0, "discount_pct"], bins, density=True, color=GREY,
            label="observed")
    ax.hist(promo.loc[promo.discount_imputed == 1, "discount_pct"], bins, density=True, histtype="step",
            color=MAIN, lw=1.5, label="imputed (store-category median)")
    ax.set(xlabel="discount_pct on promo days", ylabel="density",
           title="B04: imputed discounts stay inside each category range (low 5-10, medium 10-20, high 20-30)")
    ax.legend()
    save(fig, "cleaning_05_discount_imputation")

    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.bar(stock["category_id"].astype(str), stock["stockout_rate_pct"],
           color=[CATEGORY_COLORS[category] for category in stock["category_id"]])
    ax.set(ylabel="% of open days", title="B06: stockout rate per category (rows kept, flag is_stockout)")
    ax.tick_params(axis="x", rotation=20)
    save(fig, "cleaning_06_stockout_rate")


def main():
    kaggle = pd.read_parquet(PROCESSED / "rossmann_clean.parquet",
                             columns=["store", "date", "open", "promo", "sales", "state"])
    raw = load_raw()
    n_raw = len(raw)
    n_labels = raw["category_id"].nunique()
    df, n_dup = fix_duplicates(raw)
    del raw
    df, n_lab, bad_labels = fix_labels(df)
    assert not df.duplicated(KEY).any(), "same key twice after label fix"
    df, n_disc = fix_missing_discount(df)
    df, n_neg, bad_units = fix_negative_units(df)
    n_mid = len(df)
    df, n_day = fix_missing_days(df, kaggle)
    df = finalize(df)
    check_clean(df, kaggle)
    stock = stockout_table(df)

    injected = pd.read_csv(INTERIM / "injected_errors.csv").set_index("error_type")["rows_affected"]
    found = {"duplicate_row": n_dup, "category_label": n_lab, "missing_day": n_day,
             "missing_discount": n_disc, "negative_units": n_neg + len(bad_units)}
    check = pd.DataFrame({"error_type": list(found), "injected": injected.reindex(list(found)).to_numpy(),
                          "found": list(found.values()),
                          "quarantined": [0, len(bad_labels), 0, 0, len(bad_units)], "left_after": 0})
    check["fixed"] = check["found"] - check["quarantined"]
    check["match"] = check["found"] == check["injected"]
    check = check[["error_type", "injected", "found", "fixed", "quarantined", "left_after", "match"]]

    promo_new = int(((df["inventory_missing"] == 1) & (df["discount_imputed"] == 1)).sum())
    rows = [
        ("B01", "duplicate_row", "drop exact duplicate rows", n_dup, n_raw, n_raw - n_dup,
         "a copy adds no information and would double count demand"),
        ("B02", "category_label", "strip, lower, spaces/hyphens -> '_'; unknown -> quarantine", n_lab,
         f"{n_labels} labels", f"{df['category_id'].nunique()} labels",
         "only format differs; no fuzzy mapping between categories"),
        ("B03", "missing_day", "re-insert key; demand = Kaggle Sales - other 5 categories; inventory empty",
         n_day, n_mid, len(df), f"exact cross-source repair; {promo_new} promo rows get imputed discount; "
         "inventory_missing = 1 rows are kept out of stock targets"),
        ("B04", "missing_discount", "median of same store + category on promo days (fallback category)",
         n_disc, f"{n_disc} empty", "0 empty", "discount is planned per store; stays in the category range"),
        ("B05", "negative_units", "abs value if stock balance holds, else quarantine", n_neg,
         f"{n_neg + len(bad_units)} negative", "0 negative", "a sign error; the balance proves the true value"),
        ("B06", "stockout days", "keep rows and is_stockout; exclude from training targets later",
         int(stock["stockout_days"].sum()), int(stock["stockout_days"].sum()), int(stock["stockout_days"].sum()),
         "units_sold is censored on these days; units_demand is the true demand"),
    ]
    log = pd.DataFrame(rows, columns=LOG_COLS)
    path = TABLES / "cleaning_log.csv"
    if path.exists():
        old = pd.read_csv(path)
        log = pd.concat([old[~old["step"].str.startswith("B")], log], ignore_index=True)

    df.to_parquet(PROCESSED / "sales_clean.parquet", index=False)
    log.to_csv(path, index=False)
    check.to_csv(TABLES / "error_check.csv", index=False)
    pd.concat([bad_labels.assign(reason="unknown category"),
               bad_units.assign(reason="stock balance fails")]).to_csv(TABLES / "quarantine.csv", index=False)
    make_figures(df, check, stock)
    print(check.to_string(index=False))
    print(stock.to_string(index=False))
    print(f"saved sales_clean.parquet: {len(df):,} rows")
    return log, check, stock


if __name__ == "__main__":
    main()
