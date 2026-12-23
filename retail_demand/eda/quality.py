"""Author: Le Minh Duc"""

import pandas as pd

from retail_demand.config import N_STATES, RAW, TABLES
from retail_demand.data.clean_sales import snake
from retail_demand.eda.stores import open_days


def read_csv(name):
    df = pd.read_csv(RAW / name, dtype={"StateHoliday": "string"}, low_memory=False)
    df.columns = [snake(col) for col in df.columns]
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    return df


def load_kaggle():
    train, store, states = read_csv("train.csv"), read_csv("store.csv"), read_csv("store_states.csv")
    joined = train.merge(store, on="store", how="left").merge(states, on="store", how="left")
    return joined, train, store, states


def date_gaps(train):
    all_days = pd.date_range(train["date"].min(), train["date"].max())
    rows = []
    for store, group in train.groupby("store"):
        missing = all_days.difference(group["date"])
        if len(missing) == 0:
            continue
        block = (missing.to_series().diff() != pd.Timedelta(days=1)).cumsum()
        for _, gap in missing.to_series().groupby(block.values):
            rows.append({"store": store, "gap_start": gap.min(), "gap_end": gap.max(),
                         "gap_days": len(gap)})
    return pd.DataFrame(rows, columns=["store", "gap_start", "gap_end", "gap_days"])


def quality_profile(train, store, states, test=None):
    rows = []

    def add(dataset, dimension, check, affected, total, status=None, detail=""):
        affected = int(affected)
        rows.append({"dataset": dataset, "dimension": dimension, "check": check,
                     "rows_affected": affected, "pct": round(100 * affected / total, 3),
                     "status": status or ("PASS" if affected == 0 else "WARN"), "detail": detail})

    stores, total = store, len(store)
    add("store.csv", "completeness", "missing competition_distance",
        stores["competition_distance"].isna().sum(), total)
    add("store.csv", "completeness", "missing competition_open_since_month/year",
        stores["competition_open_since_year"].isna().sum(), total)
    add("store.csv", "completeness", "Promo2 fields empty when promo2 = 0 (expected)",
        ((stores["promo2"] == 0) & stores["promo_interval"].isna()).sum(), total, "INFO")
    add("store.csv", "consistency", "promo2 = 1 but Promo2 fields empty",
        ((stores["promo2"] == 1) & stores["promo_interval"].isna()).sum(), total)
    add("store.csv", "consistency", "'Sept' instead of 'Sep' in promo_interval",
        stores["promo_interval"].str.contains("Sept", na=False).sum(), total)
    old = stores["competition_open_since_year"] < 1990
    add("store.csv", "validity", "competition_open_since_year < 1990", old.sum(), total,
        detail=", ".join(str(int(year)) for year in stores.loc[old, "competition_open_since_year"]))
    add("store.csv", "uniqueness", "duplicate store", stores["store"].duplicated().sum(), total)

    add("store_states.csv", "uniqueness", "duplicate store", states["store"].duplicated().sum(),
        len(states))
    add("store_states.csv", "integrity", "stores in store.csv without a state",
        (~stores["store"].isin(states["store"])).sum(), total)
    add("store_states.csv", "validity", f"number of states != {N_STATES}",
        int(states["state"].nunique() != N_STATES), 1)

    sales, total = train, len(train)
    add("train.csv", "completeness", "missing values (any column)", sales.isna().any(axis=1).sum(), total)
    add("train.csv", "uniqueness", "duplicate (store, date)", sales.duplicated(["store", "date"]).sum(), total)
    add("train.csv", "integrity", "store not in store.csv", (~sales["store"].isin(stores["store"])).sum(), total)
    add("train.csv", "validity", "state_holiday not in {0, a, b, c}",
        (~sales["state_holiday"].isin(["0", "a", "b", "c"])).sum(), total,
        detail="raw CSV mixes numeric 0 and text '0'; must be read as text")
    add("train.csv", "validity", "negative sales or customers",
        ((sales["sales"] < 0) | (sales["customers"] < 0)).sum(), total)
    add("train.csv", "consistency", "day_of_week does not match date",
        (sales["date"].dt.day_of_week + 1 != sales["day_of_week"]).sum(), total)
    add("train.csv", "consistency", "closed (open = 0) but sales > 0",
        ((sales["open"] == 0) & (sales["sales"] > 0)).sum(), total)
    add("train.csv", "consistency", "closed days with sales = 0 (not real demand)",
        ((sales["open"] == 0) & (sales["sales"] == 0)).sum(), total, "INFO")
    add("train.csv", "accuracy", "open (open = 1) but sales = 0",
        ((sales["open"] == 1) & (sales["sales"] == 0)).sum(), total)

    gaps = date_gaps(sales)
    top = gaps.groupby(["gap_start", "gap_end"]).size().sort_values(ascending=False).head(2)
    add("train.csv", "timeliness", "stores with missing dates", gaps["store"].nunique(),
        sales["store"].nunique(),
        detail="; ".join(f"{start:%Y-%m-%d}..{end:%Y-%m-%d}: {count} stores" for (start, end), count in top.items()))
    full = sales["store"].nunique() * sales["date"].nunique()
    add("train.csv", "timeliness", "missing store-days in total", gaps["gap_days"].sum(), full)
    if test is not None:
        add("test.csv", "completeness", "missing open", test["open"].isna().sum(), len(test),
            detail="stores " + ", ".join(map(str, test.loc[test["open"].isna(), "store"].unique())))
    return pd.DataFrame(rows)


def overview(df):
    open_rows = open_days(df)
    return {
        "rows": len(df), "stores": int(df["store"].nunique()), "dates": int(df["date"].nunique()),
        "date_min": f"{df['date'].min():%Y-%m-%d}", "date_max": f"{df['date'].max():%Y-%m-%d}",
        "row_meaning": "one store on one day (open or closed)",
        "open_rows": int((df["open"] == 1).sum()), "closed_rows": int((df["open"] == 0).sum()),
        "open_zero_sales_rows": int(((df["open"] == 1) & (df["sales"] == 0)).sum()),
        "mean_sales_open_day": round(float(open_rows["sales"].mean()), 1),
        "median_sales_open_day": float(open_rows["sales"].median()),
        "stores_by_type": df.groupby("store_type")["store"].nunique().to_dict(),
        "stores_by_assortment": df.groupby("assortment")["store"].nunique().to_dict(),
    }


def main():
    _, train, store, states = load_kaggle()
    TABLES.mkdir(parents=True, exist_ok=True)
    quality = quality_profile(train, store, states, read_csv("test.csv"))
    quality.to_csv(TABLES / "kaggle_quality.csv", index=False)
    print(quality[quality["status"] != "PASS"].to_string(index=False))
    print("Wrote", TABLES / "kaggle_quality.csv")


if __name__ == "__main__":
    main()
