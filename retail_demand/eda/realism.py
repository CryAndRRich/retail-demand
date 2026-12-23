"""Author: Le Minh Duc"""

import numpy as np
import pandas as pd

from retail_demand.config import CATEGORIES, INTERIM, KEY, TABLES
from retail_demand.data.clean_synthetic import normalise_label
from retail_demand.eda.quality import load_kaggle
from retail_demand.eda.realism_checks import artifacts, calendar_acf, consistency, distribution, temporal
from retail_demand.eda.realism_drivers import category, inventory, price, shares, weather_checks
from retail_demand.eda.realism_figures import make_figures
from retail_demand.eda.stores import open_days, promo_uplift


def load_synthetic():
    raw = pd.read_parquet(INTERIM / "sales_synthetic_raw.parquet")
    raw["date"] = pd.to_datetime(raw["date"])
    weather = pd.read_parquet(INTERIM / "weather_daily.parquet")
    weather["date"] = pd.to_datetime(weather["date"])
    injected = pd.read_csv(INTERIM / "injected_errors.csv")
    return raw, weather, injected


def injected_vs_detected(raw, train, injected):
    norm = raw.assign(category_id=normalise_label(raw["category_id"]))
    store_days = train.loc[train["store"].isin(raw["store"].unique()), ["store", "date"]]
    present = norm.drop_duplicates(KEY).merge(store_days, on=["store", "date"])
    detected = {
        "duplicate_row": raw.duplicated().sum(),
        "category_label": (~raw["category_id"].isin(CATEGORIES)).sum(),
        "missing_day": len(store_days) * len(CATEGORIES) - len(present),
        "missing_discount": ((raw["promo"] == 1) & raw["discount_pct"].isna()).sum(),
        "negative_units": ((raw["units_sold"] < 0) | (raw["units_demand"] < 0)).sum(),
    }
    out = injected[["error_type", "rows_affected"]].rename(columns={"rows_affected": "injected"})
    out["detected"] = out["error_type"].map(detected).astype(int)
    out["status"] = np.where(out["injected"] == out["detected"], "PASS", "WARN")
    return out


def prepare(raw):
    df = raw.assign(category_id=normalise_label(raw["category_id"])).drop_duplicates()
    df = df[df["category_id"].isin(CATEGORIES) & (df["units_demand"] >= 0) & (df["units_sold"] >= 0)]
    df = df.assign(category_id=pd.Categorical(df["category_id"], categories=CATEGORIES),
                   dow=df["date"].dt.day_of_week, month=df["date"].dt.month)
    return df.reset_index(drop=True)


def kaggle_reference(joined, stores):
    sales = joined[joined["store"].isin(stores)]
    open_rows = open_days(sales)
    mean = open_rows["sales"].mean()
    weekday = open_rows.loc[open_rows["date"].dt.day_of_week < 5, "sales"].mean()
    return {
        "dow_index": open_rows.groupby(open_rows["date"].dt.day_of_week)["sales"].mean() / mean,
        "month_index": open_rows.groupby(open_rows["date"].dt.month)["sales"].mean() / mean,
        "promo_uplift": promo_uplift(open_rows, "sales"),
        "saturday_weekday_ratio": open_rows.loc[open_rows["date"].dt.day_of_week == 5, "sales"].mean() / weekday,
        "acf": calendar_acf(open_rows.groupby("date")["sales"].mean()),
        "store_cv": open_rows.groupby("store")["sales"].agg(lambda values: values.std() / values.mean()).median(),
        "skewness": open_rows["sales"].skew(),
        "p99_p50": open_rows["sales"].quantile(0.99) / open_rows["sales"].median(),
        "diff_std_ratio": open_rows.sort_values("date").groupby("store")["sales"].agg(
            lambda values: values.diff().std() / values.std()).median(),
        "store_day_sales": sales[["store", "date", "sales", "open"]],
    }


def run_checks(df, ref, weather):
    rows = []

    def add(group, check, status, value, benchmark, rule, detail=""):
        rows.append({"group": group, "check": check, "status": status, "value": value,
                     "benchmark": benchmark, "rule": rule, "detail": detail})

    open_rows = df[df["open"] == 1]
    store_days = df.groupby(["store", "date"]).agg(demand_eur=("demand_eur", "sum"), open=("open", "max"),
                                                   promo=("promo", "max")).reset_index()
    sd_open = store_days[(store_days["open"] == 1) & (store_days["demand_eur"] > 0)]
    share_rows = shares(open_rows)
    plot_data = {}
    consistency(df, store_days, ref, add)
    plot_data.update(temporal(open_rows, sd_open, ref, add))
    plot_data.update(distribution(open_rows, ref, add))
    artifacts(open_rows, ref, add)
    plot_data.update(category(share_rows, add))
    plot_data.update(weather_checks(share_rows, weather, add))
    plot_data.update(inventory(df, open_rows, add))
    plot_data.update(price(open_rows, add))
    checks = pd.DataFrame(rows)
    for col in ("value", "benchmark"):
        checks[col] = pd.to_numeric(checks[col]).round(4)
    return checks, plot_data


def main():
    raw, weather, injected = load_synthetic()
    joined, train, _, _ = load_kaggle()
    TABLES.mkdir(parents=True, exist_ok=True)
    errors = injected_vs_detected(raw, train, injected)
    errors.to_csv(TABLES / "injected_vs_detected.csv", index=False)
    print(errors.to_string(index=False))

    df = prepare(raw)
    print(f"Realism prep: {len(raw):,} raw rows -> {len(df):,} rows used")
    del raw
    ref = kaggle_reference(joined, df["store"].unique())
    checks, plot_data = run_checks(df, ref, weather)
    checks.to_csv(TABLES / "realism_checks.csv", index=False)
    make_figures(df, ref, plot_data, checks)
    print(checks[["group", "check", "status", "value", "benchmark"]].to_string(index=False))
    print(checks["status"].value_counts().to_string())


if __name__ == "__main__":
    main()
