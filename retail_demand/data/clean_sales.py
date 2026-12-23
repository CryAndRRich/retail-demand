"""Author: Pham Trung Hieu"""

import re
import warnings

import numpy as np
import pandas as pd

from retail_demand.config import DATE_END, DATE_START, PROCESSED, RAW, TABLES
from retail_demand.plots import ACCENT, GREY, MAIN, plt, save

LOG_COLS = ["step", "problem", "rule", "rows_affected", "value_before", "value_after", "reason"]
SUSPICIOUS_YEARS = [1900, 1961]


def snake(name):
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).lower()


def load_raw():
    files = ["train", "test", "store", "store_states"]
    warnings.simplefilter("ignore", pd.errors.DtypeWarning)
    return {name: pd.read_csv(RAW / f"{name}.csv", low_memory=True) for name in files}


def missing_store_days(train):
    days = pd.date_range(DATE_START, DATE_END)
    have = train.groupby("store")["date"].nunique()
    return (len(days) - have).rename("days_missing")


def count_issues(train, test, store):
    weekday = pd.to_datetime(train["date"]).dt.dayofweek + 1
    flagged = train.get("open_zero_sales", 0)
    return {
        "accuracy": ((train.open == 0) & (train.sales > 0)).sum()
        + ((train.open == 1) & (train.sales == 0) & (flagged == 0)).sum()
        + (weekday != train.day_of_week).sum(),
        "completeness": store.competition_distance.isna().sum() + test.open.isna().sum(),
        "consistency": train.state_holiday.map(type).ne(str).sum()
        + store.promo_interval.str.contains("Sept", na=False).sum(),
        "timeliness": missing_store_days(train).sum(),
        "validity": store.competition_open_since_year.isin(SUSPICIOUS_YEARS).sum()
        + (~train.open.isin([0, 1])).sum() + (~train.state_holiday.astype(str).isin(list("0abc"))).sum(),
        "uniqueness": train.duplicated(["store", "date"]).sum() + test.duplicated(["store", "date"]).sum()
        + store.store.duplicated().sum(),
        "integrity": (~train.store.isin(store.store)).sum() + (~test.store.isin(store.store)).sum()
        + store.state.isna().sum(),
    }


CHECKS = {
    "accuracy": "closed with Sales > 0, open with Sales = 0 not flagged, DayOfWeek != Date",
    "completeness": "empty CompetitionDistance (stores) + empty test Open (rows)",
    "consistency": "StateHoliday stored as number, 'Sept' spelling",
    "timeliness": "store-days missing in 2013-01-01..2015-07-31 (audited, not filled)",
    "validity": "CompetitionOpenSinceYear 1900/1961, Open not 0/1, StateHoliday not 0/a/b/c",
    "uniqueness": "duplicate (store, date) or store keys",
    "integrity": "train/test stores without store info or state",
}


def quality_profile(raw, train, test, store):
    renamed = {name: table.rename(columns=snake) for name, table in raw.items()}
    before = count_issues(renamed["train"], renamed["test"],
                          renamed["store"].merge(renamed["store_states"], on="store", how="left"))
    after = count_issues(train, test, store)
    return pd.DataFrame({"dimension": list(CHECKS), "check": list(CHECKS.values()),
                            "issues_before": [int(before[name]) for name in CHECKS],
                            "issues_after": [int(after[name]) for name in CHECKS]})


def clean_sales(df):
    df = df.rename(columns=snake).copy()
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d")
    df["state_holiday"] = df["state_holiday"].astype(str)
    assert df["state_holiday"].isin(list("0abc")).all()
    assert (df["day_of_week"] == df["date"].dt.dayofweek + 1).all()
    if "sales" in df:
        df["demand_not_observed"] = (df["open"] == 0).astype("int8")
        df["open_zero_sales"] = ((df["open"] == 1) & (df["sales"] == 0)).astype("int8")
    return df


def clean_store(store, states, train):
    stores = store.rename(columns=snake).merge(states.rename(columns=snake), on="store",
                                               how="left", validate="1:1")
    stores["days_missing"] = stores["store"].map(missing_store_days(train.rename(columns=snake))).fillna(0).astype(int)
    median = stores["competition_distance"].median()
    stores["competition_distance_imputed"] = stores["competition_distance"].isna().astype("int8")
    stores["competition_distance"] = stores["competition_distance"].fillna(median)
    bad = stores["competition_open_since_year"].isin(SUSPICIOUS_YEARS)
    stores.loc[bad, ["competition_open_since_month", "competition_open_since_year"]] = np.nan
    stores["competition_open_unknown"] = stores["competition_open_since_year"].isna().astype("int8")
    for col in ["competition_open_since_month", "competition_open_since_year",
                "promo2_since_week", "promo2_since_year"]:
        stores[col] = stores[col].astype("Int64")
    stores["promo_interval"] = stores["promo_interval"].str.replace("Sept", "Sep")
    return stores, median


def fill_test_open(test, train):
    test = test.copy()
    test["open_imputed"] = test["open"].isna().astype("int8")
    for index in test.index[test["open"].isna()]:
        row = test.loc[index]
        hist = train[(train["store"] == row["store"]) & (train["day_of_week"] == row["day_of_week"])]
        same = hist[hist["state_holiday"] == row["state_holiday"]]
        hist = same if len(same) else hist
        test.loc[index, "open"] = int(hist["open"].mean() > 0.5) if len(hist) else int(row["day_of_week"] != 7)
    test["open"] = test["open"].astype("int8")
    return test


def cleaning_log(raw, train, stores, test, median):
    train_raw, store_raw = raw["train"], raw["store"]
    closed, zero = int(train["demand_not_observed"].sum()), int(train["open_zero_sales"].sum())
    gap = stores[stores["days_missing"] > 0]
    half_year_gaps = int((gap["days_missing"] >= 184).sum())
    suspicious = store_raw[store_raw.CompetitionOpenSinceYear.isin(SUSPICIOUS_YEARS)]
    rows = [
        ("A01", "StateHoliday mixes number 0 and text '0'; CamelCase names", "cast to text, snake_case",
         int(train_raw.StateHoliday.map(type).ne(str).sum()), "number + text", "text 0/a/b/c",
         "one type avoids two '0' categories after encoding"),
        ("A02", "Date read as text", "parse YYYY-MM-DD, check DayOfWeek", len(train_raw) + len(raw["test"]),
         "text", "datetime64", "needed for time features and splits"),
        ("A03", "Closed days with Sales = 0", "keep rows, demand_not_observed = 1", closed, closed, closed,
         "a closed store has no demand; drop from training targets, keep for the calendar"),
        ("A04", "Open days with Sales = 0", "keep rows, open_zero_sales = 1", zero, zero, zero,
         "only 54 rows; could be real (e.g. refit); no evidence to delete"),
        ("A05", "No records 2014-07-01..2014-12-31", "audit (days_missing per store), do not fill",
         int(gap["days_missing"].sum()), f"{half_year_gaps} stores x 184 days", "unchanged",
         "filling would invent sales; lag features must skip the gap"),
        ("A06", "CompetitionDistance missing", f"median of stores ({median:.0f} m) + flag",
         int(store_raw.CompetitionDistance.isna().sum()), "empty", f"{median:.0f}",
         "median is robust to the long tail"),
        ("A07", "CompetitionOpenSince missing", "keep unknown + competition_open_unknown flag",
         int(store_raw.CompetitionOpenSinceYear.isna().sum()), "empty", "empty + flag",
         "an opening date cannot be guessed"),
        ("A08", "CompetitionOpenSinceYear = 1900 / 1961", "set month and year to unknown", len(suspicious),
         str(suspicious.set_index("Store").CompetitionOpenSinceYear.astype(int).to_dict()), "unknown (empty)",
         "years before the data are not credible"),
        ("A09", "Promo2 fields empty when Promo2 = 0", "keep empty (not applicable)",
         int((store_raw.Promo2 == 0).sum()), "empty", "empty", "structural missing, not an error"),
        ("A10", "'Sept' in PromoInterval", "replace with 'Sep'",
         int(store_raw.PromoInterval.str.contains("Sept", na=False).sum()), "Sept", "Sep",
         "same month names as Python date formats"),
        ("A11", "Open missing in test.csv", "store majority for same weekday/holiday + open_imputed",
         int(raw["test"].Open.isna().sum()), "empty",
         f"open = 1 on {int(test.loc[test.open_imputed == 1, 'open'].sum())} rows",
         "uses only past opening pattern, never Sales"),
        ("A12", "Duplicates, domains, joins", "assert unique keys, valid values, 1:1 joins", 0,
         len(train_raw), len(train), "nothing removed; joins keep the row count"),
    ]
    return pd.DataFrame(rows, columns=LOG_COLS)


def make_figures(quality, raw, train, stores):
    fig, ax = plt.subplots(figsize=(8, 3.4))
    positions = np.arange(len(quality))
    ax.barh(positions - 0.2, quality["issues_before"] + 1, 0.4, color=GREY, label="before")
    ax.barh(positions + 0.2, quality["issues_after"] + 1, 0.4, color=MAIN, label="after")
    ax.set(yticks=positions, yticklabels=quality["dimension"], xscale="log", xlabel="problem records + 1 (log)",
           title="Kaggle data: problems per quality dimension")
    ax.invert_yaxis()
    ax.legend()
    save(fig, "cleaning_01_quality_dimensions")

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    groups = {"open, sales > 0": ((train.open == 1) & (train.sales > 0)).sum(),
              "closed (Sales 0)": train.demand_not_observed.sum(), "open, Sales 0": train.open_zero_sales.sum()}
    ax[0].bar(groups.keys(), groups.values(), color=[MAIN, GREY, ACCENT])
    ax[0].set(yscale="log", title="A03/A04: rows kept; closed + zero days flagged")
    reporting = train.groupby("date")["store"].nunique()
    ax[1].plot(reporting.index, reporting.values, color=MAIN, lw=0.8)
    ax[1].set(title="A05: stores reporting per day (2014-H2 gap kept)", ylabel="stores")
    ax[1].tick_params(axis="x", rotation=30)
    save(fig, "cleaning_02_kaggle_rows_and_gap")

    before = raw["store"]["CompetitionDistance"]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    bins = np.logspace(1, 5, 40)
    ax.hist(before.dropna(), bins, color=GREY, alpha=0.7, label=f"before ({before.isna().sum()} empty)")
    ax.hist(stores["competition_distance"], bins, histtype="step", color=MAIN, lw=1.5, label="after (median fill)")
    ax.set(xscale="log", xlabel="metres", ylabel="stores", title="A06: CompetitionDistance before / after")
    ax.legend()
    save(fig, "cleaning_03_competition_distance")


def main():
    raw = load_raw()
    train = clean_sales(raw["train"])
    stores, median = clean_store(raw["store"], raw["store_states"], raw["train"])
    test = fill_test_open(clean_sales(raw["test"]), train)
    train = train.merge(stores, on="store", how="left", validate="m:1")
    test = test.merge(stores, on="store", how="left", validate="m:1")
    assert len(train) == len(raw["train"]) and len(test) == len(raw["test"])
    assert not train.duplicated(["store", "date"]).any() and train["state"].notna().all()
    assert test["open"].notna().all() and train["competition_distance"].notna().all()
    log = cleaning_log(raw, train, stores, test, median)
    quality = quality_profile(raw, train, test, stores)

    PROCESSED.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    train.sort_values(["store", "date"]).to_parquet(PROCESSED / "rossmann_clean.parquet", index=False)
    test.to_parquet(PROCESSED / "test_clean.parquet", index=False)
    stores.to_csv(PROCESSED / "store_clean.csv", index=False)
    quality.to_csv(TABLES / "quality_profile.csv", index=False)
    log.to_csv(TABLES / "cleaning_log.csv", index=False)
    make_figures(quality, raw, train, stores)
    print(quality.to_string(index=False))
    print(log[["step", "problem", "rows_affected"]].to_string(index=False))
    print(f"saved rossmann_clean ({len(train):,} rows), test_clean ({len(test):,}), store_clean ({len(stores)})")
    return quality, log


if __name__ == "__main__":
    main()
