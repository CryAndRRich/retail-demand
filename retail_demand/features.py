# Owner: Hieu
import warnings

import numpy as np
import pandas as pd

from retail_demand.config import CATEGORY_TABLE, DATE_START, DEV_END, HORIZON, PROCESSED

LAG_DAYS = [14, 21, 28, 35, 364]
ROLL_WINDOWS = [7, 28, 91]
SENSITIVITY = {"low": 0, "medium": 1, "high": 2}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

CATEGORICAL = ["store", "category", "state", "store_type", "assortment", "state_holiday"]
NUMERIC = [
    "dow", "day_of_month", "week_of_year", "month", "day_of_year", "days_to_christmas",
    "promo", "discount_pct", "promo_day_in_run", "promo_last_week", "promo_next_week",
    "school_holiday", "holiday_yesterday", "holiday_tomorrow", "holidays_this_week",
    "closed_yesterday", "closed_tomorrow", "days_since_reopen", "days_before_closure",
    "promo2_month", "promo2_weeks", "log_competition_distance", "competition_known",
    "competition_open_months",
    "price", "is_perishable", "shelf_life_days", "weather_sensitivity", "promo_sensitivity",
    "lead_time", "temp_normal", "rain_normal",
] + [f"lag_{k}" for k in LAG_DAYS] + [f"roll_mean_{w}" for w in ROLL_WINDOWS] + [
    "roll_std_28", "dow_mean_8w", "promo_ratio_91",
]
FEATURE_COLS = CATEGORICAL + NUMERIC


def calendar_matrix(sales: pd.DataFrame, column: str, keys: pd.DataFrame, days: pd.DatetimeIndex):
    s_idx = sales[["store", "category_id"]].merge(keys.reset_index(), how="left")["index"].to_numpy()
    d_idx = (sales["date"] - days[0]).dt.days.to_numpy()
    m = np.full((len(keys), len(days)), np.nan, dtype=np.float32)
    m[s_idx, d_idx] = sales[column].to_numpy(np.float32)
    return m, s_idx, d_idx


def shift(m: np.ndarray, k: int) -> np.ndarray:
    out = np.full_like(m, np.nan)
    out[:, k:] = m[:, :-k]
    return out


def rolling(m: np.ndarray, window: int, end_gap: int, stat: str = "mean") -> np.ndarray:
    x = np.nan_to_num(m)
    n = (~np.isnan(m)).astype(np.float64)
    cs = np.cumsum(np.pad(x, ((0, 0), (1, 0))), axis=1, dtype=np.float64)
    cn = np.cumsum(np.pad(n, ((0, 0), (1, 0))), axis=1)
    cq = np.cumsum(np.pad(x.astype(np.float64) ** 2, ((0, 0), (1, 0))), axis=1)
    t = np.arange(m.shape[1])
    hi = np.clip(t - end_gap + 1, 0, m.shape[1])
    lo = np.clip(hi - window, 0, None)
    cnt = cn[:, hi] - cn[:, lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = (cs[:, hi] - cs[:, lo]) / cnt
        if stat == "mean":
            out = mean
        else:
            out = np.sqrt(np.maximum((cq[:, hi] - cq[:, lo]) / cnt - mean ** 2, 0))
    out[cnt == 0] = np.nan
    return out.astype(np.float32)


def demand_features(sales: pd.DataFrame) -> pd.DataFrame:
    days = pd.date_range(DATE_START, sales["date"].max(), freq="D")
    keys = sales[["store", "category_id"]].drop_duplicates().sort_values(["store", "category_id"])
    keys = keys.reset_index(drop=True)
    demand, s_idx, d_idx = calendar_matrix(sales, "units_demand", keys, days)
    usable, _, _ = calendar_matrix(sales, "usable", keys, days)
    promo, _, _ = calendar_matrix(sales, "promo", keys, days)
    observed = np.where(usable == 1, demand, np.nan)

    feats = {f"lag_{k}": shift(observed, k) for k in LAG_DAYS}
    for w in ROLL_WINDOWS:
        feats[f"roll_mean_{w}"] = rolling(observed, w, HORIZON)
    feats["roll_std_28"] = rolling(observed, 28, HORIZON, "std")

    same_dow = np.stack([shift(observed, 7 * k) for k in range(2, 10)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        feats["dow_mean_8w"] = np.nanmean(same_dow, axis=0)
    del same_dow

    on_promo = np.where(promo == 1, observed, np.nan)
    off_promo = np.where(promo == 0, observed, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = rolling(on_promo, 91, HORIZON) / rolling(off_promo, 91, HORIZON)
    feats["promo_ratio_91"] = np.where(np.isfinite(ratio), ratio, np.nan).astype(np.float32)


    return pd.DataFrame({k: v[s_idx, d_idx] for k, v in feats.items()}, index=sales.index)


def store_day_features(kaggle: pd.DataFrame) -> pd.DataFrame:
    k = kaggle.sort_values(["store", "date"]).reset_index(drop=True)
    d = k["date"]
    out = pd.DataFrame({"store": k["store"], "date": d})
    out["dow"] = d.dt.dayofweek
    out["day_of_month"] = d.dt.day
    out["week_of_year"] = d.dt.isocalendar().week.astype(int).to_numpy()
    out["month"] = d.dt.month
    out["day_of_year"] = d.dt.dayofyear
    xmas = pd.to_datetime(d.dt.year.astype(str) + "-12-25")
    out["days_to_christmas"] = (xmas - d).dt.days.where(lambda x: x.between(0, 30), 31)
    out["state_holiday"] = k["state_holiday"].astype(str)
    out["school_holiday"] = k["school_holiday"]

    g = k.groupby("store")
    holiday = (k["state_holiday"].astype(str) != "0").astype(int)
    out["holiday_yesterday"] = holiday.groupby(k["store"]).shift(1).fillna(0)
    out["holiday_tomorrow"] = holiday.groupby(k["store"]).shift(-1).fillna(0)
    week = k["date"].dt.to_period("W")
    out["holidays_this_week"] = holiday.groupby([k["store"], week]).transform("sum")
    out["closed_yesterday"] = 1 - g["open"].shift(1).fillna(1)
    out["closed_tomorrow"] = 1 - g["open"].shift(-1).fillna(1)

    promo = k["promo"]
    run_id = (promo != promo.groupby(k["store"]).shift(1)).cumsum()
    out["promo_day_in_run"] = np.where(promo == 1, promo.groupby(run_id).cumsum(), 0)
    out["promo_last_week"] = g["promo"].shift(7).fillna(0)
    out["promo_next_week"] = g["promo"].shift(-7).fillna(0)

    out["days_since_reopen"] = _days_since_long_closure(k, forward=True)
    out["days_before_closure"] = _days_since_long_closure(k, forward=False)

    promo2_start = pd.to_datetime(
        k["promo2_since_year"].astype("Int64").astype(str) + "-"
        + k["promo2_since_week"].astype("Int64").astype(str) + "-1",
        format="%G-%V-%u", errors="coerce")
    month_name = d.dt.month.map(dict(enumerate(MONTHS, 1)))
    in_interval = np.array([isinstance(p, str) and m in p.split(",") for m, p in zip(month_name, k["promo_interval"])])
    out["promo2_month"] = ((k["promo2"] == 1) & (d >= promo2_start) & in_interval).astype(int)
    out["promo2_weeks"] = ((d - promo2_start).dt.days // 7).clip(lower=0).fillna(0)
    comp_start = pd.to_datetime(
        k["competition_open_since_year"].astype("Int64").astype(str) + "-"
        + k["competition_open_since_month"].astype("Int64").astype(str) + "-1", errors="coerce")
    out["competition_known"] = comp_start.notna().astype(int)
    out["competition_open_months"] = ((d - comp_start).dt.days / 30.4).clip(lower=0).fillna(0)
    out["log_competition_distance"] = np.log1p(k["competition_distance"])
    out["store_type"] = k["store_type"]
    out["assortment"] = k["assortment"]
    return out


def _days_since_long_closure(k: pd.DataFrame, forward: bool, min_closed: int = 3, cap: int = 14):
    out = np.full(len(k), cap, dtype=np.int16)
    for _, idx in k.groupby("store").indices.items():
        open_ = k["open"].to_numpy()[idx]
        if not forward:
            open_ = open_[::-1]
        closed_run, since = 0, cap
        vals = np.empty(len(open_), dtype=np.int16)
        for i, o in enumerate(open_):
            if o == 0:
                closed_run += 1
                since = cap
            else:
                if closed_run >= min_closed:
                    since = 0
                elif since < cap:
                    since += 1
                closed_run = 0
            vals[i] = min(since, cap)
        out[idx] = vals if forward else vals[::-1]
    return out


def weather_normals(sales: pd.DataFrame) -> pd.DataFrame:
    dev = sales[sales["date"] <= DEV_END].drop_duplicates(["state", "date"])
    w = dev.assign(month=dev["date"].dt.month).groupby(["state", "month"], observed=True)
    return pd.DataFrame({"temp_normal": w["temp_c"].mean(), "rain_normal": w["is_rainy"].mean()}).reset_index()


def category_features() -> pd.DataFrame:
    cm = CATEGORY_TABLE
    return pd.DataFrame({
        "category_id": cm["category_id"], "price": cm["avg_unit_price_eur"],
        "is_perishable": cm["is_perishable"], "shelf_life_days": cm["shelf_life_days"],
        "weather_sensitivity": cm["weather_sensitivity"].map(SENSITIVITY),
        "promo_sensitivity": cm["promo_sensitivity"].map(SENSITIVITY),
        "lead_time": cm["lead_time_mean_days"],
    })


SALES_COLS = ["store", "date", "category_id", "state", "open", "promo", "discount_pct",
              "units_demand", "units_sold", "is_stockout", "temp_c", "is_rainy"]


def load_history() -> tuple:
    sales = pd.read_parquet(PROCESSED / "sales_clean.parquet", columns=SALES_COLS)
    sales["date"] = pd.to_datetime(sales["date"])
    kaggle = pd.read_parquet(PROCESSED / "rossmann_clean.parquet")
    kaggle["date"] = pd.to_datetime(kaggle["date"])
    return sales, kaggle


def assemble(sales: pd.DataFrame, kaggle: pd.DataFrame, normals: pd.DataFrame) -> pd.DataFrame:
    sales = sales.sort_values(["store", "category_id", "date"], ignore_index=True)
    sales["usable"] = ((sales["open"] == 1) & (sales["is_stockout"].fillna(0) == 0)).astype(np.int8)
    df = pd.concat([sales, demand_features(sales)], axis=1)
    df = df[df["open"] == 1]
    df = df.merge(store_day_features(kaggle), on=["store", "date"], how="left", validate="m:1")
    df["month"] = df["date"].dt.month
    df = df.merge(normals, on=["state", "month"], how="left")
    df = df.merge(category_features(), on="category_id", how="left")
    df["category"] = df["category_id"]
    df["target"] = df["units_demand"].astype(np.float32)
    df["train_ok"] = ((df["is_stockout"].fillna(0) == 0) & (df["units_demand"] > 0)).astype(np.int8)
    for c in CATEGORICAL:
        df[c] = df[c].astype(np.int32) if c == "store" else df[c].astype(str).astype("category")
    for c in NUMERIC:
        df[c] = df[c].astype(np.float32)
    keep = ["date", "category_id", "units_demand", "units_sold", "is_stockout", "target",
            "train_ok"] + FEATURE_COLS
    return df[keep].sort_values(["date", "store", "category_id"], ignore_index=True)


def build() -> pd.DataFrame:
    sales, kaggle = load_history()
    return assemble(sales, kaggle, weather_normals(sales))


def build_future() -> pd.DataFrame:
    sales, kaggle = load_history()
    test = pd.read_parquet(PROCESSED / "test_clean.parquet")
    test["date"] = pd.to_datetime(test["date"])
    end = sales["date"].max() + pd.Timedelta(days=HORIZON)
    test = test[test["date"] <= end]
    stores = test["store"].unique()
    sales = sales[sales["store"].isin(stores)]
    kaggle = kaggle[kaggle["store"].isin(stores)]

    past = sales[sales["promo"] == 1].groupby(["store", "category_id"], observed=True)["discount_pct"]
    plan = past.median().rename("planned_discount").reset_index()
    future = test[["store", "date", "open", "promo", "state"]].merge(
        pd.DataFrame({"category_id": CATEGORY_TABLE["category_id"]}), how="cross")
    future = future.merge(plan, on=["store", "category_id"], how="left")
    future["discount_pct"] = np.where(future["promo"] == 1, future["planned_discount"], 0.0)
    future = future.drop(columns="planned_discount")
    for c in ["units_demand", "units_sold", "is_stockout", "temp_c", "is_rainy"]:
        future[c] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        both = pd.concat([sales.astype({"category_id": str, "state": str}),
                          future.astype({"category_id": str, "state": str})], ignore_index=True)
    k_cols = [c for c in kaggle.columns if c in test.columns]
    k_all = pd.concat([kaggle[k_cols], test[k_cols]], ignore_index=True)
    out = assemble(both, k_all, weather_normals(sales))
    return out[out["date"] > sales["date"].max()].reset_index(drop=True)


def check(df: pd.DataFrame) -> None:
    assert not df.duplicated(["store", "date", "category_id"]).any(), "duplicate keys"
    assert df["store"].nunique() == 1115 and df["category_id"].nunique() == 6
    assert df[CATEGORICAL].notna().all().all(), "missing categorical"
    early = df["date"] >= pd.Timestamp(DATE_START) + pd.Timedelta(days=120)
    missing = df.loc[early, [f"roll_mean_{w}" for w in ROLL_WINDOWS]].isna().mean()
    print("share of rows without rolling history after the first 120 days:")
    print(missing.round(4).to_string())


if __name__ == "__main__":
    PROCESSED.mkdir(parents=True, exist_ok=True)
    table = build()
    check(table)
    table.to_parquet(PROCESSED / "features.parquet", index=False)
    print("saved", len(table), "rows,", len(FEATURE_COLS), "features to", PROCESSED / "features.parquet")
    future = build_future()
    future.to_parquet(PROCESSED / "future.parquet", index=False)
    print("saved", len(future), "future rows for", future["date"].min().date(), "to",
          future["date"].max().date())
