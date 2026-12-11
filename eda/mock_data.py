"""Mock upstream data for dry runs (NOT the real synthetic data).

Builds small files with the exact names and columns of docs/WORK_SPLIT.md
("Files and columns") so the EDA + realism check can run end-to-end before
Members 1, 2, 3 and 5 deliver. It follows the WORK_SPLIT rules in a simplified
way (category split, weather, stock rule, injected errors).

Output goes to eda/.mock_upstream/{synthetic,processed}/ by default - never to
data/synthetic or data/processed.

    python -m eda.mock_data --n-stores 40
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .loaders import load_raw

log = logging.getLogger(__name__)

STATES = ["BE", "BW", "BY", "HB,NI", "HE", "HH", "NW", "RP", "SH", "SN", "ST", "TH"]


# ---------------------------------------------------------------------------
# Base daily store sales (Kaggle subset, or simulated when train.csv is absent)
# ---------------------------------------------------------------------------
def _simulate_train(stores: list[int], test: pd.DataFrame | None,
                    rng: np.random.Generator) -> pd.DataFrame:
    """Fallback: simulate Kaggle-like daily sales using the frozen benchmarks."""
    dates = pd.date_range(C.DATE_START, C.DATE_END, freq="D")
    dow_idx = np.array([C.KAGGLE_BENCHMARKS["dow_index"][i] for i in range(7)])
    rows = []
    for s in stores:
        base = rng.lognormal(np.log(6500), 0.3)
        dow = dates.day_of_week.to_numpy()
        week = ((dates - dates[0]).days // 7).to_numpy()
        promo = ((week % 2 == 0) & (dow < 5)).astype(int)
        open_ = (dow != 6).astype(int)
        season = np.where(dates.month == 12, 1.24, 0.98)
        noise = rng.lognormal(0, 0.15, len(dates))
        sales = base * dow_idx[dow] * season * (1 + 0.39 * promo) * noise * open_
        rows.append(pd.DataFrame({
            "store": s, "day_of_week": dow + 1, "date": dates, "sales": sales.round().astype(int),
            "customers": (sales / 9).round().astype(int), "open": open_, "promo": promo,
            "state_holiday": "0", "school_holiday": 0}))
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------------------
# Member 1 - weather
# ---------------------------------------------------------------------------
def make_weather(rng: np.random.Generator) -> pd.DataFrame:
    dates = pd.date_range(C.DATE_START, C.DATE_END, freq="D")
    doy = dates.day_of_year.to_numpy()
    out = []
    for i, state in enumerate(STATES):
        offset = rng.normal(0, 1.0)
        seasonal = 9.5 + 10 * np.sin(2 * np.pi * (doy - 110) / 365.25) + offset
        noise = np.zeros(len(dates))
        e = rng.normal(0, 2.2, len(dates))
        for t in range(1, len(dates)):  # AR(1) weather persistence
            noise[t] = 0.7 * noise[t - 1] + e[t]
        temp = np.clip(seasonal + noise, -15, 37)
        p_rain = 0.38 + 0.12 * np.sin(2 * np.pi * (doy - 200) / 365.25)  # wetter autumn
        rainy = rng.random(len(dates)) < p_rain
        rain = np.where(rainy, rng.gamma(1.4, 3.5, len(dates)), rng.uniform(0, 0.9, len(dates)))
        out.append(pd.DataFrame({"state": state, "date": dates, "temp_c": temp.round(1),
                                 "rain_mm": rain.round(1)}))
    w = pd.concat(out, ignore_index=True)
    w["is_rainy"] = (w["rain_mm"] > 1).astype(int)
    return w


# ---------------------------------------------------------------------------
# Member 2 - category split + discount
# ---------------------------------------------------------------------------
def make_sales_category(train: pd.DataFrame, weather: pd.DataFrame,
                        store_states: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    cm = C.CATEGORY_TABLE.set_index("category_id")
    t = train[["store", "date", "open", "promo", "sales"]].merge(store_states, on="store")
    t = t.merge(weather[["state", "date", "temp_c", "is_rainy"]], on=["state", "date"], how="left")
    n, k = len(t), len(C.CATEGORIES)
    doy = t["date"].dt.day_of_year.to_numpy()
    summer = np.sin(2 * np.pi * (doy - 110) / 365.25)  # +1 in July, -1 in January
    temp = t["temp_c"].fillna(10).to_numpy()
    rainy = t["is_rainy"].fillna(0).to_numpy()
    promo = t["promo"].to_numpy()

    w = np.empty((n, k))
    for j, cat in enumerate(C.CATEGORIES):
        f = np.full(n, cm.loc[cat, "sales_share"])
        if cat == "skin_care_cosmetics":
            f *= (1 + 0.08 * summer) * (1 + 0.012 * (temp - 10))
        elif cat == "health_vitamins":
            f *= (1 - 0.10 * summer) * (1 + 0.010 * (10 - temp)) * (1 + 0.06 * rainy)
        elif cat == "food_drinks":
            f *= 1 + 0.03 * summer
        if cm.loc[cat, "promo_sensitivity"] == "high":
            f *= np.where(promo == 1, 1.10, 1.0)
        w[:, j] = f * rng.lognormal(0, 0.06, n)
    w /= w.sum(axis=1, keepdims=True)

    demand = np.round(w * t["sales"].to_numpy()[:, None], 2)
    demand[:, -1] = np.round(t["sales"].to_numpy() - demand[:, :-1].sum(axis=1), 2)  # exact sum
    demand[t["open"].to_numpy() == 0] = 0

    disc = np.zeros((n, k))
    for j, cat in enumerate(C.CATEGORIES):
        lo, hi = C.DISCOUNT_RANGES[cm.loc[cat, "promo_sensitivity"]]
        disc[:, j] = np.where(promo == 1, rng.uniform(lo, hi, n).round(1), 0.0)

    out = pd.DataFrame({
        "store": np.repeat(t["store"].to_numpy(), k),
        "date": np.repeat(t["date"].to_numpy(), k),
        "open": np.repeat(t["open"].to_numpy(), k),
        "category_id": np.tile(C.CATEGORIES, n),
        "promo": np.repeat(promo, k),
        "discount_pct": disc.ravel(),
        "demand_eur": demand.ravel(),
    })
    price = out["category_id"].map(cm["avg_unit_price_eur"])
    out["units_demand"] = (out["demand_eur"] / price).round().astype(int)
    return out


# ---------------------------------------------------------------------------
# Member 3 - suppliers, stock simulation, merge, errors
# ---------------------------------------------------------------------------
def make_supplier() -> pd.DataFrame:
    cm = C.CATEGORY_TABLE
    return pd.DataFrame({
        "supplier_id": [f"SUP{i+1:02d}" for i in range(len(cm))],
        "category_id": cm["category_id"],
        "lead_time_mean_days": cm["lead_time_mean_days"],
        "lead_time_std_days": 1.0,
        "late_delivery_prob": 0.05,
    })


def simulate_stock(sales: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Apply the WORK_SPLIT stock rule to every store x category series."""
    lead = C.CATEGORY_TABLE.set_index("category_id")["lead_time_mean_days"]
    s = sales.sort_values(["store", "category_id", "date"]).reset_index(drop=True)
    dates = np.sort(s["date"].unique())
    series = s[["store", "category_id"]].drop_duplicates().reset_index(drop=True)
    full = series.merge(pd.DataFrame({"date": dates}), how="cross")
    full = full.merge(s[["store", "category_id", "date", "units_demand"]],
                      on=["store", "category_id", "date"], how="left")
    D = full["units_demand"].fillna(0).to_numpy().reshape(len(series), len(dates))
    L = series["category_id"].map(lead).to_numpy()
    n_s, n_d = D.shape

    stock = np.round(14 * D[:, :28].mean(axis=1))
    pipeline = np.zeros((n_s, n_d + 20))
    out = {k: np.zeros((n_s, n_d)) for k in ("stock_start", "units_delivered", "units_sold",
                                              "stock_end")}
    is_monday = pd.DatetimeIndex(dates).day_of_week == 0
    for d in range(n_d):
        delivered = pipeline[:, d]
        start = stock                      # stock at opening, before today's delivery
        sold = np.minimum(D[:, d], start + delivered)
        stock = start + delivered - sold
        out["stock_start"][:, d], out["units_delivered"][:, d] = start, delivered
        out["units_sold"][:, d], out["stock_end"][:, d] = sold, stock
        if is_monday[d] and d >= 7:
            hist = D[:, max(0, d - 28):d]
            mu, sd = hist.mean(axis=1), hist.std(axis=1)
            lt = np.clip(L + rng.integers(-1, 2, n_s), 1, None)
            target = mu * (lt + 7) + 1.65 * sd * np.sqrt(lt)
            on_order = pipeline[:, d + 1:].sum(axis=1)
            qty = np.maximum(0, np.round(target - stock - on_order))
            arrive = d + lt + np.where(rng.random(n_s) < 0.05, 3, 0)
            ok = arrive < pipeline.shape[1]
            pipeline[np.arange(n_s)[ok], arrive[ok].astype(int)] += qty[ok]

    inv = full[["store", "date", "category_id", "units_demand"]].copy()
    for k, v in out.items():
        inv[k] = v.ravel().astype(int)
    inv["units_demand"] = D.ravel().astype(int)
    inv["is_stockout"] = (inv["units_sold"] < inv["units_demand"]).astype(int)
    inv = inv.merge(s[["store", "category_id", "date"]], on=["store", "category_id", "date"])
    return inv[C.INVENTORY_COLS]


def inject_errors(df: pd.DataFrame, scale: float, rng: np.random.Generator
                  ) -> tuple[pd.DataFrame, pd.DataFrame]:
    n = {k: max(5, int(round(v * scale))) for k, v in C.INJECTED_ERRORS.items()}
    df = df.copy()
    df["category_id"] = df["category_id"].astype(object)

    # missing_day: remove rows
    drop = rng.choice(df.index, n["missing_day"], replace=False)
    df = df.drop(drop).reset_index(drop=True)
    # missing_discount: empty discount on promo rows
    promo_idx = df.index[df["promo"] == 1]
    idx = rng.choice(promo_idx, n["missing_discount"], replace=False)
    df.loc[idx, "discount_pct"] = np.nan
    # negative_units: open rows with positive sales
    pos = df.index[(df["units_sold"] > 0) & df["discount_pct"].notna()]
    idx = rng.choice(pos, n["negative_units"], replace=False)
    df.loc[idx, "units_sold"] = -df.loc[idx, "units_sold"]
    # category_label: messy spellings
    variants = [lambda c: c.replace("_", " ").title(), lambda c: c.replace("_", " ") + " ",
                lambda c: c.upper()]
    taken = set(idx)
    free = df.index.difference(list(taken))
    idx = rng.choice(free, n["category_label"], replace=False)
    df.loc[idx, "category_id"] = [variants[i % 3](c) for i, c in
                                  enumerate(df.loc[idx, "category_id"])]
    # duplicate_row: exact copies of clean-label, non-negative rows
    ok = df.index[df["category_id"].isin(C.CATEGORIES) & (df["units_sold"] >= 0)
                  & df["discount_pct"].notna()]
    dup = df.loc[rng.choice(ok, n["duplicate_row"], replace=False)]
    df = pd.concat([df, dup], ignore_index=True).sample(frac=1, random_state=C.SEED)
    df = df.sort_values(["store", "date"], kind="stable").reset_index(drop=True)

    log_ = pd.DataFrame({
        "error_type": list(n),
        "rows_affected": list(n.values()),
        "description": ["Exact copy of a row", "Non-canonical category label",
                        "Store x category x day row removed", "discount_pct empty on a promo day",
                        "units_sold below 0"],
    })
    return df, log_


def make_rossmann_clean(train: pd.DataFrame, store: pd.DataFrame,
                        store_states: pd.DataFrame) -> pd.DataFrame:
    df = train.copy()
    df["state_holiday"] = df["state_holiday"].astype(str)
    df = df[~((df["open"] == 1) & (df["sales"] == 0))]
    df = df.merge(store, on="store", how="left").merge(store_states, on="store", how="left")
    df["promo_interval"] = df["promo_interval"].astype("string").str.replace("Sept", "Sep")
    return df.reset_index(drop=True)


def build_mock(raw_dir: Path, out_dir: Path, n_stores: int = 40, seed: int = C.SEED) -> dict:
    """Write mock upstream files. Returns {'synthetic_dir', 'processed_dir', 'stores'}."""
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    syn, proc = out_dir / "synthetic", out_dir / "processed"
    syn.mkdir(parents=True, exist_ok=True)
    proc.mkdir(parents=True, exist_ok=True)

    raw = load_raw(raw_dir)
    all_stores = raw.store["store"].to_numpy()
    if raw.has_train:
        # keep a mix of complete stores and stores with the 2014-H2 gap
        n_days = raw.train.groupby("store")["date"].nunique()
        gap = n_days[n_days < C.N_DAYS].index.to_numpy()
        full = n_days[n_days == C.N_DAYS].index.to_numpy()
        n_gap = min(len(gap), max(1, n_stores // 6))
        stores = np.concatenate([rng.choice(gap, n_gap, replace=False),
                                 rng.choice(full, n_stores - n_gap, replace=False)])
        train = raw.train[raw.train["store"].isin(stores)].copy()
        source = "train.csv subset"
    else:
        seed_stores = raw.test["store"].unique() if raw.test is not None else all_stores
        stores = rng.choice(seed_stores, min(n_stores, len(seed_stores)), replace=False)
        train = _simulate_train(sorted(stores.tolist()), raw.test, rng)
        source = "simulated (train.csv missing)"
    stores = sorted(int(s) for s in stores)
    log.info("Mock upstream: %d stores, base sales from %s", len(stores), source)

    weather = make_weather(rng)
    sales = make_sales_category(train, weather, raw.store_states, rng)
    inv = simulate_stock(sales, rng)
    merged = (sales.merge(inv.drop(columns=["units_demand"]),
                          on=["store", "date", "category_id"])
              .merge(raw.store_states, on="store")
              .merge(weather, on=["state", "date"], how="left"))
    merged = merged[C.SYNTHETIC_RAW_COLS]
    raw_with_errors, errors = inject_errors(merged, len(stores) / C.N_STORES, rng)

    C.CATEGORY_TABLE.to_csv(syn / "category_master.csv", index=False)
    sales.to_parquet(syn / "sales_category_daily.parquet", index=False)
    weather.to_parquet(syn / "weather_daily.parquet", index=False)
    make_supplier().to_csv(syn / "supplier.csv", index=False)
    inv.to_parquet(syn / "inventory_daily.parquet", index=False)
    raw_with_errors.to_parquet(syn / "sales_synthetic_raw.parquet", index=False)
    errors.to_csv(syn / "injected_errors.csv", index=False)

    merged.to_parquet(proc / "sales_clean.parquet", index=False)
    make_rossmann_clean(train, raw.store, raw.store_states).to_parquet(
        proc / "rossmann_clean.parquet", index=False)
    pd.DataFrame([{"step": 1, "problem": "mock", "rule": "mock", "rows_affected": 0,
                   "value_before": "", "value_after": "", "reason": "mock dry run"}]
                 ).to_csv(proc / "cleaning_log.csv", index=False)
    log.info("Mock upstream written to %s", out_dir)
    return {"synthetic_dir": syn, "processed_dir": proc, "stores": stores, "source": source}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw-dir", type=Path, default=C.DEFAULT_RAW_DIR)
    ap.add_argument("--out-dir", type=Path, default=C.DEFAULT_MOCK_DIR)
    ap.add_argument("--n-stores", type=int, default=40)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    build_mock(args.raw_dir, args.out_dir, args.n_stores)


if __name__ == "__main__":
    main()
