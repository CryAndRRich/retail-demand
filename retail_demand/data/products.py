"""Member 2 - split each store's daily Sales into 6 categories.

For every row of train.csv:
  weight = sales_share x seasonal factor x random noise x promo boost
  demand_eur = Sales split by the weights (integers, sums exactly to Sales)
  units_demand = round(demand_eur / avg_unit_price_eur)
Closed days -> all zeros. Promo days -> discount_pct per category.

Run from the repo root:  python data_generation/products.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "synthetic"
FIG = ROOT / "data_generation" / "figures"

CATEGORY_MASTER = pd.DataFrame(
    [
        ("baby_care", 0.15, 6.0, 365, 0, "low", "medium", 4),
        ("hair_body_care", 0.20, 3.5, 730, 0, "low", "high", 3),
        ("skin_care_cosmetics", 0.25, 7.0, 540, 0, "high", "high", 5),
        ("household_cleaning", 0.15, 3.0, 1095, 0, "low", "medium", 3),
        ("food_drinks", 0.15, 2.5, 120, 1, "medium", "medium", 2),
        ("health_vitamins", 0.10, 8.0, 365, 0, "high", "low", 6),
    ],
    columns=[
        "category_id", "sales_share", "avg_unit_price_eur", "shelf_life_days",
        "is_perishable", "weather_sensitivity", "promo_sensitivity",
        "lead_time_mean_days",
    ],
)

DISCOUNT_RANGE = {"high": (20, 30), "medium": (10, 20), "low": (5, 10)}

# Seasonal factor = 1 + amplitude * cos(2*pi*(day_of_year - peak_day)/365.25)
# amplitude small, so the yearly average share stays close to the table.
SEASON = {  # category_id: (amplitude, peak_day_of_year)
    "baby_care": (0.00, 0),             # stable
    "hair_body_care": (0.03, 355),      # a bit higher around Christmas (gifts)
    "skin_care_cosmetics": (0.15, 196), # peak in mid July (sun cream)
    "household_cleaning": (0.04, 100),  # spring cleaning, peak in April
    "food_drinks": (0.04, 355),         # peak in December
    "health_vitamins": (0.12, 15),      # peak in January (cold season)
}
NOISE_SIGMA = 0.08                      # log-normal noise per store x day x category
PROMO_BOOST = {"high": 1.10, "medium": 1.03, "low": 1.00}  # share boost on promo days


def split_exact(total: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Split integer totals (n,) by weights (n, k) into integers that sum exactly
    to the total (largest remainder method)."""
    w = weights / weights.sum(axis=1, keepdims=True)
    raw = total[:, None] * w
    base = np.floor(raw).astype(np.int64)
    left = (total - base.sum(axis=1)).astype(int)
    order = np.argsort(-(raw - base), axis=1)
    rank = np.argsort(order, axis=1)
    return base + (rank < left[:, None])


def build() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    cm = CATEGORY_MASTER
    train = pd.read_csv(RAW / "train.csv", usecols=["Store", "Date", "Sales", "Open", "Promo"],
                        dtype={"Store": "int32"})
    n, k = len(train), len(cm)
    sales = train["Sales"].to_numpy(np.int64)
    promo = train["Promo"].to_numpy(np.int8)

    # weights = base share x seasonality x noise x promo boost
    doy = pd.to_datetime(train["Date"]).dt.dayofyear.to_numpy()[:, None]
    amp = np.array([SEASON[c][0] for c in cm["category_id"]])
    peak = np.array([SEASON[c][1] for c in cm["category_id"]])
    season = 1 + amp * np.cos(2 * np.pi * (doy - peak) / 365.25)
    noise = rng.lognormal(0.0, NOISE_SIGMA, size=(n, k))
    boost = cm["promo_sensitivity"].map(PROMO_BOOST).to_numpy()
    boost = np.where(promo[:, None] == 1, boost, 1.0)
    shares = cm["sales_share"].to_numpy() * season * noise * boost
    eur = split_exact(sales, shares)  # closed days: Sales = 0 -> all 0

    # discount: only on promo days, random inside the range of each sensitivity
    lo = cm["promo_sensitivity"].map(lambda s: DISCOUNT_RANGE[s][0]).to_numpy()
    hi = cm["promo_sensitivity"].map(lambda s: DISCOUNT_RANGE[s][1]).to_numpy()
    disc = rng.uniform(lo, hi, size=(n, k)).round(1) * promo[:, None]

    price = cm["avg_unit_price_eur"].to_numpy()
    units = np.rint(eur / price).astype(np.int64)

    out = pd.DataFrame({
        "store": np.repeat(train["Store"].to_numpy(), k),
        "date": np.repeat(train["Date"].to_numpy(), k),
        "open": np.repeat(train["Open"].to_numpy(np.int8), k),
        "category_id": np.tile(cm["category_id"].to_numpy(), n),
        "promo": np.repeat(promo, k),
        "discount_pct": disc.ravel(),
        "demand_eur": eur.ravel(),
        "units_demand": units.ravel(),
    })
    return out.sort_values(["store", "date", "category_id"], ignore_index=True)


def check(df: pd.DataFrame) -> None:
    """Quality checks. Raises AssertionError if something is wrong."""
    train = pd.read_csv(RAW / "train.csv", usecols=["Store", "Date", "Sales", "Open", "Promo"])
    cm = CATEGORY_MASTER

    # 1. shape and keys
    assert len(df) == len(train) * len(cm), "row count"
    assert not df.duplicated(["store", "date", "category_id"]).any(), "duplicate keys"
    assert df.isna().sum().sum() == 0, "missing values"
    assert set(df["category_id"]) == set(cm["category_id"])

    # 2. the 6 categories add up to Sales exactly
    s = df.groupby(["store", "date"])["demand_eur"].sum().reset_index()
    m = train.merge(s, left_on=["Store", "Date"], right_on=["store", "date"], how="left")
    assert m["demand_eur"].notna().all() and (m["demand_eur"] == m["Sales"]).all(), "sum != Sales"

    # 3. no negative values
    assert (df[["demand_eur", "units_demand", "discount_pct"]] >= 0).all().all(), "negative"

    # 4. closed days are all 0; open/promo copied from train
    assert (df.loc[df["open"] == 0, ["demand_eur", "units_demand"]] == 0).all().all()
    t = train.set_index(["Store", "Date"])
    key = pd.MultiIndex.from_arrays([df["store"], df["date"]])
    assert (t["Open"].reindex(key).to_numpy() == df["open"].to_numpy()).all(), "open differs"
    assert (t["Promo"].reindex(key).to_numpy() == df["promo"].to_numpy()).all(), "promo differs"

    # 5. discount: 0 without promo, inside the range with promo
    assert (df.loc[df["promo"] == 0, "discount_pct"] == 0).all()
    for _, r in cm.iterrows():
        lo, hi = DISCOUNT_RANGE[r["promo_sensitivity"]]
        d = df.loc[(df["promo"] == 1) & (df["category_id"] == r["category_id"]), "discount_pct"]
        assert d.between(lo, hi).all(), f"discount range {r['category_id']}"

    # 6. average shares close to the table (open days, weighted by euros)
    sh = df.groupby("category_id")["demand_eur"].sum()
    sh = (sh / sh.sum()).reindex(cm["category_id"])
    diff = (sh.to_numpy() - cm["sales_share"].to_numpy())
    assert np.abs(diff).max() < 0.01, f"shares too far from table: {diff}"

    # 7. units are consistent with euros (rounding error at most half a unit)
    price = df["category_id"].map(cm.set_index("category_id")["avg_unit_price_eur"])
    assert ((df["units_demand"] - df["demand_eur"] / price).abs() <= 0.5 + 1e-9).all()

    print("all checks OK:", len(df), "rows")
    print("shares (table -> data):")
    for c, t_, d_ in zip(cm["category_id"], cm["sales_share"], sh):
        print(f"  {c:22s} {t_:.3f} -> {d_:.4f}")


def make_plots(df: pd.DataFrame) -> None:
    """One plot per category: weekly demand (all stores) and monthly share vs table."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG.mkdir(parents=True, exist_ok=True)
    d = df.assign(date=pd.to_datetime(df["date"]))
    tot = d.groupby("date")["demand_eur"].sum()
    for i, r in CATEGORY_MASTER.iterrows():
        c = r["category_id"]
        x = d[d["category_id"] == c].groupby("date")["demand_eur"].sum()
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
        (x.resample("W").sum() / 1e6).plot(ax=ax[0], color="#2a6f97")
        ax[0].set(title=f"{c}: weekly demand, all stores", xlabel="", ylabel="million EUR")
        share = (x.resample("MS").sum() / tot.resample("MS").sum())
        share.plot(ax=ax[1], color="#c1121f", marker="o", ms=3, label="data")
        ax[1].axhline(r["sales_share"], color="gray", ls="--", label="table")
        ax[1].set(title=f"{c}: monthly share", xlabel="", ylabel="share of Sales")
        ax[1].legend()
        fig.tight_layout()
        fig.savefig(FIG / f"fig{i + 1}_{c}.png", dpi=110)
        plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    CATEGORY_MASTER.to_csv(OUT / "category_master.csv", index=False)
    df = build()
    check(df)
    df.to_parquet(OUT / "sales_category_daily.parquet", index=False)
    make_plots(df)
    print("saved", OUT)
