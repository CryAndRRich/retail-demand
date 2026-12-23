"""Author: Tran Mai Duong"""

import numpy as np
import pandas as pd

from retail_demand.config import CATEGORY_TABLE, DISCOUNT_RANGE, FIGURES, INTERIM, RAW, SEED

SEASON = {
    "baby_care": (0.00, 0),
    "hair_body_care": (0.03, 355),
    "skin_care_cosmetics": (0.15, 196),
    "household_cleaning": (0.04, 100),
    "food_drinks": (0.04, 355),
    "health_vitamins": (0.12, 15),
}
NOISE_SIGMA = 0.08
PROMO_BOOST = {"high": 1.10, "medium": 1.03, "low": 1.00}


def split_exact(total: np.ndarray, weights: np.ndarray) -> np.ndarray:
    shares = weights / weights.sum(axis=1, keepdims=True)
    raw = total[:, None] * shares
    base = np.floor(raw).astype(np.int64)
    left = (total - base.sum(axis=1)).astype(int)
    order = np.argsort(-(raw - base), axis=1)
    rank = np.argsort(order, axis=1)
    return base + (rank < left[:, None])


def build() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    categories = CATEGORY_TABLE
    train = pd.read_csv(RAW / "train.csv", usecols=["Store", "Date", "Sales", "Open", "Promo"],
                        dtype={"Store": "int32"})
    n_rows, n_categories = len(train), len(categories)
    sales = train["Sales"].to_numpy(np.int64)
    promo = train["Promo"].to_numpy(np.int8)

    day_of_year = pd.to_datetime(train["Date"]).dt.dayofyear.to_numpy()[:, None]
    amplitude = np.array([SEASON[category][0] for category in categories["category_id"]])
    peak = np.array([SEASON[category][1] for category in categories["category_id"]])
    season = 1 + amplitude * np.cos(2 * np.pi * (day_of_year - peak) / 365.25)
    noise = rng.lognormal(0.0, NOISE_SIGMA, size=(n_rows, n_categories))
    boost = categories["promo_sensitivity"].map(PROMO_BOOST).to_numpy()
    boost = np.where(promo[:, None] == 1, boost, 1.0)
    shares = categories["sales_share"].to_numpy() * season * noise * boost
    revenue = split_exact(sales, shares)

    low = categories["promo_sensitivity"].map(lambda level: DISCOUNT_RANGE[level][0]).to_numpy()
    high = categories["promo_sensitivity"].map(lambda level: DISCOUNT_RANGE[level][1]).to_numpy()
    disc = rng.uniform(low, high, size=(n_rows, n_categories)).round(1) * promo[:, None]

    price = categories["avg_unit_price_eur"].to_numpy()
    units = np.rint(revenue / price).astype(np.int64)

    out = pd.DataFrame({
        "store": np.repeat(train["Store"].to_numpy(), n_categories),
        "date": np.repeat(train["Date"].to_numpy(), n_categories),
        "open": np.repeat(train["Open"].to_numpy(np.int8), n_categories),
        "category_id": np.tile(categories["category_id"].to_numpy(), n_rows),
        "promo": np.repeat(promo, n_categories),
        "discount_pct": disc.ravel(),
        "demand_eur": revenue.ravel(),
        "units_demand": units.ravel(),
    })
    return out.sort_values(["store", "date", "category_id"], ignore_index=True)


def check(df: pd.DataFrame) -> None:
    train = pd.read_csv(RAW / "train.csv", usecols=["Store", "Date", "Sales", "Open", "Promo"])
    categories = CATEGORY_TABLE

    assert len(df) == len(train) * len(categories), "row count"
    assert not df.duplicated(["store", "date", "category_id"]).any(), "duplicate keys"
    assert df.isna().sum().sum() == 0, "missing values"
    assert set(df["category_id"]) == set(categories["category_id"])

    store_totals = df.groupby(["store", "date"])["demand_eur"].sum().reset_index()
    merged = train.merge(store_totals, left_on=["Store", "Date"], right_on=["store", "date"], how="left")
    assert merged["demand_eur"].notna().all() and (merged["demand_eur"] == merged["Sales"]).all(), "sum != Sales"

    assert (df[["demand_eur", "units_demand", "discount_pct"]] >= 0).all().all(), "negative"

    assert (df.loc[df["open"] == 0, ["demand_eur", "units_demand"]] == 0).all().all()
    indexed = train.set_index(["Store", "Date"])
    key = pd.MultiIndex.from_arrays([df["store"], df["date"]])
    assert (indexed["Open"].reindex(key).to_numpy() == df["open"].to_numpy()).all(), "open differs"
    assert (indexed["Promo"].reindex(key).to_numpy() == df["promo"].to_numpy()).all(), "promo differs"

    assert (df.loc[df["promo"] == 0, "discount_pct"] == 0).all()
    for _, row in categories.iterrows():
        low, high = DISCOUNT_RANGE[row["promo_sensitivity"]]
        discount = df.loc[(df["promo"] == 1) & (df["category_id"] == row["category_id"]), "discount_pct"]
        assert discount.between(low, high).all(), f"discount range {row['category_id']}"

    shares = df.groupby("category_id")["demand_eur"].sum()
    shares = (shares / shares.sum()).reindex(categories["category_id"])
    diff = (shares.to_numpy() - categories["sales_share"].to_numpy())
    assert np.abs(diff).max() < 0.01, f"shares too far from table: {diff}"

    price = df["category_id"].map(categories.set_index("category_id")["avg_unit_price_eur"])
    assert ((df["units_demand"] - df["demand_eur"] / price).abs() <= 0.5 + 1e-9).all()

    print("all checks OK:", len(df), "rows")
    print("shares (table -> data):")
    for category, target_share, data_share in zip(categories["category_id"], categories["sales_share"], shares):
        print(f"  {category:22s} {target_share:.3f} -> {data_share:.4f}")


def make_plots(df: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES.mkdir(parents=True, exist_ok=True)
    dated = df.assign(date=pd.to_datetime(df["date"]))
    total = dated.groupby("date")["demand_eur"].sum()
    for index, row in CATEGORY_TABLE.iterrows():
        category = row["category_id"]
        daily = dated[dated["category_id"] == category].groupby("date")["demand_eur"].sum()
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
        (daily.resample("W").sum() / 1e6).plot(ax=ax[0], color="#2a6f97")
        ax[0].set(title=f"{category}: weekly demand, all stores", xlabel="", ylabel="million EUR")
        share = (daily.resample("MS").sum() / total.resample("MS").sum())
        share.plot(ax=ax[1], color="#c1121f", marker="o", ms=3, label="data")
        ax[1].axhline(row["sales_share"], color="gray", ls="--", label="table")
        ax[1].set(title=f"{category}: monthly share", xlabel="", ylabel="share of Sales")
        ax[1].legend()
        fig.tight_layout()
        fig.savefig(FIGURES / f"data_{index + 1:02d}_{category}.png", dpi=110)
        plt.close(fig)


if __name__ == "__main__":
    INTERIM.mkdir(parents=True, exist_ok=True)
    CATEGORY_TABLE.to_csv(INTERIM / "category_master.csv", index=False)
    df = build()
    check(df)
    df.to_parquet(INTERIM / "sales_category_daily.parquet", index=False)
    make_plots(df)
    print("saved", INTERIM)
