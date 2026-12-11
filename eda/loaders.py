"""Load raw, processed and synthetic data with one consistent column style.

All loaders return snake_case columns and real datetime ``date`` columns, so the
analysis code never cares whether a file came from Kaggle (CamelCase) or from a
team member (snake_case).
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

log = logging.getLogger(__name__)

_CAMEL_1 = re.compile(r"(.)([A-Z][a-z]+)")
_CAMEL_2 = re.compile(r"([a-z0-9])([A-Z])")


def to_snake(name: str) -> str:
    """'CompetitionOpenSinceMonth' -> 'competition_open_since_month'."""
    s = _CAMEL_1.sub(r"\1_\2", str(name).strip())
    s = _CAMEL_2.sub(r"\1_\2", s)
    return re.sub(r"[\s\-]+", "_", s).lower()


def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns={c: to_snake(c) for c in df.columns})
    if "date" in df.columns and not pd.api.types.is_datetime64_any_dtype(df["date"]):
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df


def normalise_category_label(s: pd.Series) -> pd.Series:
    """'Baby Care', ' baby care ', 'BABY_CARE' -> 'baby_care'."""
    return (s.astype("string").str.strip().str.lower()
            .str.replace(r"[\s\-]+", "_", regex=True))


def read_table(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    path = Path(path)
    if path.suffix == ".parquet":
        df = pd.read_parquet(path, columns=columns)
    else:
        df = pd.read_csv(path, usecols=columns, low_memory=False)
    return normalise_columns(df)


# ---------------------------------------------------------------------------
# Kaggle raw data
# ---------------------------------------------------------------------------
@dataclass
class RawData:
    train: pd.DataFrame | None
    test: pd.DataFrame | None
    store: pd.DataFrame
    store_states: pd.DataFrame

    @property
    def has_train(self) -> bool:
        return self.train is not None and len(self.train) > 0


def load_raw(raw_dir: Path, sample_stores: list[int] | None = None) -> RawData:
    raw_dir = Path(raw_dir)
    store = read_table(raw_dir / "store.csv")
    states = read_table(raw_dir / "store_states.csv")

    def _read_daily(name: str) -> pd.DataFrame | None:
        p = raw_dir / name
        if not p.exists():
            log.warning("%s not found in %s", name, raw_dir)
            return None
        # StateHoliday mixes 0 and "0" -> force text so it is never split in two
        df = pd.read_csv(p, dtype={"StateHoliday": "string"}, low_memory=False)
        df = normalise_columns(df)
        if sample_stores is not None:
            df = df[df["store"].isin(sample_stores)]
        return df.reset_index(drop=True)

    return RawData(train=_read_daily("train.csv"), test=_read_daily("test.csv"),
                   store=store, store_states=states)


def kaggle_joined(raw: RawData) -> pd.DataFrame:
    """train + store info + state, one row per store x day (open and closed)."""
    if not raw.has_train:
        raise FileNotFoundError("train.csv is required for the Kaggle EDA")
    df = raw.train.merge(raw.store, on="store", how="left", validate="many_to_one")
    df = df.merge(raw.store_states, on="store", how="left", validate="many_to_one")
    return df


# Upstream (team) data
UPSTREAM_FILES = {
    "category_master": "synthetic/category_master.csv",
    "sales_category_daily": "synthetic/sales_category_daily.parquet",
    "weather_daily": "synthetic/weather_daily.parquet",
    "supplier": "synthetic/supplier.csv",
    "inventory_daily": "synthetic/inventory_daily.parquet",
    "sales_synthetic_raw": "synthetic/sales_synthetic_raw.parquet",
    "injected_errors": "synthetic/injected_errors.csv",
    "rossmann_clean": "processed/rossmann_clean.parquet",
    "sales_clean": "processed/sales_clean.parquet",
    "cleaning_log": "processed/cleaning_log.csv",
}


def upstream_path(name: str, synthetic_dir: Path, processed_dir: Path) -> Path:
    rel = UPSTREAM_FILES[name]
    folder, fname = rel.split("/")
    base = Path(synthetic_dir) if folder == "synthetic" else Path(processed_dir)
    return base / fname


def load_upstream(synthetic_dir: Path, processed_dir: Path,
                  sample_stores: list[int] | None = None) -> dict[str, pd.DataFrame]:
    """Load every upstream file that exists. Missing files are simply absent."""
    out: dict[str, pd.DataFrame] = {}
    for name in UPSTREAM_FILES:
        p = upstream_path(name, synthetic_dir, processed_dir)
        if not p.exists():
            continue
        try:
            df = read_table(p)
        except Exception as exc:  # corrupt file must not kill the whole run
            log.error("Could not read %s: %s", p, exc)
            continue
        if sample_stores is not None and "store" in df.columns:
            df = df[df["store"].isin(sample_stores)].reset_index(drop=True)
        out[name] = df
        log.info("Loaded %-22s %10s rows  (%s)", name, f"{len(df):,}", p)
    return out


def validate_schema(df: pd.DataFrame, file_key: str) -> dict:
    """Compare columns with the WORK_SPLIT schema."""
    expected = C.SCHEMAS[file_key]
    cols = set(df.columns)
    return {
        "file": file_key,
        "missing_columns": [c for c in expected if c not in cols],
        "extra_columns": sorted(cols - set(expected)),
    }


def prepare_category_table(df: pd.DataFrame, store_states: pd.DataFrame,
                           weather: pd.DataFrame | None = None) -> pd.DataFrame:
    """Make a store x category x day table ready for analysis.

    * category labels normalised (so label errors do not create fake categories)
    * ``state`` attached from store_states when missing
    * weather columns attached from weather_daily when missing
    * ``units_sold`` falls back to ``units_demand`` when there is no inventory
    """
    df = df.copy()
    df["category_id"] = normalise_category_label(df["category_id"]).astype("category")
    if "state" not in df.columns:
        df = df.merge(store_states, on="store", how="left")
    if weather is not None and "temp_c" not in df.columns:
        df = df.merge(weather, on=["state", "date"], how="left")
    for col in ("open", "promo", "is_stockout"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "units_sold" not in df.columns and "units_demand" in df.columns:
        df["units_sold"] = df["units_demand"]
    return df


def store_sample(raw_dir: Path, n: int | None, seed: int = C.SEED) -> list[int] | None:
    if not n:
        return None
    stores = read_table(Path(raw_dir) / "store.csv", columns=["Store"])["store"].to_numpy()
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(stores, size=min(n, len(stores)), replace=False).tolist())
