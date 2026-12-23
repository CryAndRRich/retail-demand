"""Author: Tran Nam Hai"""

import numpy as np
import pandas as pd


def series_index(df: pd.DataFrame, start) -> tuple:
    ids = df[["store", "category_id"]]
    keys = ids.drop_duplicates().sort_values(["store", "category_id"]).reset_index(drop=True)
    row = ids.merge(keys.reset_index(), how="left")["index"].to_numpy()
    day = (pd.to_datetime(df["date"]) - pd.Timestamp(start)).dt.days.to_numpy()
    return keys, row, day


def next_open_day(is_open: np.ndarray) -> np.ndarray:
    n_series, n_days = is_open.shape
    out = np.full((n_series, n_days + 1), n_days)
    for day in range(n_days - 1, -1, -1):
        out[:, day] = np.where(is_open[:, day], day, out[:, day + 1])
    return out
