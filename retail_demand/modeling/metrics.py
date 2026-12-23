"""Author: Ngo Nguyen Ngoc"""

import numpy as np
import pandas as pd


def scores(actual, predicted) -> dict:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    error = predicted - actual
    positive = actual > 0
    return {
        "n": len(actual),
        "mae": np.mean(np.abs(error)),
        "rmse": np.sqrt(np.mean(error ** 2)),
        "mape": np.mean(np.abs(error[positive]) / actual[positive]) * 100,
        "wape": np.abs(error).sum() / actual.sum() * 100,
        "bias": error.sum() / actual.sum() * 100,
    }


def score_table(df: pd.DataFrame, models: list, by: str = None) -> pd.DataFrame:
    rows = []
    groups = [(None, df)] if by is None else df.groupby(by, observed=True)
    for key, group in groups:
        for model in models:
            valid = group[model].notna()
            row = {"model": model, **scores(group.loc[valid, "y"], group.loc[valid, model])}
            rows.append({by: key, **row} if by else row)
    return pd.DataFrame(rows).round(3)
