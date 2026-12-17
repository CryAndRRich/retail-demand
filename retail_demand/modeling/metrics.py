# Owner: Ngoc
import numpy as np
import pandas as pd


def scores(y, p) -> dict:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    err = p - y
    pos = y > 0
    return {
        "n": len(y),
        "mae": np.mean(np.abs(err)),
        "rmse": np.sqrt(np.mean(err ** 2)),
        "mape": np.mean(np.abs(err[pos]) / y[pos]) * 100,
        "wape": np.abs(err).sum() / y.sum() * 100,
        "bias": err.sum() / y.sum() * 100,
    }


def score_table(df: pd.DataFrame, models: list, by=None, y: str = "y") -> pd.DataFrame:
    rows = []
    groups = [(None, df)] if by is None else df.groupby(by, observed=True)
    for key, g in groups:
        for m in models:
            ok = g[m].notna()
            row = {"model": m, **scores(g.loc[ok, y], g.loc[ok, m])}
            if by is not None:
                keys = key if isinstance(key, tuple) else (key,)
                row.update(dict(zip([by] if isinstance(by, str) else by, keys)))
            rows.append(row)
    out = pd.DataFrame(rows)
    front = ([by] if isinstance(by, str) else list(by or [])) + ["model"]
    return out[front + [c for c in out.columns if c not in front]].round(3)
