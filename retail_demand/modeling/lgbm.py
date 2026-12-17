# Owner: Hieu
import lightgbm as lgb
import numpy as np
import pandas as pd

from retail_demand.config import SEED
from retail_demand.features import FEATURE_COLS

ROUNDS = 600
PARAMS = {
    "learning_rate": 0.08,
    "num_leaves": 127,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "max_bin": 127,
    "seed": SEED,
    "deterministic": True,
    "force_row_wise": True,
    "num_threads": 4,
    "verbose": -1,
}
OBJECTIVES = {
    "tweedie": {"objective": "tweedie", "tweedie_variance_power": 1.2},
    "log_l2": {"objective": "regression"},
}


def train(df: pd.DataFrame, objective: str = "tweedie", target: str = "target") -> lgb.Booster:
    y = df[target].astype(float)
    if objective == "log_l2":
        y = np.log1p(y)
    data = lgb.Dataset(df[FEATURE_COLS], y, free_raw_data=True)
    return lgb.train({**PARAMS, **OBJECTIVES[objective]}, data, num_boost_round=ROUNDS)


def predict(model: lgb.Booster, df: pd.DataFrame) -> np.ndarray:
    p = model.predict(df[FEATURE_COLS])
    if model.params.get("objective") == "regression":
        p = np.expm1(p)
    return np.clip(p, 0, None)
