"""Tests: checks pass on good data and FAIL on data with known problems."""
import numpy as np
import pandas as pd
import pytest

from eda import config as C
from eda import loaders, quality, realism


# ---------------------------------------------------------------------------
# loaders
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("raw_name, expected", [
    ("CompetitionOpenSinceMonth", "competition_open_since_month"),
    ("Promo2SinceWeek", "promo2_since_week"),
    ("StateHoliday", "state_holiday"),
    ("units_demand", "units_demand"),
])
def test_to_snake(raw_name, expected):
    assert loaders.to_snake(raw_name) == expected


def test_category_label_normalisation():
    s = pd.Series(["Baby Care", "baby care ", "BABY_CARE", "baby_care", "Hair-Body Care"])
    assert loaders.normalise_category_label(s).tolist() == [
        "baby_care", "baby_care", "baby_care", "baby_care", "hair_body_care"]


# ---------------------------------------------------------------------------
# mock data follows the WORK_SPLIT schemas
# ---------------------------------------------------------------------------
def test_mock_matches_schemas(mock_dirs):
    up = loaders.load_upstream(mock_dirs["synthetic_dir"], mock_dirs["processed_dir"])
    for name, rel in loaders.UPSTREAM_FILES.items():
        assert name in up, f"mock is missing {rel}"
        assert loaders.validate_schema(up[name], rel)["missing_columns"] == []


def test_mock_never_written_to_team_folders(mock_dirs):
    for d in (mock_dirs["synthetic_dir"], mock_dirs["processed_dir"]):
        assert C.DEFAULT_SYNTHETIC_DIR.resolve() not in d.resolve().parents
        assert C.DEFAULT_PROCESSED_DIR.resolve() not in d.resolve().parents


# ---------------------------------------------------------------------------
# quality
# ---------------------------------------------------------------------------
def test_quality_finds_injected_errors(mock_dirs):
    up = loaders.load_upstream(mock_dirs["synthetic_dir"], mock_dirs["processed_dir"])
    q = quality.check_category_table(up["sales_synthetic_raw"], "raw", "raw",
                                     "synthetic/sales_synthetic_raw.parquet",
                                     injected=up["injected_errors"])
    cmp_ = quality.compare_with_injected(q, up["injected_errors"])
    # every error type is detected with the exact injected count
    for err in ("duplicate_row", "category_label", "missing_discount", "negative_units"):
        row = cmp_[cmp_["error_type"] == err].iloc[0]
        assert row["detected_by_eda"] == row["injected"], err


def test_quality_clean_stage_fails_on_leftover_errors(mock_dirs):
    up = loaders.load_upstream(mock_dirs["synthetic_dir"], mock_dirs["processed_dir"])
    clean = up["sales_clean"]
    q = quality.check_category_table(clean, "clean", "clean",
                                     "processed/sales_clean.parquet")
    assert (q["status"] == "FAIL").sum() == 0
    dirty = pd.concat([clean, clean.head(3)], ignore_index=True)
    dirty.loc[0, "units_sold"] = -5
    q = quality.check_category_table(dirty, "clean", "clean",
                                     "processed/sales_clean.parquet")
    failed = set(q.loc[q["status"] == "FAIL", "check"])
    assert any(c.startswith("duplicate_row") for c in failed)
    assert any(c.startswith("negative_units") for c in failed)


def test_kaggle_quality_known_problems(raw):
    if not raw.has_train:
        pytest.skip("train.csv not available")
    q, extras = quality.check_kaggle(raw)
    get = lambda chk: int(q.loc[q["check"] == chk, "rows_affected"].iloc[0])  # noqa: E731
    assert get("open (open = 1) but sales = 0") == 54
    assert get("closed days with sales = 0 (not real demand)") == 172_817
    gaps = extras["train_date_gaps"]
    h2 = gaps[(gaps["gap_start"] == "2014-07-01") & (gaps["gap_end"] == "2014-12-31")]
    assert h2["store"].nunique() == 180


# ---------------------------------------------------------------------------
# realism: good data passes, broken data fails
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def suite_inputs(mock_dirs, raw):
    up = loaders.load_upstream(mock_dirs["synthetic_dir"], mock_dirs["processed_dir"])
    df = loaders.prepare_category_table(up["sales_clean"], raw.store_states)
    kag = loaders.kaggle_joined(raw) if raw.has_train else None
    ref = realism.kaggle_reference(kag, df["store"].unique())
    return df, ref, up["weather_daily"]


def _status(results, check_prefix):
    return [r.status for r in results if r.check.startswith(check_prefix)]


def test_realism_good_data_has_no_fail(suite_inputs):
    df, ref, w = suite_inputs
    res = realism.RealismSuite(df, ref, "good", w).run()
    fails = [r.check for r in res if r.status == "FAIL"]
    assert not fails, fails


def test_realism_detects_flatlines_and_smooth_series(suite_inputs):
    df, ref, w = suite_inputs
    bad = df.copy()
    # replace demand with a constant per store x category -> flat and smooth
    bad["units_demand"] = np.where(
        bad["open"] == 1,
        bad.groupby(["store", "category_id"], observed=True)["units_demand"].transform("mean")
        .round(), 0)
    res = realism.RealismSuite(bad, ref, "flat", w).run()
    assert _status(res, "flatlines") == ["FAIL"]
    assert _status(res, "constant store x category series") == ["FAIL"]


def test_realism_detects_demand_on_closed_days(suite_inputs):
    df, ref, w = suite_inputs
    bad = df.copy()
    bad.loc[bad["open"] == 0, "demand_eur"] = 100.0
    res = realism.RealismSuite(bad, ref, "closed", w).run()
    assert _status(res, "zero demand when open = 0") == ["FAIL"]


def test_realism_detects_negative_promo_effect(suite_inputs):
    df, ref, w = suite_inputs
    bad = df.copy()
    bad.loc[bad["promo"] == 1, "units_demand"] = (bad.loc[bad["promo"] == 1, "units_demand"]
                                                  * 0.5).round()
    res = realism.RealismSuite(bad, ref, "promo", w).run()
    assert _status(res, "promo uplift positive in every category") == ["FAIL"]


def test_realism_detects_wrong_weather_direction(suite_inputs):
    df, ref, w = suite_inputs
    bad = df.copy()
    bad["temp_c"] = -bad["temp_c"]  # flips every weather relationship
    res = realism.RealismSuite(bad, ref, "weather", None).run()
    assert _status(res, "skin care share rises with temperature") == ["FAIL"]
    assert _status(res, "health & vitamins share rises with cold") == ["FAIL"]


def test_realism_stockout_band(suite_inputs):
    df, ref, w = suite_inputs
    bad = df.copy()
    bad["is_stockout"] = 0
    res = realism.RealismSuite(bad, ref, "nostock", w).run()
    assert set(_status(res, "stockout rate")) == {"FAIL"}


def test_calendar_acf_respects_missing_days():
    # a pure weekly cycle with Sundays missing must still show ACF(7) ~ 1
    idx = pd.date_range("2014-01-06", periods=7 * 60, freq="D")
    s = pd.Series(np.tile([5, 3, 2, 2, 3, 4, 0.0], 60), index=idx)
    s = s[s.index.day_of_week != 6]
    a = realism.calendar_acf(s)
    assert a[7] > 0.9 and a[14] > 0.9
