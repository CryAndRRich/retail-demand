import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from eda import config as C  # noqa: E402


@pytest.fixture(scope="session")
def mock_dirs(tmp_path_factory):
    """Small mock upstream (8 stores) built once per test session."""
    if not (C.DEFAULT_RAW_DIR / "store.csv").exists():
        pytest.skip("data/raw/store.csv not available")
    from eda.mock_data import build_mock
    out = tmp_path_factory.mktemp("mock_upstream")
    return build_mock(C.DEFAULT_RAW_DIR, out, n_stores=8)


@pytest.fixture(scope="session")
def raw():
    from eda.loaders import load_raw
    return load_raw(C.DEFAULT_RAW_DIR)
