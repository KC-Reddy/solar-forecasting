"""Unit tests for src/data/validate.py."""

import numpy as np
import pandas as pd
import pytest

import src.utils.config as config_module
from src.data.validate import (
    DataValidationError,
    check_missing_values,
    check_physical_ranges,
    validate_data,
    validate_schema,
)


@pytest.fixture
def isolated_project_root(tmp_path, monkeypatch):
    """Redirect resolve_path() output to a throwaway directory.

    resolve_path() resolves relative to the real project root regardless of
    cwd (so main.py works from any invocation directory), so tests must
    patch PROJECT_ROOT itself rather than monkeypatch.chdir() to avoid
    writing test artifacts into the real data/processed/ directory.
    """
    monkeypatch.setattr(config_module, "PROJECT_ROOT", tmp_path)
    (tmp_path / "data" / "processed").mkdir(parents=True)
    return tmp_path


def test_validate_schema_detects_missing_columns(synthetic_daily_df):
    report = validate_schema(synthetic_daily_df, expected_columns=["ALLSKY_SFC_SW_DWN", "NOT_PRESENT"])
    assert "NOT_PRESENT" in report["missing_columns"]
    assert "ALLSKY_SFC_SW_DWN" not in report["missing_columns"]


def test_validate_schema_no_missing_when_all_present(synthetic_daily_df):
    report = validate_schema(synthetic_daily_df, expected_columns=["ALLSKY_SFC_SW_DWN", "T2M"])
    assert report["missing_columns"] == []


def test_check_missing_values_counts_nans(synthetic_daily_df):
    df = synthetic_daily_df.copy()
    df.loc[df.index[0:3], "T2M"] = np.nan
    report = check_missing_values(df)
    assert report["T2M"]["count"] == 3
    assert report["ALLSKY_SFC_SW_DWN"]["count"] == 0


def test_check_physical_ranges_flags_out_of_bounds(synthetic_daily_df):
    df = synthetic_daily_df.copy()
    df.loc[df.index[0], "RH2M"] = 150.0  # impossible relative humidity
    df.loc[df.index[1], "ALLSKY_SFC_SW_DWN"] = -10.0  # impossible negative irradiance

    ranges = {
        "RH2M": {"min": 0, "max": 100},
        "ALLSKY_SFC_SW_DWN": {"min": 0, "max": 550},
    }
    report = check_physical_ranges(df, ranges)
    assert report["RH2M"]["n_violations"] == 1
    assert report["ALLSKY_SFC_SW_DWN"]["n_violations"] == 1


def test_check_physical_ranges_no_violations_on_clean_data(synthetic_daily_df):
    ranges = {
        "RH2M": {"min": 0, "max": 100},
        "ALLSKY_KT": {"min": 0, "max": 1.1},
    }
    report = check_physical_ranges(synthetic_daily_df, ranges)
    assert report["RH2M"]["n_violations"] == 0
    assert report["ALLSKY_KT"]["n_violations"] == 0


def test_validate_data_raises_when_missingness_too_high(synthetic_daily_df, base_config, isolated_project_root):
    df = synthetic_daily_df.copy()
    # Overall missing fraction is averaged across ALL columns, so wipe out
    # half of three of the six columns to push the overall fraction to 25%
    # (> the 15% max_allowed_missing_fraction in base_config).
    half = len(df) // 2
    for col in ("T2M", "RH2M", "WS2M"):
        df.loc[df.index[:half], col] = np.nan

    with pytest.raises(DataValidationError):
        validate_data(df, base_config)


def test_validate_data_passes_on_clean_data(synthetic_daily_df, base_config, isolated_project_root):
    report = validate_data(synthetic_daily_df, base_config)
    assert report["n_rows"] == len(synthetic_daily_df)
    assert report["missing_values"]["overall_fraction"] == 0.0
