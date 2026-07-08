"""Unit tests for src/features/engineering.py — correctness and leakage safety."""

import numpy as np
import pandas as pd
import pytest

import src.utils.config as config_module
from src.features.engineering import (
    TARGET_NAME,
    build_feature_set,
    create_cyclical_seasonal_features,
    create_lag_features,
    create_rolling_features,
    create_target,
)


@pytest.fixture
def isolated_project_root(tmp_path, monkeypatch):
    """Redirect resolve_path() output to a throwaway directory.

    resolve_path() resolves relative to the real project root regardless of
    cwd, so tests must patch PROJECT_ROOT itself (not monkeypatch.chdir()) to
    avoid writing test artifacts into the real data/processed/ directory.
    """
    monkeypatch.setattr(config_module, "PROJECT_ROOT", tmp_path)
    (tmp_path / "data" / "processed").mkdir(parents=True)
    return tmp_path


def test_create_target_shifts_forward_by_horizon(synthetic_daily_df):
    target = create_target(synthetic_daily_df, "ALLSKY_SFC_SW_DWN", horizon_days=1)
    # target at day d must equal the raw value at day d+1
    assert target.iloc[0] == pytest.approx(synthetic_daily_df["ALLSKY_SFC_SW_DWN"].iloc[1])
    assert target.iloc[-1] != target.iloc[-1]  # last value is NaN (no day after last)
    assert target.name == TARGET_NAME


def test_create_lag_features_use_only_past_values(synthetic_daily_df):
    lag_df = create_lag_features(synthetic_daily_df, ["ALLSKY_KT"], lags=[1, 2, 3])
    for lag in (1, 2, 3):
        col = f"ALLSKY_KT_lag{lag}"
        assert col in lag_df.columns
        # value at row i should equal the raw value at row i-lag
        assert lag_df[col].iloc[lag] == pytest.approx(synthetic_daily_df["ALLSKY_KT"].iloc[0])
        assert lag_df[col].iloc[:lag].isna().all()


def test_create_lag_features_rejects_non_positive_lag(synthetic_daily_df):
    with pytest.raises(ValueError):
        create_lag_features(synthetic_daily_df, ["ALLSKY_KT"], lags=[0])


def test_create_lag_features_skips_missing_column(synthetic_daily_df):
    lag_df = create_lag_features(synthetic_daily_df, ["NOT_A_REAL_COLUMN"], lags=[1])
    assert lag_df.empty or "NOT_A_REAL_COLUMN_lag1" not in lag_df.columns


def test_create_rolling_features_matches_manual_mean(synthetic_daily_df):
    roll_df = create_rolling_features(synthetic_daily_df, ["ALLSKY_KT"], windows=[3], statistic="mean")
    col = "ALLSKY_KT_roll3_mean"
    manual_mean = synthetic_daily_df["ALLSKY_KT"].iloc[0:3].mean()
    assert roll_df[col].iloc[2] == pytest.approx(manual_mean)
    # warm-up period (first window-1 rows) must be NaN, never leak future data
    assert roll_df[col].iloc[:2].isna().all()


def test_create_cyclical_seasonal_features_bounded_and_periodic():
    dates = pd.date_range("2023-01-01", periods=400, freq="D")
    df = pd.DataFrame(index=dates)
    cyc = create_cyclical_seasonal_features(df, period_length=365.25)
    assert (cyc["day_of_year_sin"].abs() <= 1.0 + 1e-9).all()
    assert (cyc["day_of_year_cos"].abs() <= 1.0 + 1e-9).all()
    # values one full period apart should be nearly identical
    assert cyc["day_of_year_sin"].iloc[0] == pytest.approx(cyc["day_of_year_sin"].iloc[365], abs=1e-2)


def test_build_feature_set_has_no_leakage(synthetic_daily_df, base_config, isolated_project_root):
    X, y, full_df = build_feature_set(synthetic_daily_df, base_config)

    # The target for a given date must equal tomorrow's raw irradiance, never today's.
    for date in X.index[:5]:
        next_day = date + pd.Timedelta(days=1)
        if next_day in synthetic_daily_df.index:
            expected = synthetic_daily_df.loc[next_day, "ALLSKY_SFC_SW_DWN"]
            assert y.loc[date] == pytest.approx(expected)

    # "today" features must equal same-day raw readings (not shifted forward).
    for date in X.index[:5]:
        assert X.loc[date, "ALLSKY_SFC_SW_DWN_today"] == pytest.approx(
            synthetic_daily_df.loc[date, "ALLSKY_SFC_SW_DWN"]
        )

    # No NaNs should survive into the final feature matrix or target.
    assert not X.isna().any().any()
    assert not y.isna().any()


def test_build_feature_set_drops_last_row_with_no_target(synthetic_daily_df, base_config, isolated_project_root):
    X, y, full_df = build_feature_set(synthetic_daily_df, base_config)
    assert synthetic_daily_df.index[-1] not in X.index
