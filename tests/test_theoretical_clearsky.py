"""Unit tests for the pvlib clear-sky features in src/features/engineering.py."""

import numpy as np
import pandas as pd
import pytest

from src.features.engineering import (
    GCS_NEXT_DAY,
    GCS_TODAY,
    build_feature_set,
    create_theoretical_clearsky_features,
    theoretical_clearsky_daily,
)

MUSCAT = {"latitude": 23.5330, "longitude": 58.5922, "altitude_m": 10}


def test_theoretical_clearsky_is_positive_and_plausible_for_muscat():
    dates = pd.date_range("2023-01-01", "2023-12-31", freq="D")
    gcs = theoretical_clearsky_daily(dates, **MUSCAT)
    assert (gcs > 0).all()
    assert 3.5 < gcs.min() < 6.0     # winter solstice region
    assert 6.5 < gcs.max() < 8.5     # summer, kWh/m2/day
    assert gcs.idxmax().month in (4, 5, 6, 7, 8)


def test_clearsky_next_day_is_next_rows_today(synthetic_daily_df):
    out = create_theoretical_clearsky_features(synthetic_daily_df, MUSCAT, {"model": "ineichen", "step_minutes": 10})
    assert np.allclose(out[GCS_NEXT_DAY].iloc[:-1].to_numpy(), out[GCS_TODAY].iloc[1:].to_numpy())


def test_clearsky_does_not_depend_on_observations(synthetic_daily_df):
    altered = synthetic_daily_df.copy()
    altered["ALLSKY_SFC_SW_DWN"] = 0.0
    a = create_theoretical_clearsky_features(synthetic_daily_df, MUSCAT, {})
    b = create_theoretical_clearsky_features(altered, MUSCAT, {})
    pd.testing.assert_frame_equal(a, b)


def test_build_feature_set_adds_clearsky_columns_without_leakage(synthetic_daily_df, base_config, tmp_path, monkeypatch):
    import src.utils.config as config_module

    monkeypatch.setattr(config_module, "PROJECT_ROOT", tmp_path)
    (tmp_path / "data" / "processed").mkdir(parents=True)
    base_config["features"]["theoretical_clearsky"] = {"enabled": True, "model": "ineichen", "step_minutes": 10}
    X, y, full_df = build_feature_set(synthetic_daily_df, base_config)
    assert GCS_TODAY in X.columns and GCS_NEXT_DAY in X.columns
    assert not X.isna().any().any()
    # last raw day has no target and must be dropped even though its clear-sky value exists
    assert synthetic_daily_df.index[-1] not in X.index
