"""Shared pytest fixtures."""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def synthetic_daily_df() -> pd.DataFrame:
    """A small, deterministic synthetic daily weather/irradiance data frame.

    Irradiance columns are in kWh/m2/day, the unit of the real NASA POWER data
    (v0 used W/m2-scale values here, which did not match the real data).
    """
    rng = np.random.default_rng(42)
    dates = pd.date_range("2023-01-01", periods=40, freq="D")
    n = len(dates)
    df = pd.DataFrame(
        {
            "ALLSKY_SFC_SW_DWN": rng.uniform(3.0, 7.0, n),
            "CLRSKY_SFC_SW_DWN": rng.uniform(5.0, 7.5, n),
            "ALLSKY_KT": rng.uniform(0.3, 0.9, n),
            "T2M": rng.uniform(20, 35, n),
            "RH2M": rng.uniform(20, 80, n),
            "WS2M": rng.uniform(1, 8, n),
        },
        index=dates,
    )
    df.index.name = "date"
    return df


@pytest.fixture
def base_config() -> dict:
    return {
        "random_seed": 42,
        "location": {"name": "Muscat, Oman", "latitude": 23.5330, "longitude": 58.5922, "altitude_m": 10},
        "features": {
            "target_column": "ALLSKY_SFC_SW_DWN",
            "target_horizon_days": 1,
            "lag_features": {
                "columns": ["ALLSKY_SFC_SW_DWN", "ALLSKY_KT"],
                "lags": [1, 2, 3],
            },
            "rolling_features": {
                "columns": ["ALLSKY_KT"],
                "windows": [3, 7],
                "statistic": "mean",
            },
            "cyclical_encoding": {"enabled": True, "period_column": "day_of_year", "period_length": 365.25},
            "engineered_csv_path": "data/processed/_test_solar_features.csv",
        },
        "evaluation": {"clear_sky_column": "ALLSKY_KT"},
        "validation": {
            "expected_columns": [
                "ALLSKY_SFC_SW_DWN", "CLRSKY_SFC_SW_DWN", "ALLSKY_KT", "T2M", "RH2M", "WS2M",
            ],
            "physical_ranges": {
                "ALLSKY_SFC_SW_DWN": {"min": 0, "max": 12},
                "CLRSKY_SFC_SW_DWN": {"min": 0, "max": 12},
                "ALLSKY_KT": {"min": 0, "max": 1.1},
                "RH2M": {"min": 0, "max": 100},
                "WS2M": {"min": 0, "max": 60},
                "T2M": {"min": -40, "max": 60},
            },
            "max_allowed_missing_fraction": 0.15,
            "validation_report_path": "data/processed/_test_validation_report.json",
        },
    }
