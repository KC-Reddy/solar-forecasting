"""Feature engineering for next-day solar irradiance forecasting.

Scientific framing
-------------------
The prediction target is **tomorrow's** daily-mean all-sky surface shortwave
downward irradiance, ``ALLSKY_SFC_SW_DWN(t+1)``. This is a standard proxy for
next-day PV energy output used in the solar forecasting literature: daily
energy yield of a fixed PV array is (to first order) proportional to
plane-of-array irradiance integrated over the day, so a next-day irradiance
forecast is directly usable as an energy-output forecast input.

Leakage discipline
-------------------
Every feature is constructed strictly from information available at or
before "today" (day *t*):
  * "today" features are the raw readings at day *t* (this is what makes the
    forecast "next-day": we use today's conditions to predict tomorrow's).
  * lag features use ``shift(k)`` for ``k >= 1``, i.e. strictly past days.
  * rolling means use only current and past observations (pandas
    ``rolling`` never looks ahead).
  * the target uses ``shift(-1)`` — the ONLY forward-looking operation in
    the entire module, applied exclusively to the label column.
No feature is ever computed with a negative (future-looking) shift.
"""

from typing import Any

import numpy as np
import pandas as pd

from src.utils.config import resolve_path
from src.utils.logger import get_logger

logger = get_logger(__name__)

TARGET_NAME = "target_next_day_irradiance"


def create_target(df: pd.DataFrame, target_column: str, horizon_days: int) -> pd.Series:
    """Construct the forward-looking prediction target.

    Args:
        df: Feature-source data frame, indexed by date, sorted ascending.
        target_column: Column to shift forward (typically ALLSKY_SFC_SW_DWN).
        horizon_days: Forecast horizon in days (1 = next-day forecasting).

    Returns:
        Series named TARGET_NAME containing ``target_column`` shifted
        ``-horizon_days`` (i.e., tomorrow's value aligned to today's row).
    """
    target = df[target_column].shift(-horizon_days)
    target.name = TARGET_NAME
    return target


def create_lag_features(
    df: pd.DataFrame, columns: list[str], lags: list[int]
) -> pd.DataFrame:
    """Create lagged (strictly past) versions of the given columns.

    Args:
        df: Source data frame, sorted ascending by date.
        columns: Columns to lag.
        lags: List of positive lag amounts in days (e.g. [1, 2, 3] = readings
            from 1, 2, 3 days before "today").

    Returns:
        DataFrame of lag features named ``{column}_lag{k}``.
    """
    lag_frame = {}
    for col in columns:
        if col not in df.columns:
            logger.warning("Lag feature skipped: column '%s' not found", col)
            continue
        for lag in lags:
            if lag < 1:
                raise ValueError(f"Lag must be >= 1 to avoid leakage, got {lag}")
            lag_frame[f"{col}_lag{lag}"] = df[col].shift(lag)
    return pd.DataFrame(lag_frame, index=df.index)


def create_rolling_features(
    df: pd.DataFrame, columns: list[str], windows: list[int], statistic: str = "mean"
) -> pd.DataFrame:
    """Create rolling-window statistics (e.g. 3-day / 7-day means).

    Rolling windows use only current and past observations, so they are
    computed as of "today" and remain leakage-safe when paired with a
    next-day target.

    Args:
        df: Source data frame, sorted ascending by date.
        columns: Columns to compute rolling statistics over (typically
            cloud/clearness indicators).
        windows: Window sizes in days (e.g. [3, 7]).
        statistic: Aggregation statistic; only "mean" is currently supported.

    Returns:
        DataFrame of rolling features named ``{column}_roll{window}_{statistic}``.
    """
    if statistic != "mean":
        raise NotImplementedError(f"Unsupported rolling statistic: {statistic}")

    roll_frame = {}
    for col in columns:
        if col not in df.columns:
            logger.warning("Rolling feature skipped: column '%s' not found", col)
            continue
        for window in windows:
            roll_frame[f"{col}_roll{window}_{statistic}"] = (
                df[col].rolling(window=window, min_periods=window).mean()
            )
    return pd.DataFrame(roll_frame, index=df.index)


def create_cyclical_seasonal_features(df: pd.DataFrame, period_length: float = 365.25) -> pd.DataFrame:
    """Encode day-of-year as sin/cos pairs to capture seasonality smoothly.

    A raw day-of-year integer creates a false discontinuity between day 365
    and day 1. Sin/cos cyclical encoding is standard practice in solar
    forecasting literature (irradiance has strong, smooth annual
    periodicity driven by solar geometry) and avoids that discontinuity.

    Args:
        df: Source data frame with a DatetimeIndex.
        period_length: Period of the cycle in days (365.25 accounts for
            leap years).

    Returns:
        DataFrame with 'day_of_year_sin' and 'day_of_year_cos' columns.
    """
    day_of_year = df.index.dayofyear.astype(float)
    angle = 2 * np.pi * day_of_year / period_length
    return pd.DataFrame(
        {"day_of_year_sin": np.sin(angle), "day_of_year_cos": np.cos(angle)},
        index=df.index,
    )


def build_feature_set(df: pd.DataFrame, config: dict[str, Any]) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Assemble the full leakage-safe feature matrix and target vector.

    Args:
        df: Validated raw daily data frame, indexed by date, sorted ascending.
        config: Full pipeline configuration.

    Returns:
        Tuple of:
          * X: feature matrix (rows with any NaN from warm-up lags/rolling
            windows or a missing final-day target are dropped)
          * y: target vector aligned to X's index
          * full_df: X, y, and the original raw columns concatenated
            (index-aligned, NaN rows dropped) — useful for correlation
            heatmaps and condition breakdowns that need raw columns like
            ALLSKY_KT alongside engineered features.
    """
    feat_cfg = config["features"]
    df = df.sort_index()

    today_features = df.copy()
    today_features.columns = [f"{c}_today" for c in df.columns]

    lag_df = create_lag_features(
        df, feat_cfg["lag_features"]["columns"], feat_cfg["lag_features"]["lags"]
    )
    rolling_df = create_rolling_features(
        df,
        feat_cfg["rolling_features"]["columns"],
        feat_cfg["rolling_features"]["windows"],
        feat_cfg["rolling_features"]["statistic"],
    )

    cyclical_df = pd.DataFrame(index=df.index)
    if feat_cfg["cyclical_encoding"]["enabled"]:
        cyclical_df = create_cyclical_seasonal_features(
            df, feat_cfg["cyclical_encoding"]["period_length"]
        )

    target = create_target(df, feat_cfg["target_column"], feat_cfg["target_horizon_days"])

    # Not a model feature (would leak tomorrow's sky condition into training)
    # — kept purely as metadata so evaluation/conditions.py can classify each
    # test day as clear-sky vs. cloudy based on the *actual* outcome day.
    clear_sky_col = config.get("evaluation", {}).get("clear_sky_column", "ALLSKY_KT")
    target_day_condition = df[clear_sky_col].shift(-feat_cfg["target_horizon_days"])
    target_day_condition.name = "target_day_condition_kt"

    feature_matrix = pd.concat([today_features, lag_df, rolling_df, cyclical_df], axis=1)

    combined = pd.concat([feature_matrix, target, target_day_condition], axis=1)
    n_before = len(combined)
    combined = combined.dropna()
    n_after = len(combined)
    logger.info(
        "Feature engineering: %d rows before NaN drop (warm-up lags + final-day target), "
        "%d rows after (%d dropped)",
        n_before, n_after, n_before - n_after,
    )

    X = combined.drop(columns=[TARGET_NAME, "target_day_condition_kt"])
    y = combined[TARGET_NAME]

    full_df = pd.concat(
        [X, y, combined["target_day_condition_kt"], df.loc[combined.index]], axis=1
    )
    full_df = full_df.loc[:, ~full_df.columns.duplicated()]

    engineered_path = resolve_path(feat_cfg["engineered_csv_path"])
    engineered_path.parent.mkdir(parents=True, exist_ok=True)
    full_df.to_csv(engineered_path, index_label="date")
    logger.info("Saved engineered feature set to %s (%d rows, %d feature columns)",
                engineered_path, len(X), X.shape[1])

    return X, y, full_df
