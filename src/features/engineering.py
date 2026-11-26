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
  * theoretical clear-sky irradiance depends only on the calendar date and the
    site, never on any observation, so tomorrow's value is known today.
  * the target uses ``shift(-1)`` — the ONLY forward-looking operation applied
    to observed data, and it is applied exclusively to the label column and to
    the post-hoc condition metadata (which is never a model input).
"""

from typing import Any

import numpy as np
import pandas as pd

from src.utils.config import resolve_path
from src.utils.logger import get_logger

logger = get_logger(__name__)

TARGET_NAME = "target_next_day_irradiance"
GCS_TODAY = "GCS_THEORY_today"
GCS_NEXT_DAY = "GCS_THEORY_next_day"

# Post-hoc condition metadata: target-day values used only to stratify the
# evaluation (evaluation/conditions.py), never as model inputs.
CONDITION_KT = "target_day_condition_kt"
CONDITION_CLOUD = "target_day_cloud_amt"
CONDITION_AOD = "target_day_aod"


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


def theoretical_clearsky_daily(
    dates: pd.DatetimeIndex,
    latitude: float,
    longitude: float,
    altitude_m: float,
    model: str = "ineichen",
    step_minutes: int = 10,
) -> pd.Series:
    """Daily theoretical clear-sky irradiance from pvlib, in kWh/m2/day.

    The model sees only the date and the site, so the result contains no
    information about the weather on any day. Each calendar day is integrated
    over its local solar day: the 24 hours starting at local solar midnight,
    which is offset from UTC midnight by ``longitude / 15`` hours. This matches
    NASA POWER's daily-mean convention closely enough for a ratio-based
    reference.

    Args:
        dates: Days to compute (DatetimeIndex, midnight timestamps).
        latitude: Site latitude in degrees north.
        longitude: Site longitude in degrees east.
        altitude_m: Site altitude in metres.
        model: pvlib clear-sky model name (default "ineichen", which uses a
            climatological Linke turbidity table bundled with pvlib).
        step_minutes: Integration time step in minutes.

    Returns:
        Series indexed by ``dates`` with clear-sky global horizontal
        irradiance integrated over the day (kWh/m2/day).
    """
    import pvlib

    steps_per_day = int(24 * 60 / step_minutes)
    minute_offsets = pd.to_timedelta(np.arange(steps_per_day) * step_minutes, unit="m")
    solar_offset = pd.Timedelta(hours=longitude / 15.0)

    day_starts = pd.DatetimeIndex(dates).normalize()
    all_times = (day_starts.values[:, None] + minute_offsets.values[None, :]).ravel()
    all_times = pd.DatetimeIndex(all_times) - solar_offset
    all_times = all_times.tz_localize("UTC")

    site = pvlib.location.Location(latitude, longitude, altitude=altitude_m)
    ghi = site.get_clearsky(all_times, model=model)["ghi"].to_numpy()
    daily_kwh = ghi.reshape(len(day_starts), steps_per_day).sum(axis=1) * (step_minutes / 60.0) / 1000.0
    return pd.Series(daily_kwh, index=day_starts, name="GCS_THEORY")


def create_theoretical_clearsky_features(
    df: pd.DataFrame, location_cfg: dict[str, Any], clearsky_cfg: dict[str, Any]
) -> pd.DataFrame:
    """Theoretical clear-sky irradiance for today and for tomorrow.

    Both columns are deterministic functions of the calendar date, so using
    tomorrow's value as a feature at forecast time is leakage-free: it is the
    same kind of information as the day-of-year encoding.

    Args:
        df: Source data frame with a daily DatetimeIndex.
        location_cfg: ``location`` block of config.yaml.
        clearsky_cfg: ``features.theoretical_clearsky`` block of config.yaml.

    Returns:
        DataFrame with ``GCS_THEORY_today`` and ``GCS_THEORY_next_day``.
    """
    extended = df.index.append(pd.DatetimeIndex([df.index[-1] + pd.Timedelta(days=1)]))
    gcs = theoretical_clearsky_daily(
        extended,
        latitude=location_cfg["latitude"],
        longitude=location_cfg["longitude"],
        altitude_m=location_cfg.get("altitude_m", 0.0),
        model=clearsky_cfg.get("model", "ineichen"),
        step_minutes=clearsky_cfg.get("step_minutes", 10),
    )
    today = gcs.loc[df.index]
    next_day = pd.Series(gcs.shift(-1).loc[df.index].to_numpy(), index=df.index)
    return pd.DataFrame({GCS_TODAY: today.to_numpy(), GCS_NEXT_DAY: next_day.to_numpy()}, index=df.index)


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
          * full_df: X, y, the target-day condition metadata and the original
            raw columns concatenated (index-aligned, NaN rows dropped) — used
            for correlation heatmaps and condition breakdowns that need raw
            columns like ALLSKY_KT alongside engineered features.
    """
    feat_cfg = config["features"]
    horizon = feat_cfg["target_horizon_days"]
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

    clearsky_df = pd.DataFrame(index=df.index)
    clearsky_cfg = feat_cfg.get("theoretical_clearsky", {})
    if clearsky_cfg.get("enabled", False):
        clearsky_df = create_theoretical_clearsky_features(df, config["location"], clearsky_cfg)

    target = create_target(df, feat_cfg["target_column"], horizon)

    # Not model features (they would leak tomorrow's sky condition into
    # training) — kept purely as metadata so evaluation/conditions.py can
    # classify each test day from the *actual* outcome day.
    clear_sky_col = config.get("evaluation", {}).get("clear_sky_column", "ALLSKY_KT")
    metadata = {CONDITION_KT: df[clear_sky_col].shift(-horizon)}
    if "CLOUD_AMT" in df.columns:
        metadata[CONDITION_CLOUD] = df["CLOUD_AMT"].shift(-horizon)
    if "AOD_55" in df.columns:
        metadata[CONDITION_AOD] = df["AOD_55"].shift(-horizon)
    metadata_df = pd.DataFrame(metadata, index=df.index)

    feature_matrix = pd.concat(
        [today_features, lag_df, rolling_df, cyclical_df, clearsky_df], axis=1
    )

    combined = pd.concat([feature_matrix, target, metadata_df], axis=1)
    n_before = len(combined)
    combined = combined.dropna()
    n_after = len(combined)
    logger.info(
        "Feature engineering: %d rows before NaN drop (warm-up lags + final-day target), "
        "%d rows after (%d dropped)",
        n_before, n_after, n_before - n_after,
    )

    X = combined.drop(columns=[TARGET_NAME, *metadata_df.columns])
    y = combined[TARGET_NAME]

    full_df = pd.concat(
        [X, y, combined[list(metadata_df.columns)], df.loc[combined.index]], axis=1
    )
    full_df = full_df.loc[:, ~full_df.columns.duplicated()]

    engineered_path = resolve_path(feat_cfg["engineered_csv_path"])
    engineered_path.parent.mkdir(parents=True, exist_ok=True)
    full_df.to_csv(engineered_path, index_label="date")
    logger.info("Saved engineered feature set to %s (%d rows, %d feature columns)",
                engineered_path, len(X), X.shape[1])

    return X, y, full_df
