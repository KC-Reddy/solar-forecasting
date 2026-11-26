"""Reference forecasts: naive persistence, smart persistence and climatology.

Naive persistence is the standard baseline in solar forecasting research: it
is trivially cheap to compute and hard to beat on clear-sky days (where
irradiance is highly autocorrelated day-to-day), but degrades sharply under
rapidly changing cloud cover.

Journal-standard reporting needs two further references (v1):

* Smart persistence keeps today's clear-sky index instead of today's
  irradiance. It removes the part of day-to-day change that is explained by
  solar geometry alone, so it is the stricter benchmark.
* Climatology predicts the multi-year average for the calendar day. Skill
  against it shows whether a model carries any information beyond the season.

All three expose the same ``fit`` / ``predict`` interface as the learned
models, so they run through the same evaluation harness.
"""

from typing import Any

import numpy as np
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


class NaivePersistenceBaseline:
    """Predicts tomorrow's irradiance as equal to today's irradiance.

    Implements a scikit-learn-compatible ``fit``/``predict`` interface so it
    can be dropped into the same evaluation harness as the learned models.
    """

    def __init__(self, today_irradiance_column: str = "ALLSKY_SFC_SW_DWN_today") -> None:
        self.today_irradiance_column = today_irradiance_column
        self._is_fitted = False

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray | None = None) -> "NaivePersistenceBaseline":
        """No-op fit (persistence has no learnable parameters).

        Args:
            X: Feature matrix (must contain ``today_irradiance_column``).
            y: Ignored; present for interface compatibility.

        Returns:
            self
        """
        if self.today_irradiance_column not in X.columns:
            raise ValueError(
                f"NaivePersistenceBaseline requires column '{self.today_irradiance_column}' "
                f"in X, got columns: {list(X.columns)}"
            )
        self._is_fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict tomorrow's irradiance as today's observed irradiance.

        Args:
            X: Feature matrix containing ``today_irradiance_column``.

        Returns:
            Array of predictions.
        """
        if not self._is_fitted:
            raise RuntimeError("NaivePersistenceBaseline must be fit before predict()")
        return X[self.today_irradiance_column].to_numpy()

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        return {"today_irradiance_column": self.today_irradiance_column}


class SmartPersistenceBaseline:
    """Predicts tomorrow's irradiance from today's clear-sky index.

    ``forecast(t+1) = (G(t) / Gcs(t)) * Gcs(t+1)``, where ``G`` is observed
    daily irradiance and ``Gcs`` is the theoretical clear-sky irradiance from
    pvlib. ``Gcs`` for both days depends only on the calendar date, so the
    forecast uses no information from after day t.
    """

    def __init__(
        self,
        today_irradiance_column: str = "ALLSKY_SFC_SW_DWN_today",
        clearsky_today_column: str = "GCS_THEORY_today",
        clearsky_next_day_column: str = "GCS_THEORY_next_day",
    ) -> None:
        self.today_irradiance_column = today_irradiance_column
        self.clearsky_today_column = clearsky_today_column
        self.clearsky_next_day_column = clearsky_next_day_column
        self._is_fitted = False

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray | None = None) -> "SmartPersistenceBaseline":
        """No-op fit; checks that the required columns are present."""
        required = [self.today_irradiance_column, self.clearsky_today_column, self.clearsky_next_day_column]
        missing = [c for c in required if c not in X.columns]
        if missing:
            raise ValueError(f"SmartPersistenceBaseline requires columns {missing} in X")
        self._is_fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict tomorrow's irradiance as today's clear-sky index times tomorrow's clear-sky value."""
        if not self._is_fitted:
            raise RuntimeError("SmartPersistenceBaseline must be fit before predict()")
        clearsky_index = X[self.today_irradiance_column] / X[self.clearsky_today_column]
        return (clearsky_index * X[self.clearsky_next_day_column]).to_numpy()

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        return {
            "today_irradiance_column": self.today_irradiance_column,
            "clearsky_today_column": self.clearsky_today_column,
            "clearsky_next_day_column": self.clearsky_next_day_column,
        }


class ClimatologyBaseline:
    """Predicts the training-years mean for the target's calendar day.

    ``fit`` averages the target by the day of the year it falls on (the row
    date plus one day), then smooths the 366-day profile with a circular
    moving average of +/- ``window_days``. Only the training rows passed to
    ``fit`` are used, so each cross-validation fold sees training years only.
    """

    def __init__(self, window_days: int = 7, horizon_days: int = 1) -> None:
        self.window_days = window_days
        self.horizon_days = horizon_days
        self._profile: np.ndarray | None = None

    def _target_day_of_year(self, index: pd.DatetimeIndex) -> np.ndarray:
        return (index + pd.Timedelta(days=self.horizon_days)).dayofyear.to_numpy() - 1

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "ClimatologyBaseline":
        """Compute the smoothed day-of-year mean of the target on the training rows."""
        doy = self._target_day_of_year(pd.DatetimeIndex(X.index))
        values = np.asarray(y, dtype=float)
        sums = np.bincount(doy, weights=values, minlength=366)
        counts = np.bincount(doy, minlength=366).astype(float)

        # Circular moving average over day-of-year, weighted by sample counts.
        kernel_sums = np.zeros(366)
        kernel_counts = np.zeros(366)
        for shift in range(-self.window_days, self.window_days + 1):
            kernel_sums += np.roll(sums, shift)
            kernel_counts += np.roll(counts, shift)
        overall_mean = float(values.mean())
        self._profile = np.where(kernel_counts > 0, kernel_sums / np.maximum(kernel_counts, 1.0), overall_mean)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return the smoothed climatological value for each row's target day."""
        if self._profile is None:
            raise RuntimeError("ClimatologyBaseline must be fit before predict()")
        return self._profile[self._target_day_of_year(pd.DatetimeIndex(X.index))]

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        return {"window_days": self.window_days, "horizon_days": self.horizon_days}
