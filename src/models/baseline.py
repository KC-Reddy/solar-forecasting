"""Naive persistence baseline: tomorrow's irradiance = today's irradiance.

Persistence is the standard baseline in solar forecasting research: it is
trivially cheap to compute and hard to beat on clear-sky days (where
irradiance is highly autocorrelated day-to-day), but degrades sharply under
rapidly changing cloud cover. Any learned model must beat persistence to be
scientifically interesting, and the size of its advantage is expected to be
concentrated on cloudy days — which is exactly what
``src/evaluation/conditions.py`` tests for.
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
