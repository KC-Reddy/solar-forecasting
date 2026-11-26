"""Learned forecasting models: Random Forest and XGBoost regressors.

Both models are thin, config-driven wrappers around their respective
libraries so that every hyperparameter lives in config.yaml (no hardcoded
values), and both expose a uniform ``fit`` / ``predict`` /
``feature_importances_`` interface for the evaluation harness.
"""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from src.utils.logger import get_logger

logger = get_logger(__name__)


class RandomForestForecaster:
    """Random Forest regressor wrapper for next-day irradiance forecasting."""

    def __init__(self, params: dict[str, Any], random_seed: int) -> None:
        self.params = dict(params)
        self.random_seed = random_seed
        self.model = RandomForestRegressor(random_state=random_seed, **self.params)
        self._feature_names: list[str] | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "RandomForestForecaster":
        self._feature_names = list(X.columns)
        self.model.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X)

    @property
    def feature_importances_(self) -> pd.Series:
        if self._feature_names is None:
            raise RuntimeError("Model must be fit before accessing feature importances")
        return pd.Series(self.model.feature_importances_, index=self._feature_names).sort_values(
            ascending=False
        )


class XGBoostForecaster:
    """XGBoost regressor wrapper for next-day irradiance forecasting."""

    def __init__(self, params: dict[str, Any], random_seed: int) -> None:
        self.params = dict(params)
        self.random_seed = random_seed
        self.model = XGBRegressor(
            random_state=random_seed,
            objective="reg:squarederror",
            **self.params,
        )
        self._feature_names: list[str] | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "XGBoostForecaster":
        self._feature_names = list(X.columns)
        self.model.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X)

    @property
    def feature_importances_(self) -> pd.Series:
        if self._feature_names is None:
            raise RuntimeError("Model must be fit before accessing feature importances")
        return pd.Series(self.model.feature_importances_, index=self._feature_names).sort_values(
            ascending=False
        )


LEARNED_MODEL_CLASSES = {
    "RandomForest": RandomForestForecaster,
    "XGBoost": XGBoostForecaster,
}
LEARNED_MODEL_CONFIG_KEYS = {"RandomForest": "random_forest", "XGBoost": "xgboost"}


def build_learned_model(name: str, params: dict[str, Any], seed: int) -> Any:
    """Instantiate one learned model by name with explicit parameters.

    Args:
        name: "RandomForest" or "XGBoost".
        params: Hyperparameters passed to the underlying estimator.
        seed: Random seed.

    Returns:
        A fresh, unfit forecaster instance.
    """
    return LEARNED_MODEL_CLASSES[name](params, seed)


def build_models(config: dict[str, Any], include_baselines: bool = True) -> dict[str, Any]:
    """Instantiate all configured models (baselines + learned models).

    Args:
        config: Full pipeline configuration.
        include_baselines: If False, return only the learned models (used by
            feature ablation, where baseline columns may be removed).

    Returns:
        Dict mapping model name -> fresh (unfit) model instance. The v0 keys
        ("Persistence", "RandomForest", "XGBoost") are unchanged; v1 adds
        "SmartPersistence" and "Climatology" when theoretical clear-sky
        features are enabled.
    """
    from src.models.baseline import (
        ClimatologyBaseline,
        NaivePersistenceBaseline,
        SmartPersistenceBaseline,
    )

    seed = config["random_seed"]
    models_cfg = config["models"]

    models: dict[str, Any] = {}
    if include_baselines:
        models["Persistence"] = NaivePersistenceBaseline()
        if config["features"].get("theoretical_clearsky", {}).get("enabled", False):
            models["SmartPersistence"] = SmartPersistenceBaseline()
        models["Climatology"] = ClimatologyBaseline(
            window_days=models_cfg.get("climatology", {}).get("window_days", 7)
        )
    models["RandomForest"] = RandomForestForecaster(models_cfg["random_forest"], seed)
    models["XGBoost"] = XGBoostForecaster(models_cfg["xgboost"], seed)
    return models
