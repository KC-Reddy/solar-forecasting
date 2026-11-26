"""Nested time-series hyperparameter tuning.

``TunedForecaster`` wraps a learned model behind the same ``fit`` / ``predict``
interface as every other model, so the existing cross-validation harness
evaluates it unchanged. Each call to ``fit`` receives only the outer fold's
training block. Inside it, the search validates candidate settings on the last
few years of that block (an expanding window), then refits the best setting on
the whole block. The outer test year is never seen by the search, which is what
makes the evaluation nested and keeps the tuned scores honest.

The default configuration from config.yaml is always one of the candidates, so
tuning can only move away from it when the validation years prefer another
setting.
"""

from typing import Any

import numpy as np
import pandas as pd

from src.evaluation.metrics import expanding_year_splits
from src.models.forecaster import build_learned_model
from src.utils.logger import get_logger

logger = get_logger(__name__)


def sample_candidates(
    grid: dict[str, list[Any]], default_params: dict[str, Any], n_iter: int, rng: np.random.Generator
) -> list[dict[str, Any]]:
    """Draw random hyperparameter settings from a grid, plus the default setting.

    Args:
        grid: Parameter name -> list of allowed values.
        default_params: The default setting from config.yaml (always candidate 0).
        n_iter: Number of random settings to add.
        rng: Seeded random generator.

    Returns:
        List of candidate parameter dicts (each merged over ``default_params``),
        without duplicates.
    """
    candidates = [dict(default_params)]
    seen = {tuple(sorted((k, str(v)) for k, v in default_params.items()))}
    attempts = 0
    while len(candidates) < n_iter + 1 and attempts < 50 * (n_iter + 1):
        attempts += 1
        draw = {key: values[int(rng.integers(0, len(values)))] for key, values in grid.items()}
        merged = {**default_params, **draw}
        signature = tuple(sorted((k, str(v)) for k, v in merged.items()))
        if signature in seen:
            continue
        seen.add(signature)
        candidates.append(merged)
    return candidates


class TunedForecaster:
    """A learned model whose hyperparameters are chosen inside each training block."""

    def __init__(
        self,
        model_name: str,
        default_params: dict[str, Any],
        grid: dict[str, list[Any]],
        seed: int,
        inner_test_years: int = 2,
        n_iter: int = 6,
        search_n_estimators_cap: int | None = 150,
    ) -> None:
        self.model_name = model_name
        self.default_params = dict(default_params)
        self.grid = grid
        self.seed = seed
        self.inner_test_years = inner_test_years
        self.n_iter = n_iter
        self.search_n_estimators_cap = search_n_estimators_cap
        self.model: Any = None
        self._inner: Any = None
        self.history: list[dict[str, Any]] = []

    def _search_params(self, params: dict[str, Any]) -> dict[str, Any]:
        """Lighter copy of a setting used only while searching."""
        light = dict(params)
        if self.search_n_estimators_cap and "n_estimators" in light:
            light["n_estimators"] = min(light["n_estimators"], self.search_n_estimators_cap)
        return light

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "TunedForecaster":
        """Search on the inner validation years of ``X``, then refit the best setting on all of ``X``."""
        y_series = pd.Series(np.asarray(y), index=X.index)
        rng = np.random.default_rng(self.seed)
        candidates = sample_candidates(self.grid, self.default_params, self.n_iter, rng)
        inner_splits = list(expanding_year_splits(X.index, min_train_years=1, last_n_test_years=self.inner_test_years))

        best_params, best_score, scores = self.default_params, np.inf, []
        if inner_splits:
            for params in candidates:
                fold_rmse = []
                for train_idx, test_idx, _ in inner_splits:
                    candidate_model = build_learned_model(self.model_name, self._search_params(params), self.seed)
                    candidate_model.fit(X.iloc[train_idx], y_series.iloc[train_idx])
                    pred = candidate_model.predict(X.iloc[test_idx])
                    fold_rmse.append(float(np.sqrt(np.mean((y_series.iloc[test_idx].to_numpy() - pred) ** 2))))
                score = float(np.mean(fold_rmse))
                scores.append(score)
                if score < best_score:
                    best_score, best_params = score, params
        else:
            logger.warning("No inner validation years available; using default parameters")

        self.model = build_learned_model(self.model_name, best_params, self.seed)
        self.model.fit(X, y_series)
        self._inner = self.model
        self.history.append({
            "train_end": str(X.index.max().date()),
            "best_params": {k: (None if v is None else v) for k, v in best_params.items()},
            "best_inner_rmse": None if not np.isfinite(best_score) else best_score,
            "default_inner_rmse": scores[0] if scores else None,
            "n_candidates": len(candidates),
        })
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("TunedForecaster must be fit before predict()")
        return self.model.predict(X)

    @property
    def feature_importances_(self) -> pd.Series:
        return self.model.feature_importances_


def build_tuned_models(config: dict[str, Any]) -> dict[str, TunedForecaster]:
    """Instantiate tuned versions of every learned model from config.yaml.

    Args:
        config: Full pipeline configuration.

    Returns:
        Dict with "RandomForest" and "XGBoost" entries.
    """
    tuning_cfg = config["tuning"]
    seed = config["random_seed"]
    models_cfg = config["models"]
    return {
        "RandomForest": TunedForecaster(
            "RandomForest", models_cfg["random_forest"], tuning_cfg["random_forest"], seed,
            tuning_cfg["inner_test_years"], tuning_cfg["n_iter"], tuning_cfg.get("search_n_estimators_cap"),
        ),
        "XGBoost": TunedForecaster(
            "XGBoost", models_cfg["xgboost"], tuning_cfg["xgboost"], seed,
            tuning_cfg["inner_test_years"], tuning_cfg["n_iter"], tuning_cfg.get("search_n_estimators_cap"),
        ),
    }
