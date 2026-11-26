"""Unit tests for src/models/tuning.py."""

import numpy as np
import pandas as pd

from src.models.tuning import TunedForecaster, sample_candidates


def test_sample_candidates_includes_default_first_and_has_no_duplicates():
    grid = {"max_depth": [2, 3, 4], "learning_rate": [0.05, 0.1]}
    default = {"max_depth": 3, "learning_rate": 0.05, "n_estimators": 20}
    cands = sample_candidates(grid, default, 4, np.random.default_rng(0))
    assert cands[0] == default
    signatures = {tuple(sorted((k, str(v)) for k, v in c.items())) for c in cands}
    assert len(signatures) == len(cands)
    assert all(c["n_estimators"] == 20 for c in cands)


def test_tuned_forecaster_fit_predict_and_history():
    rng = np.random.default_rng(0)
    idx = pd.date_range("2015-01-01", "2019-12-31", freq="D")
    X = pd.DataFrame({"a": rng.normal(size=len(idx)), "b": rng.normal(size=len(idx))}, index=idx)
    y = pd.Series(2 * X["a"] + rng.normal(0, 0.1, len(idx)), index=idx)
    model = TunedForecaster(
        "XGBoost", {"n_estimators": 30, "max_depth": 3, "learning_rate": 0.1, "n_jobs": 1},
        {"max_depth": [2, 3], "learning_rate": [0.05, 0.1]}, seed=42, inner_test_years=2, n_iter=2,
    )
    model.fit(X.iloc[:-365], y.iloc[:-365])
    pred = model.predict(X.iloc[-365:])
    assert pred.shape == (365,)
    assert len(model.history) == 1 and model.history[0]["n_candidates"] >= 2
    assert np.corrcoef(pred, y.iloc[-365:])[0, 1] > 0.9
