"""Unit tests for src/models/baseline.py (naive, smart persistence and climatology)."""

import numpy as np
import pandas as pd
import pytest

from src.models.baseline import ClimatologyBaseline, NaivePersistenceBaseline, SmartPersistenceBaseline


@pytest.fixture
def frame() -> pd.DataFrame:
    idx = pd.date_range("2020-01-01", periods=6, freq="D")
    return pd.DataFrame(
        {
            "ALLSKY_SFC_SW_DWN_today": [4.0, 5.0, 3.0, 6.0, 2.0, 5.5],
            "GCS_THEORY_today": [5.0, 5.0, 5.0, 6.0, 6.0, 6.0],
            "GCS_THEORY_next_day": [5.0, 5.0, 6.0, 6.0, 6.0, 7.0],
        },
        index=idx,
    )


def test_naive_persistence_returns_today(frame):
    model = NaivePersistenceBaseline().fit(frame)
    assert np.allclose(model.predict(frame), frame["ALLSKY_SFC_SW_DWN_today"])


def test_smart_persistence_matches_formula(frame):
    model = SmartPersistenceBaseline().fit(frame)
    expected = frame["ALLSKY_SFC_SW_DWN_today"] / frame["GCS_THEORY_today"] * frame["GCS_THEORY_next_day"]
    assert np.allclose(model.predict(frame), expected)


def test_smart_persistence_equals_naive_when_clearsky_is_flat(frame):
    flat = frame.copy()
    flat["GCS_THEORY_today"] = 5.0
    flat["GCS_THEORY_next_day"] = 5.0
    smart = SmartPersistenceBaseline().fit(flat).predict(flat)
    naive = NaivePersistenceBaseline().fit(flat).predict(flat)
    assert np.allclose(smart, naive * 1.0)


def test_smart_persistence_requires_columns(frame):
    with pytest.raises(ValueError):
        SmartPersistenceBaseline().fit(frame.drop(columns=["GCS_THEORY_next_day"]))


def test_climatology_uses_only_training_rows():
    idx = pd.date_range("2018-01-01", "2019-12-31", freq="D")
    X = pd.DataFrame({"a": 0.0}, index=idx)
    y = pd.Series(np.where(idx.year == 2018, 1.0, 3.0), index=idx)
    model = ClimatologyBaseline(window_days=0).fit(X[X.index.year == 2018], y[y.index.year == 2018])
    # trained on 2018 only, so every prediction is 1.0, never influenced by 2019
    assert np.allclose(model.predict(X), 1.0)


def test_climatology_predicts_mean_of_matching_target_day():
    idx = pd.date_range("2018-01-01", "2020-12-31", freq="D")
    X = pd.DataFrame({"a": 0.0}, index=idx)
    target_doy = (idx + pd.Timedelta(days=1)).dayofyear
    y = pd.Series(target_doy.astype(float), index=idx)
    model = ClimatologyBaseline(window_days=0).fit(X, y)
    probe = X.loc[["2019-06-10"]]
    assert model.predict(probe)[0] == pytest.approx(float(pd.Timestamp("2019-06-11").dayofyear), abs=1.0)


def test_climatology_requires_fit():
    with pytest.raises(RuntimeError):
        ClimatologyBaseline().predict(pd.DataFrame({"a": [1.0]}, index=pd.date_range("2020-01-01", periods=1)))
