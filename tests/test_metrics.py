"""Unit tests for src/evaluation/metrics.py: splits, Diebold-Mariano, bootstrap, skill."""

import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import (
    block_bootstrap_indices,
    block_bootstrap_summary,
    diebold_mariano,
    expanding_year_splits,
    skill_score,
)


@pytest.fixture
def daily_index() -> pd.DatetimeIndex:
    return pd.date_range("2001-01-01", "2010-12-31", freq="D")


def test_expanding_year_splits_train_precedes_test(daily_index):
    splits = list(expanding_year_splits(daily_index, min_train_years=2))
    assert splits, "expected at least one split"
    for train_idx, test_idx, year in splits:
        assert daily_index[train_idx].max() < daily_index[test_idx].min()
        assert set(daily_index[test_idx].year) == {year}
        assert len(set(train_idx) & set(test_idx)) == 0


def test_expanding_year_splits_respect_min_train_years(daily_index):
    years = [year for _, _, year in expanding_year_splits(daily_index, min_train_years=2)]
    assert years[0] == 2003
    assert years[-1] == 2010
    assert len(years) == 8


def test_expanding_year_splits_one_fold_per_year_and_expanding(daily_index):
    sizes = [len(tr) for tr, _, _ in expanding_year_splits(daily_index, min_train_years=2)]
    assert sizes == sorted(sizes)
    assert len(set(sizes)) == len(sizes)


def test_expanding_year_splits_last_n_test_years(daily_index):
    years = [y for _, _, y in expanding_year_splits(daily_index, 1, last_n_test_years=2)]
    assert years == [2009, 2010]


def test_expanding_year_splits_embargo_removes_training_days(daily_index):
    plain = next(iter(expanding_year_splits(daily_index, 2)))
    embargoed = next(iter(expanding_year_splits(daily_index, 2, gap_days=30)))
    assert len(embargoed[0]) == len(plain[0]) - 30
    assert daily_index[embargoed[0]].max() < pd.Timestamp("2002-12-03")


def test_diebold_mariano_detects_clearly_better_model():
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 1, 2000)
    loss_ref = (noise * 1.0) ** 2
    loss_model = (noise * 0.6) ** 2
    result = diebold_mariano(loss_ref, loss_model, hac_lags=5)
    assert result["model_better"] and result["p_value"] < 1e-6


def test_diebold_mariano_not_significant_for_equal_models():
    rng = np.random.default_rng(1)
    loss_a = rng.normal(1, 0.1, 1000)
    loss_b = loss_a + rng.normal(0, 0.05, 1000)
    result = diebold_mariano(loss_a, loss_b, hac_lags=3)
    assert result["p_value"] > 0.01


def test_diebold_mariano_sign_convention():
    worse = np.full(50, 2.0) + np.linspace(0, 0.1, 50)
    better = np.full(50, 1.0) + np.linspace(0, 0.1, 50)
    assert diebold_mariano(worse, better)["model_better"] is True
    assert diebold_mariano(better, worse)["model_better"] is False


def test_diebold_mariano_hac_widens_p_value_for_autocorrelated_differences():
    rng = np.random.default_rng(2)
    shocks = rng.normal(0, 1, 1500)
    d = np.zeros(1500)
    for t in range(1, 1500):
        d[t] = 0.9 * d[t - 1] + shocks[t]
    d += 0.05
    plain = diebold_mariano(d + 10, np.full(1500, 10.0), hac_lags=0)
    hac = diebold_mariano(d + 10, np.full(1500, 10.0), hac_lags=20)
    assert hac["p_value"] > plain["p_value"]


def test_diebold_mariano_rejects_tiny_samples():
    with pytest.raises(ValueError):
        diebold_mariano(np.array([1.0, 2.0]), np.array([1.0, 2.0]))


def test_skill_score_values():
    assert skill_score(0.5, 1.0) == pytest.approx(0.5)
    assert skill_score(1.0, 1.0) == pytest.approx(0.0)
    assert skill_score(1.5, 1.0) == pytest.approx(-0.5)


def test_block_bootstrap_indices_shape_and_contiguity():
    rng = np.random.default_rng(3)
    idx = block_bootstrap_indices(100, 10, rng)
    assert len(idx) == 100
    assert idx.min() >= 0 and idx.max() < 100
    first_block = idx[:10]
    assert np.all(np.diff(first_block) == 1)


def test_block_bootstrap_summary_perfect_vs_noisy_model():
    rng = np.random.default_rng(4)
    y = rng.uniform(2, 7, 600)
    preds = {"Ref": y + rng.normal(0, 1.0, 600), "Good": y + rng.normal(0, 0.3, 600)}
    metric_ci, skill_ci = block_bootstrap_summary(y, preds, ["Ref"], 200, 0.95, 10, np.random.default_rng(5))
    skill = skill_ci["Good"]["Ref"]["rmse_skill"]
    assert skill["ci_lower"] > 0.5
    assert metric_ci["Good"]["rmse"]["ci_lower"] <= metric_ci["Good"]["rmse"]["point_estimate"] <= metric_ci["Good"]["rmse"]["ci_upper"]
