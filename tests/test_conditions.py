"""Unit tests for the sky-condition classifiers in src/evaluation/conditions.py."""

import pandas as pd

from src.evaluation.conditions import CLEAR, CLOUDY, DUSTY, classify_condition, classify_sky_conditions


def test_classify_condition_uses_threshold_inclusively():
    kt = pd.Series([0.5, 0.65, 0.7])
    assert list(classify_condition(kt, 0.65)) == [CLOUDY, CLEAR, CLEAR]


def test_classify_sky_conditions_three_classes():
    cloud = pd.Series([10.0, 60.0, 20.0, 80.0, 49.9])
    aod = pd.Series([0.2, 0.2, 0.9, 0.9, 0.6])
    labels = classify_sky_conditions(cloud, aod, cloud_threshold_pct=50.0, aod_threshold=0.6)
    assert list(labels) == [CLEAR, CLOUDY, DUSTY, CLOUDY, DUSTY]


def test_cloud_takes_precedence_over_dust():
    labels = classify_sky_conditions(pd.Series([90.0]), pd.Series([1.5]), 50.0, 0.6)
    assert labels.iloc[0] == CLOUDY
