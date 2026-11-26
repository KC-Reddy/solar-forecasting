"""Sanity tests for config/config.yaml itself."""

from src.utils.config import load_config


def test_irradiance_ranges_use_the_data_unit():
    cfg = load_config()
    for column in ("ALLSKY_SFC_SW_DWN", "CLRSKY_SFC_SW_DWN"):
        assert cfg["validation"]["physical_ranges"][column]["max"] <= 15, "ranges must be in kWh/m2/day, not W/m2"


def test_requested_parameters_cover_expected_columns():
    cfg = load_config()
    requested = set(cfg["data"]["parameters"])
    assert set(cfg["validation"]["expected_columns"]) <= requested


def test_cv_scheme_is_known_and_references_exist():
    cfg = load_config()
    assert cfg["evaluation"]["cv"]["scheme"] in {"expanding_year", "time_series_split"}
    assert cfg["evaluation"]["primary_reference"] in cfg["evaluation"]["reference_models"]


def test_tuning_grids_are_present_for_both_models():
    cfg = load_config()
    assert cfg["tuning"]["random_forest"] and cfg["tuning"]["xgboost"]
