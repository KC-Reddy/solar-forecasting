"""Validate raw NASA POWER data (v0 snapshot, docstrings condensed)."""
import json
from typing import Any
import pandas as pd
from src.utils.config import resolve_path
from src.utils.logger import get_logger

logger = get_logger(__name__)


class DataValidationError(RuntimeError):
    pass


def validate_schema(df, expected_columns):
    present = set(df.columns)
    expected = set(expected_columns)
    missing = sorted(expected - present)
    extra = sorted(present - expected)
    if missing:
        logger.warning("Schema check: missing expected columns: %s", missing)
    else:
        logger.info("Schema check passed: all %d expected columns present", len(expected_columns))
    return {"missing_columns": missing, "extra_columns": extra}


def check_missing_values(df):
    report = {}
    total_cells = df.shape[0] * max(df.shape[1], 1)
    total_missing = 0
    for col in df.columns:
        n_missing = int(df[col].isna().sum())
        fraction = n_missing / len(df) if len(df) else 0.0
        report[col] = {"count": n_missing, "fraction": round(fraction, 4)}
        total_missing += n_missing
        if fraction > 0:
            logger.info("Column '%s': %d missing values (%.2f%%)", col, n_missing, fraction * 100)
    report["overall_fraction"] = round(total_missing / total_cells, 4) if total_cells else 0.0
    return report


def check_physical_ranges(df, physical_ranges):
    report = {}
    for col, bounds in physical_ranges.items():
        if col not in df.columns:
            continue
        series = df[col].dropna()
        violations = series[(series < bounds["min"]) | (series > bounds["max"])]
        n_violations = int(len(violations))
        report[col] = {
            "n_violations": n_violations,
            "violation_fraction": round(n_violations / len(series), 4) if len(series) else 0.0,
            "min_observed": float(series.min()) if len(series) else None,
            "max_observed": float(series.max()) if len(series) else None,
            "expected_range": [bounds["min"], bounds["max"]],
        }
        if n_violations > 0:
            logger.warning("Column '%s': %d values outside physical range [%s, %s]", col, n_violations, bounds["min"], bounds["max"])
    return report


def validate_data(df, config):
    val_cfg = config["validation"]
    schema_report = validate_schema(df, val_cfg["expected_columns"])
    missing_report = check_missing_values(df)
    range_report = check_physical_ranges(df, val_cfg["physical_ranges"])
    report = {"n_rows": len(df), "n_columns": df.shape[1], "date_range": [str(df.index.min()), str(df.index.max())],
              "schema": schema_report, "missing_values": missing_report, "physical_ranges": range_report}
    report_path = resolve_path(val_cfg["validation_report_path"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)
    logger.info("Validation report saved to %s", report_path)
    overall_fraction = missing_report["overall_fraction"]
    max_allowed = val_cfg["max_allowed_missing_fraction"]
    if overall_fraction > max_allowed:
        raise DataValidationError(f"Overall missing fraction {overall_fraction:.2%} exceeds max allowed {max_allowed:.2%}. Aborting pipeline — data quality insufficient.")
    logger.info("Data validation passed (missing fraction %.2f%%)", overall_fraction * 100)
    return report
