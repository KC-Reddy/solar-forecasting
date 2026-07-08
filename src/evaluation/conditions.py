"""Performance breakdown by sky condition: clear-sky vs. cloudy days.

Scientific rationale
----------------------
Persistence forecasting assumes tomorrow looks like today. That assumption
holds well on clear-sky days (irradiance is dominated by solar geometry,
which is smooth and predictable day-to-day) and breaks down on cloudy days
(cloud cover is comparatively volatile and poorly autocorrelated at a
1-day lag). The central hypothesis under test is therefore that a learned
model's advantage over persistence should be concentrated on cloudy days,
not spread uniformly. This module classifies each held-out forecast day by
its *actual* (target-day) clearness index and reports RMSE/MAE/R2
separately per condition, letting that hypothesis be checked directly
against real data rather than asserted.
"""

import json
from typing import Any

import numpy as np
import pandas as pd

from src.evaluation.metrics import compute_point_metrics, run_time_series_cv
from src.utils.config import resolve_path
from src.utils.logger import get_logger

logger = get_logger(__name__)

CLEAR = "clear_sky"
CLOUDY = "cloudy"


def classify_condition(kt_series: pd.Series, threshold: float) -> pd.Series:
    """Classify each day as clear-sky or cloudy based on clearness index KT.

    Args:
        kt_series: Clearness index (ALLSKY_KT = all-sky / clear-sky
            irradiance ratio) for the day being classified.
        threshold: KT value at or above which a day is considered clear-sky
            (typical literature convention: KT >= ~0.6-0.7 indicates
            predominantly clear conditions).

    Returns:
        Series of labels ("clear_sky" or "cloudy"), same index as input.
    """
    return kt_series.apply(lambda kt: CLEAR if kt >= threshold else CLOUDY)


def evaluate_by_condition(
    models: dict[str, Any],
    X: pd.DataFrame,
    y: pd.Series,
    condition_kt: pd.Series,
    config: dict[str, Any],
    precomputed_oof: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate every model's out-of-fold performance split by sky condition.

    Reuses the same chronological TimeSeriesSplit out-of-fold predictions as
    the main evaluation (via ``run_time_series_cv``) so condition-breakdown
    numbers are directly comparable to the headline CV metrics — this is not
    a separate, re-fit evaluation.

    Args:
        models: Dict of model name -> unfit model instance.
        X: Feature matrix.
        y: Target vector.
        condition_kt: Clearness index of the *target* (outcome) day, aligned
            to X's index. Used only for post-hoc stratification, never as a
            model input.
        config: Full pipeline configuration.
        precomputed_oof: Optional out-of-fold predictions dict from a prior
            ``run_time_series_cv`` call (as returned by its second element),
            to avoid refitting every model a second time.

    Returns:
        Dict mapping model name -> {"clear_sky": {...metrics...}, "cloudy":
        {...metrics...}}, also written to
        ``config['evaluation']['condition_output_path']``.
    """
    eval_cfg = config["evaluation"]
    threshold = eval_cfg["clear_sky_kt_threshold"]

    labels = classify_condition(condition_kt, threshold)
    n_clear = int((labels == CLEAR).sum())
    n_cloudy = int((labels == CLOUDY).sum())
    logger.info(
        "Condition breakdown: %d clear-sky days (KT >= %.2f), %d cloudy days (KT < %.2f)",
        n_clear, threshold, n_cloudy, threshold,
    )

    if precomputed_oof is not None:
        oof = precomputed_oof
    else:
        _, oof = run_time_series_cv(models, X, y, eval_cfg["n_splits"])

    results: dict[str, Any] = {
        "clear_sky_kt_threshold": threshold,
        "n_clear_sky_days": n_clear,
        "n_cloudy_days": n_cloudy,
        "models": {},
    }

    for name, data in oof.items():
        oof_labels = labels.loc[data["index"]].to_numpy()
        y_true = data["y_true"]
        y_pred = data["y_pred"]

        model_result = {}
        for condition in (CLEAR, CLOUDY):
            mask = oof_labels == condition
            n = int(mask.sum())
            if n == 0:
                model_result[condition] = {"n_days": 0}
                continue
            metrics = compute_point_metrics(y_true[mask], y_pred[mask])
            metrics["n_days"] = n
            model_result[condition] = metrics

        results["models"][name] = model_result
        logger.info(
            "%-12s | Clear: RMSE=%.2f (n=%d) | Cloudy: RMSE=%.2f (n=%d)",
            name,
            model_result[CLEAR].get("rmse", float("nan")), model_result[CLEAR].get("n_days", 0),
            model_result[CLOUDY].get("rmse", float("nan")), model_result[CLOUDY].get("n_days", 0),
        )

    output_path = resolve_path(eval_cfg["condition_output_path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info("Condition breakdown saved to %s", output_path)

    return results
