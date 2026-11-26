"""Performance breakdown by sky condition: clear / cloudy / dusty.

Scientific rationale
----------------------
Persistence forecasting assumes tomorrow looks like today. That assumption
holds well on clear-sky days (irradiance is dominated by solar geometry,
which is smooth and predictable day-to-day) and breaks down on cloudy days
(cloud cover is comparatively volatile and poorly autocorrelated at a
1-day lag). The central hypothesis under test is therefore that a learned
model's advantage over persistence should be concentrated on cloudy days,
not spread uniformly. This module classifies each held-out forecast day by
its *actual* (target-day) conditions and reports metrics separately per
condition, letting that hypothesis be checked directly against real data.

v1 changes
-----------
The v0 split used only the clearness index KT at a threshold of 0.65. In the
2001-2024 Muscat record that threshold sits close to the median of KT, and KT
also drops when aerosols are high, so a low KT does not mean cloud. v1 adds a
three-class split that uses CLOUD_AMT and AOD_55 on the target day:

  cloudy : CLOUD_AMT >= cloud_threshold_pct
  dusty  : not cloudy and AOD_55 >= aod_threshold
  clear  : everything else

KT is reported per class as a diagnostic, the legacy KT split is still
produced, and a sensitivity grid over the two thresholds shows how much the
conclusions depend on them.
"""

import json
from typing import Any

import numpy as np
import pandas as pd

from src.evaluation.metrics import (
    compute_point_metrics,
    diebold_mariano,
    run_cv,
    skill_score,
)
from src.features.engineering import CONDITION_AOD, CONDITION_CLOUD, CONDITION_KT
from src.utils.config import resolve_path
from src.utils.logger import get_logger

logger = get_logger(__name__)

CLEAR = "clear_sky"
CLOUDY = "cloudy"
DUSTY = "dusty"


def classify_condition(kt_series: pd.Series, threshold: float) -> pd.Series:
    """Classify each day as clear-sky or cloudy based on clearness index KT (v0 rule).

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


def classify_sky_conditions(
    cloud_amt: pd.Series, aod: pd.Series, cloud_threshold_pct: float, aod_threshold: float
) -> pd.Series:
    """Three-class sky label from target-day cloud amount and aerosol optical depth.

    Args:
        cloud_amt: Cloud amount in percent for the target day.
        aod: Aerosol optical depth at 550 nm for the target day.
        cloud_threshold_pct: Cloud amount at or above which a day is cloudy.
        aod_threshold: AOD at or above which a non-cloudy day is dusty.

    Returns:
        Series of "clear_sky", "cloudy" or "dusty" labels.
    """
    labels = pd.Series(CLEAR, index=cloud_amt.index, dtype=object)
    labels[(aod >= aod_threshold)] = DUSTY
    labels[(cloud_amt >= cloud_threshold_pct)] = CLOUDY
    return labels


def _per_class_metrics(
    labels: np.ndarray,
    classes: list[str],
    y_true: np.ndarray,
    preds: dict[str, np.ndarray],
    primary_reference: str | None,
    dm_lags: int,
) -> dict[str, Any]:
    """Metrics, skill and Diebold-Mariano tests for every model within each class."""
    result: dict[str, Any] = {}
    for name, y_pred in preds.items():
        model_result: dict[str, Any] = {}
        for condition in classes:
            mask = labels == condition
            n = int(mask.sum())
            if n == 0:
                model_result[condition] = {"n_days": 0}
                continue
            metrics = compute_point_metrics(y_true[mask], y_pred[mask])
            metrics["n_days"] = n
            if primary_reference and primary_reference in preds and name != primary_reference and n >= 10:
                ref_pred = preds[primary_reference]
                ref_metrics = compute_point_metrics(y_true[mask], ref_pred[mask])
                metrics[f"rmse_skill_vs_{primary_reference}"] = skill_score(metrics["rmse"], ref_metrics["rmse"])
                dm = diebold_mariano(
                    (y_true[mask] - ref_pred[mask]) ** 2, (y_true[mask] - y_pred[mask]) ** 2, hac_lags=0
                )
                metrics[f"dm_p_value_vs_{primary_reference}"] = dm["p_value"]
            model_result[condition] = metrics
        result[name] = model_result
    return result


def evaluate_by_condition(
    models: dict[str, Any],
    X: pd.DataFrame,
    y: pd.Series,
    condition_info: pd.DataFrame | pd.Series,
    config: dict[str, Any],
    precomputed_oof: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate every model's out-of-fold performance split by sky condition.

    Reuses the same out-of-fold predictions as the main evaluation so the
    condition-breakdown numbers are directly comparable to the headline CV
    metrics — this is not a separate, re-fit evaluation.

    Args:
        models: Dict of model name -> unfit model instance.
        X: Feature matrix.
        y: Target vector.
        condition_info: Target-day metadata aligned to X's index. A DataFrame
            with the CONDITION_KT, CONDITION_CLOUD and CONDITION_AOD columns,
            or (v0 style) a Series holding only the KT values. Used only for
            post-hoc stratification, never as a model input.
        config: Full pipeline configuration.
        precomputed_oof: Optional out-of-fold predictions dict from a prior
            ``run_cv`` call, to avoid refitting every model a second time.

    Returns:
        Dict with the legacy KT split under "kt_split", the three-class split
        under "sky_classes" and the threshold sensitivity grid under
        "sensitivity"; also written to
        ``config['evaluation']['condition_output_path']``.
    """
    eval_cfg = config["evaluation"]
    kt_threshold = eval_cfg["clear_sky_kt_threshold"]
    primary_reference = eval_cfg.get("primary_reference")
    dm_lags = eval_cfg.get("dm_hac_lags", 0)

    if isinstance(condition_info, pd.Series):
        condition_info = condition_info.to_frame(CONDITION_KT)

    if precomputed_oof is not None:
        oof = precomputed_oof
    else:
        _, oof = run_cv(models, X, y, eval_cfg)

    names = list(oof.keys())
    index = oof[names[0]]["index"]
    y_true = oof[names[0]]["y_true"]
    preds = {name: oof[name]["y_pred"] for name in names}
    info = condition_info.loc[index]

    results: dict[str, Any] = {"oof_days": int(len(index))}

    # --- legacy KT split (v0) ---------------------------------------------
    kt_labels = classify_condition(info[CONDITION_KT], kt_threshold).to_numpy()
    kt_classes = [CLEAR, CLOUDY]
    results["kt_split"] = {
        "kt_threshold": kt_threshold,
        "n_days": {c: int((kt_labels == c).sum()) for c in kt_classes},
        "share_clear": float((kt_labels == CLEAR).mean()),
        "models": _per_class_metrics(kt_labels, kt_classes, y_true, preds, primary_reference, dm_lags),
    }
    logger.info(
        "KT split (threshold %.2f): %d clear days, %d cloudy days (%.0f%% clear)",
        kt_threshold, results["kt_split"]["n_days"][CLEAR], results["kt_split"]["n_days"][CLOUDY],
        100 * results["kt_split"]["share_clear"],
    )

    # --- three-class split (v1) -------------------------------------------
    if CONDITION_CLOUD in info.columns and CONDITION_AOD in info.columns:
        sky_cfg = eval_cfg["sky_classes"]
        labels = classify_sky_conditions(
            info[CONDITION_CLOUD], info[CONDITION_AOD], sky_cfg["cloud_threshold_pct"], sky_cfg["aod_threshold"]
        ).to_numpy()
        classes = [CLEAR, CLOUDY, DUSTY]
        kt_by_class = {
            c: float(info.loc[labels == c, CONDITION_KT].mean()) if (labels == c).any() else None for c in classes
        }
        results["sky_classes"] = {
            "cloud_threshold_pct": sky_cfg["cloud_threshold_pct"],
            "aod_threshold": sky_cfg["aod_threshold"],
            "n_days": {c: int((labels == c).sum()) for c in classes},
            "mean_target_day_kt": kt_by_class,
            "models": _per_class_metrics(labels, classes, y_true, preds, primary_reference, dm_lags),
        }
        logger.info("Sky classes: %s", results["sky_classes"]["n_days"])

        # --- sensitivity grid ----------------------------------------------
        grid = []
        for cloud_thr in sky_cfg["sensitivity"]["cloud_threshold_pct"]:
            for aod_thr in sky_cfg["sensitivity"]["aod_threshold"]:
                grid_labels = classify_sky_conditions(
                    info[CONDITION_CLOUD], info[CONDITION_AOD], cloud_thr, aod_thr
                ).to_numpy()
                per_class = _per_class_metrics(grid_labels, classes, y_true, preds, primary_reference, dm_lags)
                grid.append({
                    "cloud_threshold_pct": cloud_thr,
                    "aod_threshold": aod_thr,
                    "n_days": {c: int((grid_labels == c).sum()) for c in classes},
                    "rmse": {
                        name: {c: per_class[name][c].get("rmse") for c in classes} for name in names
                    },
                    "rmse_skill_vs_primary": {
                        name: {c: per_class[name][c].get(f"rmse_skill_vs_{primary_reference}") for c in classes}
                        for name in names if name != primary_reference
                    },
                })
        results["sensitivity"] = grid
    else:
        logger.warning("CLOUD_AMT or AOD_55 missing; three-class sky split skipped")

    output_path = resolve_path(eval_cfg["condition_output_path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info("Condition breakdown saved to %s", output_path)

    return results
