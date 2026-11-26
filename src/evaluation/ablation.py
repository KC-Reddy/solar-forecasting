"""Leave-one-group-out feature ablation.

For each feature group in config.yaml, the group's columns are removed, the
learned models are re-evaluated with the same cross-validation folds and the
default hyperparameters, and the change in RMSE is compared with the full
feature set. A Diebold-Mariano test on the pooled out-of-fold squared errors
shows whether the change is distinguishable from noise. A positive change in
RMSE means the group was useful.
"""

import json
from typing import Any

import numpy as np
import pandas as pd

from src.evaluation.metrics import compute_point_metrics, diebold_mariano, run_cv
from src.models.forecaster import build_models
from src.utils.config import resolve_path
from src.utils.logger import get_logger

logger = get_logger(__name__)


def resolve_feature_groups(columns: list[str], groups: dict[str, list[str]]) -> dict[str, list[str]]:
    """Map each ablation group to the matching feature columns.

    A column belongs to a group if any of the group's patterns is a substring
    of the column name.

    Args:
        columns: Feature column names.
        groups: Group name -> list of substring patterns.

    Returns:
        Group name -> matching columns (groups with no match are dropped).
    """
    resolved = {}
    for group, patterns in groups.items():
        matched = [c for c in columns if any(p in c for p in patterns)]
        if matched:
            resolved[group] = matched
        else:
            logger.warning("Ablation group '%s' matched no columns", group)
    return resolved


def run_feature_ablation(
    X: pd.DataFrame,
    y: pd.Series,
    config: dict[str, Any],
    full_oof: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run the leave-one-group-out ablation for RandomForest and XGBoost.

    Args:
        X: Full feature matrix.
        y: Target vector.
        config: Full pipeline configuration.
        full_oof: Optional out-of-fold predictions of the full-feature models
            from the main run (reused instead of refitting).

    Returns:
        Dict of results, also written to ``ablation.output_path``.
    """
    eval_cfg = config["evaluation"]
    abl_cfg = config["ablation"]
    groups = resolve_feature_groups(list(X.columns), abl_cfg["groups"])
    learned = ("RandomForest", "XGBoost")

    if full_oof is None:
        _, full_oof = run_cv(build_models(config, include_baselines=False), X, y, eval_cfg)

    y_true = full_oof[learned[0]]["y_true"]
    results: dict[str, Any] = {"groups": groups, "models": {name: {} for name in learned}}
    for name in learned:
        pred_full = full_oof[name]["y_pred"]
        results["models"][name]["full"] = compute_point_metrics(y_true, pred_full)

    for group, dropped_columns in groups.items():
        X_reduced = X.drop(columns=dropped_columns)
        logger.info("Ablation: dropping group '%s' (%d columns)", group, len(dropped_columns))
        _, oof_reduced = run_cv(build_models(config, include_baselines=False), X_reduced, y, eval_cfg)
        for name in learned:
            pred_full = full_oof[name]["y_pred"]
            pred_reduced = oof_reduced[name]["y_pred"]
            metrics = compute_point_metrics(y_true, pred_reduced)
            full_metrics = results["models"][name]["full"]
            # Positive d means the full model has the lower squared error,
            # i.e. the dropped group was useful.
            dm = diebold_mariano(
                (y_true - pred_reduced) ** 2, (y_true - pred_full) ** 2, hac_lags=eval_cfg.get("dm_hac_lags", 0)
            )
            results["models"][name][group] = {
                "n_columns_dropped": len(dropped_columns),
                "rmse_without_group": metrics["rmse"],
                "mae_without_group": metrics["mae"],
                "delta_rmse": metrics["rmse"] - full_metrics["rmse"],
                "delta_mae": metrics["mae"] - full_metrics["mae"],
                "dm_p_value": dm["p_value"],
                "group_useful": bool(dm["model_better"] and dm["p_value"] < 0.05),
            }

    output_path = resolve_path(abl_cfg["output_path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info("Ablation results saved to %s", output_path)
    return results
