"""Research-grade evaluation: TimeSeriesSplit CV, significance testing, bootstrap CIs.

Why TimeSeriesSplit instead of a single train/test split or K-Fold?
---------------------------------------------------------------------
Solar irradiance is a time series with strong day-to-day autocorrelation and
seasonal structure. A random K-Fold split would let the model train on days
adjacent to (or even after) a test day, leaking information through
autocorrelation and yielding optimistically biased metrics. ``TimeSeriesSplit``
enforces that every training fold precedes its corresponding test fold in
time, which is the only CV scheme consistent with a genuine next-day
forecasting deployment scenario. We use 5 sequential folds (not a single
split) so performance estimates are averaged over multiple train/test
boundaries and seasons rather than depending on one arbitrary cutoff date.

Why a paired t-test against persistence?
------------------------------------------
Comparing mean RMSE alone doesn't tell us whether an improvement is
statistically distinguishable from noise. Because every model and the
baseline are evaluated on the *exact same* held-out days, their per-day
errors are naturally paired — making a paired t-test (rather than an
unpaired/independent test) the statistically correct and more powerful
choice: it removes day-to-day variance common to both models and isolates
the effect of the modeling approach itself.

Why bootstrap confidence intervals?
--------------------------------------
RMSE/MAE/R2 point estimates hide sampling uncertainty. Bootstrap resampling
of the out-of-fold residual pairs gives a distribution-free 95% CI on each
metric without assuming normality, which is standard practice for reporting
uncertainty in applied forecasting research.
"""

import json
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit

from src.utils.config import resolve_path
from src.utils.logger import get_logger

logger = get_logger(__name__)


def compute_point_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute RMSE, MAE, and R2 for one set of predictions.

    Args:
        y_true: Ground-truth values.
        y_pred: Predicted values.

    Returns:
        Dict with 'rmse', 'mae', 'r2'.
    """
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {"rmse": rmse, "mae": mae, "r2": r2}


def run_time_series_cv(
    models: dict[str, Any], X: pd.DataFrame, y: pd.Series, n_splits: int
) -> tuple[dict[str, list[dict[str, float]]], dict[str, dict[str, np.ndarray]]]:
    """Run chronological TimeSeriesSplit cross-validation for every model.

    Each model is refit from scratch on every fold's training block (no
    information from later folds ever touches an earlier fold's training
    data), then evaluated on that fold's held-out block.

    Args:
        models: Dict mapping model name -> unfit model instance with
            fit/predict methods.
        X: Feature matrix, chronologically sorted.
        y: Target vector, chronologically sorted, aligned to X.
        n_splits: Number of sequential CV folds.

    Returns:
        Tuple of:
          * per_fold_metrics: model name -> list of per-fold metric dicts
            (each also tagged with fold index and train/test date ranges).
          * oof: model name -> {'y_true': concatenated out-of-fold ground
            truth, 'y_pred': concatenated out-of-fold predictions} pooled
            across all folds, preserving chronological order and sample
            pairing across models.
    """
    tscv = TimeSeriesSplit(n_splits=n_splits)
    per_fold_metrics: dict[str, list[dict[str, float]]] = {name: [] for name in models}
    oof_true: dict[str, list[np.ndarray]] = {name: [] for name in models}
    oof_pred: dict[str, list[np.ndarray]] = {name: [] for name in models}
    oof_index: dict[str, list[pd.Index]] = {name: [] for name in models}

    for fold_idx, (train_idx, test_idx) in enumerate(tscv.split(X), start=1):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        logger.info(
            "Fold %d/%d: train=%d rows (%s to %s), test=%d rows (%s to %s)",
            fold_idx, n_splits, len(train_idx),
            X_train.index.min().date(), X_train.index.max().date(),
            len(test_idx), X_test.index.min().date(), X_test.index.max().date(),
        )

        for name, model in models.items():
            # Fresh clone semantics: each learned model is a lightweight
            # wrapper we re-instantiate implicitly by re-fitting in place is
            # unsafe for stateful estimators, so we deep-fit a new instance
            # per fold via the model's own re-fit (RF/XGB refit overwrites
            # internal state cleanly; persistence is stateless).
            model.fit(X_train, y_train)
            preds = np.asarray(model.predict(X_test))
            y_test_arr = y_test.to_numpy()

            metrics = compute_point_metrics(y_test_arr, preds)
            metrics["fold"] = fold_idx
            metrics["n_test"] = len(test_idx)
            per_fold_metrics[name].append(metrics)

            oof_true[name].append(y_test_arr)
            oof_pred[name].append(preds)
            oof_index[name].append(X_test.index)

    def _concat_index(index_chunks: list[pd.Index]) -> pd.Index:
        combined_index = index_chunks[0]
        for chunk in index_chunks[1:]:
            combined_index = combined_index.append(chunk)
        return combined_index

    oof = {
        name: {
            "y_true": np.concatenate(oof_true[name]),
            "y_pred": np.concatenate(oof_pred[name]),
            "index": _concat_index(oof_index[name]),
        }
        for name in models
    }
    return per_fold_metrics, oof


def aggregate_fold_metrics(per_fold_metrics: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    """Aggregate per-fold metrics into mean +/- std across folds.

    Args:
        per_fold_metrics: List of per-fold metric dicts (as produced by
            ``run_time_series_cv``).

    Returns:
        Dict mapping metric name -> {'mean', 'std'} across folds.
    """
    result = {}
    for metric_name in ("rmse", "mae", "r2"):
        values = np.array([fold[metric_name] for fold in per_fold_metrics])
        result[metric_name] = {"mean": float(values.mean()), "std": float(values.std(ddof=1))}
    return result


def paired_t_test(model_errors: np.ndarray, baseline_errors: np.ndarray) -> dict[str, float]:
    """Paired t-test comparing per-sample absolute errors of model vs. baseline.

    Tests H0: mean(|model_error| - |baseline_error|) == 0, i.e. the model's
    absolute errors are not systematically different from the baseline's, on
    the same held-out days.

    Args:
        model_errors: Per-sample absolute errors of the candidate model.
        baseline_errors: Per-sample absolute errors of the baseline, aligned
            1:1 with ``model_errors`` (same held-out day, same order).

    Returns:
        Dict with 't_statistic', 'p_value', 'mean_error_reduction'
        (baseline MAE - model MAE; positive means the model improves on the
        baseline), and 'significant_at_0.05'.
    """
    if len(model_errors) != len(baseline_errors):
        raise ValueError("model_errors and baseline_errors must be the same length (paired)")

    t_stat, p_value = stats.ttest_rel(baseline_errors, model_errors)
    mean_reduction = float(baseline_errors.mean() - model_errors.mean())

    return {
        "t_statistic": float(t_stat),
        "p_value": float(p_value),
        "mean_absolute_error_reduction": mean_reduction,
        "significant_at_0.05": bool(p_value < 0.05),
        "n_paired_samples": int(len(model_errors)),
    }


def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_iterations: int,
    confidence_level: float,
    rng: np.random.Generator,
) -> dict[str, float]:
    """Bootstrap a confidence interval for a single metric.

    Resamples (y_true, y_pred) pairs with replacement ``n_iterations`` times,
    recomputes the metric on each resample, and takes the empirical
    percentile interval.

    Args:
        y_true: Ground-truth values.
        y_pred: Predicted values, aligned 1:1 with y_true.
        metric_fn: Function taking (y_true, y_pred) and returning a float.
        n_iterations: Number of bootstrap resamples.
        confidence_level: e.g. 0.95 for a 95% CI.
        rng: NumPy random Generator (pass a seeded one for reproducibility).

    Returns:
        Dict with 'point_estimate', 'ci_lower', 'ci_upper'.
    """
    n = len(y_true)
    boot_values = np.empty(n_iterations)
    for i in range(n_iterations):
        sample_idx = rng.integers(0, n, size=n)
        boot_values[i] = metric_fn(y_true[sample_idx], y_pred[sample_idx])

    alpha = 1 - confidence_level
    ci_lower = float(np.percentile(boot_values, 100 * (alpha / 2)))
    ci_upper = float(np.percentile(boot_values, 100 * (1 - alpha / 2)))
    point_estimate = float(metric_fn(y_true, y_pred))

    return {"point_estimate": point_estimate, "ci_lower": ci_lower, "ci_upper": ci_upper}


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def _mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(mean_absolute_error(y_true, y_pred))


def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(r2_score(y_true, y_pred))


def evaluate_models(
    models: dict[str, Any],
    X: pd.DataFrame,
    y: pd.Series,
    config: dict[str, Any],
    precomputed_cv: tuple[dict[str, list[dict[str, float]]], dict[str, dict[str, np.ndarray]]] | None = None,
) -> dict[str, Any]:
    """Full evaluation pipeline: CV metrics, significance tests, bootstrap CIs.

    Args:
        models: Dict of model name -> unfit model instance. Must include a
            "Persistence" entry to serve as the significance-test baseline.
        X: Feature matrix.
        y: Target vector.
        config: Full pipeline configuration.
        precomputed_cv: Optional (per_fold_metrics, oof) tuple from a prior
            ``run_time_series_cv`` call, so the same out-of-fold predictions
            can be reused by ``evaluation/conditions.py`` without refitting
            every model a second time.

    Returns:
        Combined results dict, also written to
        ``config['evaluation']['metrics_output_path']``.
    """
    eval_cfg = config["evaluation"]
    n_splits = eval_cfg["n_splits"]
    rng = np.random.default_rng(config["random_seed"])

    if precomputed_cv is not None:
        per_fold_metrics, oof = precomputed_cv
    else:
        logger.info("Running %d-fold TimeSeriesSplit CV for models: %s", n_splits, list(models.keys()))
        per_fold_metrics, oof = run_time_series_cv(models, X, y, n_splits)

    results: dict[str, Any] = {"n_splits": n_splits, "models": {}}

    baseline_name = "Persistence"
    if baseline_name not in oof:
        raise ValueError(f"'{baseline_name}' model required in `models` for significance testing")
    baseline_abs_errors = np.abs(oof[baseline_name]["y_true"] - oof[baseline_name]["y_pred"])

    for name in models:
        cv_summary = aggregate_fold_metrics(per_fold_metrics[name])

        y_true_oof = oof[name]["y_true"]
        y_pred_oof = oof[name]["y_pred"]

        bootstrap_ci = {
            "rmse": bootstrap_metric_ci(
                y_true_oof, y_pred_oof, _rmse,
                eval_cfg["bootstrap_iterations"], eval_cfg["bootstrap_confidence_level"], rng,
            ),
            "mae": bootstrap_metric_ci(
                y_true_oof, y_pred_oof, _mae,
                eval_cfg["bootstrap_iterations"], eval_cfg["bootstrap_confidence_level"], rng,
            ),
            "r2": bootstrap_metric_ci(
                y_true_oof, y_pred_oof, _r2,
                eval_cfg["bootstrap_iterations"], eval_cfg["bootstrap_confidence_level"], rng,
            ),
        }

        model_abs_errors = np.abs(y_true_oof - y_pred_oof)
        significance = None
        if name != baseline_name:
            significance = paired_t_test(model_abs_errors, baseline_abs_errors)

        results["models"][name] = {
            "cv_metrics_mean_std": cv_summary,
            "per_fold_metrics": per_fold_metrics[name],
            "bootstrap_95ci": bootstrap_ci,
            "significance_vs_baseline": significance,
            "n_oof_samples": int(len(y_true_oof)),
        }

        logger.info(
            "%-12s | RMSE=%.2f+/-%.2f | MAE=%.2f+/-%.2f | R2=%.3f+/-%.3f%s",
            name,
            cv_summary["rmse"]["mean"], cv_summary["rmse"]["std"],
            cv_summary["mae"]["mean"], cv_summary["mae"]["std"],
            cv_summary["r2"]["mean"], cv_summary["r2"]["std"],
            f" | p={significance['p_value']:.4f} vs baseline" if significance else " (baseline)",
        )

    output_path = resolve_path(eval_cfg["metrics_output_path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info("CV metrics saved to %s", output_path)

    return results
