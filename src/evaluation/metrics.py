"""Research-grade evaluation: cross-validation, significance testing, skill scores.

v1 changes relative to v0
--------------------------
* ``run_cv`` adds an expanding-window scheme with one fold per test year and a
  minimum number of training years. The v0 ``TimeSeriesSplit`` scheme is kept
  (``run_time_series_cv``) and can be selected in config.yaml, so v0 results
  stay reproducible. Its first fold trained on only about 120 days.
* ``diebold_mariano`` tests forecast accuracy with a heteroskedasticity and
  autocorrelation consistent variance and the Harvey-Leybourne-Newbold
  small-sample correction. The v0 paired t-test assumed independent daily
  errors, which does not hold for autocorrelated weather.
* Bootstrap confidence intervals now resample moving blocks of days, which
  keeps the autocorrelation of the errors inside each resample.
* Forecast skill scores against naive persistence, smart persistence and
  climatology, with block-bootstrap confidence intervals.

Why TimeSeriesSplit instead of a single train/test split or K-Fold?
---------------------------------------------------------------------
Solar irradiance is a time series with strong day-to-day autocorrelation and
seasonal structure. A random K-Fold split would let the model train on days
adjacent to (or even after) a test day, leaking information through
autocorrelation and yielding optimistically biased metrics. Every scheme here
enforces that all training rows precede the test rows in time, which is the
only CV scheme consistent with a genuine next-day forecasting deployment.

Why bootstrap confidence intervals?
--------------------------------------
RMSE/MAE/R2 point estimates hide sampling uncertainty. Bootstrap resampling
gives a distribution-free 95% CI on each metric without assuming normality.
"""

import json
from typing import Any, Callable, Iterator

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


def expanding_year_splits(
    index: pd.DatetimeIndex,
    min_train_years: int,
    last_n_test_years: int | None = None,
    gap_days: int = 0,
) -> Iterator[tuple[np.ndarray, np.ndarray, int]]:
    """Yield expanding-window splits with one fold per calendar test year.

    For test year Y the training rows are every row dated before 1 January of
    year Y, and the test rows are the rows dated within Y. A test year is used
    only if its training window spans at least ``min_train_years`` years of
    data. Training rows always precede test rows.

    Args:
        index: Chronologically sorted DatetimeIndex of the feature matrix.
        min_train_years: Minimum number of whole years in the training window.
        last_n_test_years: If given, only the last N eligible test years are
            used (used by the inner tuning loop).
        gap_days: Embargo. Training rows dated within this many days before
            the test year are dropped, as a robustness check against any
            carry-over between the last training days and the first test days.

    Yields:
        Tuples of (train positions, test positions, test year).
    """
    years = np.asarray(index.year)
    first_year = int(years.min())
    eligible = [y for y in sorted(set(years.tolist())) if y - first_year >= min_train_years]
    if last_n_test_years is not None:
        eligible = eligible[-last_n_test_years:]
    for test_year in eligible:
        cutoff = pd.Timestamp(year=test_year, month=1, day=1) - pd.Timedelta(days=gap_days)
        train_idx = np.flatnonzero(np.asarray(index < cutoff) & (years < test_year))
        test_idx = np.flatnonzero(years == test_year)
        if len(train_idx) == 0 or len(test_idx) == 0:
            continue
        yield train_idx, test_idx, int(test_year)


def _concat_index(index_chunks: list[pd.Index]) -> pd.Index:
    combined_index = index_chunks[0]
    for chunk in index_chunks[1:]:
        combined_index = combined_index.append(chunk)
    return combined_index


def _run_splits(
    models: dict[str, Any],
    X: pd.DataFrame,
    y: pd.Series,
    splits: list[tuple[np.ndarray, np.ndarray, Any]],
) -> tuple[dict[str, list[dict[str, float]]], dict[str, dict[str, np.ndarray]]]:
    """Fit every model on each split's training block and score its test block."""
    per_fold_metrics: dict[str, list[dict[str, float]]] = {name: [] for name in models}
    oof_true: dict[str, list[np.ndarray]] = {name: [] for name in models}
    oof_pred: dict[str, list[np.ndarray]] = {name: [] for name in models}
    oof_index: dict[str, list[pd.Index]] = {name: [] for name in models}
    n_folds = len(splits)

    for fold_idx, (train_idx, test_idx, label) in enumerate(splits, start=1):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        logger.info(
            "Fold %d/%d (%s): train=%d rows (%s to %s), test=%d rows (%s to %s)",
            fold_idx, n_folds, label, len(train_idx),
            X_train.index.min().date(), X_train.index.max().date(),
            len(test_idx), X_test.index.min().date(), X_test.index.max().date(),
        )

        for name, model in models.items():
            # Each learned model refits from scratch (RF/XGB refit overwrites
            # internal state cleanly; baselines are stateless or refit on the
            # training block only).
            model.fit(X_train, y_train)
            preds = np.asarray(model.predict(X_test))
            y_test_arr = y_test.to_numpy()

            metrics = compute_point_metrics(y_test_arr, preds)
            metrics["fold"] = fold_idx
            metrics["test_label"] = label
            metrics["n_test"] = len(test_idx)
            per_fold_metrics[name].append(metrics)

            oof_true[name].append(y_test_arr)
            oof_pred[name].append(preds)
            oof_index[name].append(X_test.index)

    oof = {
        name: {
            "y_true": np.concatenate(oof_true[name]),
            "y_pred": np.concatenate(oof_pred[name]),
            "index": _concat_index(oof_index[name]),
        }
        for name in models
    }
    return per_fold_metrics, oof


def run_time_series_cv(
    models: dict[str, Any], X: pd.DataFrame, y: pd.Series, n_splits: int
) -> tuple[dict[str, list[dict[str, float]]], dict[str, dict[str, np.ndarray]]]:
    """Run chronological TimeSeriesSplit cross-validation for every model (v0 scheme).

    Args:
        models: Dict mapping model name -> unfit model instance with
            fit/predict methods.
        X: Feature matrix, chronologically sorted.
        y: Target vector, chronologically sorted, aligned to X.
        n_splits: Number of sequential CV folds.

    Returns:
        Tuple of per-fold metrics and pooled out-of-fold predictions
        (see ``_run_splits``).
    """
    tscv = TimeSeriesSplit(n_splits=n_splits)
    splits = [(tr, te, f"fold{i}") for i, (tr, te) in enumerate(tscv.split(X), start=1)]
    return _run_splits(models, X, y, splits)


def run_cv(
    models: dict[str, Any], X: pd.DataFrame, y: pd.Series, eval_cfg: dict[str, Any]
) -> tuple[dict[str, list[dict[str, float]]], dict[str, dict[str, np.ndarray]]]:
    """Run the cross-validation scheme selected in config.yaml.

    Args:
        models: Dict mapping model name -> unfit model instance.
        X: Feature matrix, chronologically sorted.
        y: Target vector aligned to X.
        eval_cfg: ``evaluation`` block of config.yaml.

    Returns:
        Tuple of per-fold metrics and pooled out-of-fold predictions.
    """
    cv_cfg = eval_cfg.get("cv", {"scheme": "time_series_split", "n_splits": eval_cfg.get("n_splits", 5)})
    scheme = cv_cfg.get("scheme", "time_series_split")
    if scheme == "time_series_split":
        return run_time_series_cv(models, X, y, cv_cfg.get("n_splits", eval_cfg.get("n_splits", 5)))
    if scheme == "expanding_year":
        splits = [
            (tr, te, f"test_year_{year}")
            for tr, te, year in expanding_year_splits(
                X.index, cv_cfg["min_train_years"], gap_days=cv_cfg.get("gap_days", 0)
            )
        ]
        if not splits:
            raise ValueError("expanding_year CV produced no folds; check min_train_years and the date range")
        return _run_splits(models, X, y, splits)
    raise ValueError(f"Unknown CV scheme: {scheme}")


def aggregate_fold_metrics(per_fold_metrics: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    """Aggregate per-fold metrics into mean +/- std across folds.

    Args:
        per_fold_metrics: List of per-fold metric dicts.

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

    Kept from v0 for comparability. It assumes independent daily errors, so
    the Diebold-Mariano test below is the reported significance test in v1.

    Args:
        model_errors: Per-sample absolute errors of the candidate model.
        baseline_errors: Per-sample absolute errors of the baseline, aligned
            1:1 with ``model_errors``.

    Returns:
        Dict with 't_statistic', 'p_value', 'mean_absolute_error_reduction'
        (baseline MAE - model MAE; positive means the model improves on the
        baseline), 'significant_at_0.05' and 'n_paired_samples'.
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


def diebold_mariano(
    loss_reference: np.ndarray, loss_model: np.ndarray, hac_lags: int = 0, horizon: int = 1
) -> dict[str, float]:
    """Diebold-Mariano test of equal predictive accuracy.

    The loss differential is ``d_t = loss_reference_t - loss_model_t``, so a
    positive mean means the model has the lower loss. The variance of the mean
    differential uses a Newey-West (Bartlett kernel) estimate with
    ``hac_lags`` lags, which accounts for autocorrelated forecast errors. The
    statistic gets the Harvey-Leybourne-Newbold small-sample correction and is
    compared with a Student t distribution with n - 1 degrees of freedom
    (two-sided; the survival function is used so very small p-values do not
    underflow to exactly zero).

    Args:
        loss_reference: Per-day loss of the reference forecast.
        loss_model: Per-day loss of the candidate forecast, aligned 1:1.
        hac_lags: Number of Newey-West lags (0 gives the plain variance).
        horizon: Forecast horizon h used in the HLN correction.

    Returns:
        Dict with 'dm_statistic', 'p_value', 'mean_loss_difference',
        'model_better' and 'n'.
    """
    d = np.asarray(loss_reference, dtype=float) - np.asarray(loss_model, dtype=float)
    n = len(d)
    if n < 3:
        raise ValueError("Diebold-Mariano test needs at least 3 paired observations")
    d_mean = d.mean()
    centered = d - d_mean
    long_run_var = float(centered @ centered) / n
    for k in range(1, hac_lags + 1):
        weight = 1.0 - k / (hac_lags + 1.0)
        autocov = float(centered[k:] @ centered[:-k]) / n
        long_run_var += 2.0 * weight * autocov
    long_run_var = max(long_run_var, 1e-18)

    dm = d_mean / np.sqrt(long_run_var / n)
    hln = np.sqrt((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n)
    dm_corrected = float(dm * hln)
    p_value = float(2.0 * stats.t.sf(abs(dm_corrected), df=n - 1))
    return {
        "dm_statistic": dm_corrected,
        "p_value": p_value,
        "mean_loss_difference": float(d_mean),
        "model_better": bool(d_mean > 0),
        "n": int(n),
    }


def skill_score(error_model: float, error_reference: float) -> float:
    """Forecast skill: 1 - error_model / error_reference (1 is perfect, 0 equals the reference)."""
    return float(1.0 - error_model / error_reference)


def block_bootstrap_indices(n: int, block_length: int, rng: np.random.Generator) -> np.ndarray:
    """Draw one moving-block bootstrap resample of positions 0..n-1.

    Args:
        n: Number of observations.
        block_length: Length of each contiguous block of days.
        rng: Seeded NumPy random generator.

    Returns:
        Integer array of length n.
    """
    block_length = max(1, min(block_length, n))
    n_blocks = int(np.ceil(n / block_length))
    starts = rng.integers(0, n - block_length + 1, size=n_blocks)
    return (starts[:, None] + np.arange(block_length)[None, :]).ravel()[:n]


def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_iterations: int,
    confidence_level: float,
    rng: np.random.Generator,
) -> dict[str, float]:
    """Bootstrap a confidence interval for a single metric (v0 independent resampling).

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


def block_bootstrap_summary(
    y_true: np.ndarray,
    predictions: dict[str, np.ndarray],
    references: list[str],
    n_iterations: int,
    confidence_level: float,
    block_length: int,
    rng: np.random.Generator,
) -> tuple[dict[str, dict[str, dict[str, float]]], dict[str, dict[str, dict[str, dict[str, float]]]]]:
    """Block-bootstrap CIs for every model's metrics and skill scores.

    All models are scored on the same resampled days in each iteration, so
    the skill-score intervals respect the pairing between models.

    Args:
        y_true: Pooled out-of-fold ground truth.
        predictions: Model name -> pooled out-of-fold predictions.
        references: Model names used as skill-score references.
        n_iterations: Number of bootstrap resamples.
        confidence_level: e.g. 0.95.
        block_length: Block length in days.
        rng: Seeded random generator.

    Returns:
        Tuple (metric_ci, skill_ci). metric_ci[model][metric] has
        point_estimate / ci_lower / ci_upper. skill_ci[model][reference]
        has 'rmse_skill' and 'mae_skill' entries of the same form.
    """
    names = list(predictions)
    pred_matrix = np.column_stack([predictions[n] for n in names])
    n = len(y_true)
    boot = {m: {"rmse": [], "mae": [], "r2": []} for m in names}
    skill_boot: dict[str, dict[str, dict[str, list[float]]]] = {
        m: {r: {"rmse_skill": [], "mae_skill": []} for r in references if r in names and r != m} for m in names
    }

    for _ in range(n_iterations):
        idx = block_bootstrap_indices(n, block_length, rng)
        yt = y_true[idx]
        err = pred_matrix[idx] - yt[:, None]
        mse = (err ** 2).mean(axis=0)
        mae = np.abs(err).mean(axis=0)
        sst = ((yt - yt.mean()) ** 2).sum()
        r2 = 1.0 - (err ** 2).sum(axis=0) / sst
        rmse = np.sqrt(mse)
        position = {nm: j for j, nm in enumerate(names)}
        for m in names:
            j = position[m]
            boot[m]["rmse"].append(rmse[j])
            boot[m]["mae"].append(mae[j])
            boot[m]["r2"].append(r2[j])
            for r in skill_boot[m]:
                k = position[r]
                skill_boot[m][r]["rmse_skill"].append(1.0 - rmse[j] / rmse[k])
                skill_boot[m][r]["mae_skill"].append(1.0 - mae[j] / mae[k])

    alpha = 1 - confidence_level
    lo_q, hi_q = 100 * (alpha / 2), 100 * (1 - alpha / 2)
    point = {nm: compute_point_metrics(y_true, predictions[nm]) for nm in names}

    metric_ci: dict[str, dict[str, dict[str, float]]] = {}
    skill_ci: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for m in names:
        metric_ci[m] = {
            metric: {
                "point_estimate": float(point[m][metric]),
                "ci_lower": float(np.percentile(boot[m][metric], lo_q)),
                "ci_upper": float(np.percentile(boot[m][metric], hi_q)),
            }
            for metric in ("rmse", "mae", "r2")
        }
        skill_ci[m] = {}
        for r in skill_boot[m]:
            skill_ci[m][r] = {
                "rmse_skill": {
                    "point_estimate": skill_score(point[m]["rmse"], point[r]["rmse"]),
                    "ci_lower": float(np.percentile(skill_boot[m][r]["rmse_skill"], lo_q)),
                    "ci_upper": float(np.percentile(skill_boot[m][r]["rmse_skill"], hi_q)),
                },
                "mae_skill": {
                    "point_estimate": skill_score(point[m]["mae"], point[r]["mae"]),
                    "ci_lower": float(np.percentile(skill_boot[m][r]["mae_skill"], lo_q)),
                    "ci_upper": float(np.percentile(skill_boot[m][r]["mae_skill"], hi_q)),
                },
            }
    return metric_ci, skill_ci


def evaluate_models(
    models: dict[str, Any],
    X: pd.DataFrame,
    y: pd.Series,
    config: dict[str, Any],
    precomputed_cv: tuple[dict[str, list[dict[str, float]]], dict[str, dict[str, np.ndarray]]] | None = None,
    output_path_key: str = "metrics_output_path",
) -> dict[str, Any]:
    """Full evaluation pipeline: CV metrics, significance tests, skill, bootstrap CIs.

    Args:
        models: Dict of model name -> unfit model instance. Must include a
            "Persistence" entry to serve as the legacy baseline.
        X: Feature matrix.
        y: Target vector.
        config: Full pipeline configuration.
        precomputed_cv: Optional (per_fold_metrics, oof) tuple from a prior
            ``run_cv`` call, so the same out-of-fold predictions can be reused
            by ``evaluation/conditions.py`` without refitting every model.
        output_path_key: Key under ``evaluation`` that names the output JSON
            (the tuned run writes to a different file).

    Returns:
        Combined results dict, also written to the configured output path.
    """
    eval_cfg = config["evaluation"]
    rng = np.random.default_rng(config["random_seed"])

    if precomputed_cv is not None:
        per_fold_metrics, oof = precomputed_cv
    else:
        logger.info("Running cross-validation for models: %s", list(models.keys()))
        per_fold_metrics, oof = run_cv(models, X, y, eval_cfg)

    baseline_name = "Persistence"
    if baseline_name not in oof:
        raise ValueError(f"'{baseline_name}' model required in `models` for the legacy t-test")

    names = list(oof.keys())
    y_true = oof[names[0]]["y_true"]
    predictions = {name: oof[name]["y_pred"] for name in names}
    references = [r for r in eval_cfg.get("reference_models", [baseline_name]) if r in names]
    cv_cfg = eval_cfg.get("cv", {})

    metric_ci, skill_ci = block_bootstrap_summary(
        y_true, predictions, references,
        eval_cfg["bootstrap_iterations"], eval_cfg["bootstrap_confidence_level"],
        eval_cfg.get("bootstrap_block_length_days", 1), rng,
    )

    abs_err = {name: np.abs(y_true - predictions[name]) for name in names}
    sq_err = {name: (y_true - predictions[name]) ** 2 for name in names}
    hac_lags = eval_cfg.get("dm_hac_lags", 0)

    results: dict[str, Any] = {
        "cv_scheme": cv_cfg.get("scheme", "time_series_split"),
        "n_folds": len(per_fold_metrics[names[0]]),
        "n_oof_days": int(len(y_true)),
        "oof_date_range": [str(oof[names[0]]["index"].min().date()), str(oof[names[0]]["index"].max().date())],
        "bootstrap": {
            "iterations": eval_cfg["bootstrap_iterations"],
            "block_length_days": eval_cfg.get("bootstrap_block_length_days", 1),
            "confidence_level": eval_cfg["bootstrap_confidence_level"],
        },
        "dm_hac_lags": hac_lags,
        "references": references,
        "models": {},
    }

    for name in names:
        cv_summary = aggregate_fold_metrics(per_fold_metrics[name])

        significance = None
        if name != baseline_name:
            significance = paired_t_test(abs_err[name], abs_err[baseline_name])

        dm_results = {}
        for ref in references:
            if ref == name:
                continue
            dm_results[ref] = {
                "squared_error": diebold_mariano(sq_err[ref], sq_err[name], hac_lags),
                "absolute_error": diebold_mariano(abs_err[ref], abs_err[name], hac_lags),
            }

        years = np.asarray(oof[name]["index"].year)
        per_year_rmse = {
            int(yr): float(np.sqrt(np.mean(sq_err[name][years == yr]))) for yr in sorted(set(years.tolist()))
        }

        results["models"][name] = {
            "cv_metrics_mean_std": cv_summary,
            "per_fold_metrics": per_fold_metrics[name],
            "bootstrap_95ci": metric_ci[name],
            "skill_scores": skill_ci[name],
            "diebold_mariano": dm_results,
            "significance_vs_baseline": significance,
            "per_year_rmse": per_year_rmse,
            "n_oof_samples": int(len(y_true)),
        }

        primary = eval_cfg.get("primary_reference")
        primary_skill = skill_ci[name].get(primary, {}).get("rmse_skill") if primary else None
        logger.info(
            "%-16s | RMSE=%.3f+/-%.3f | MAE=%.3f+/-%.3f | R2=%.3f+/-%.3f%s",
            name,
            cv_summary["rmse"]["mean"], cv_summary["rmse"]["std"],
            cv_summary["mae"]["mean"], cv_summary["mae"]["std"],
            cv_summary["r2"]["mean"], cv_summary["r2"]["std"],
            f" | RMSE skill vs {primary}={primary_skill['point_estimate']:+.3f}" if primary_skill else "",
        )

    output_path = resolve_path(eval_cfg[output_path_key])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info("CV metrics saved to %s", output_path)

    return results
