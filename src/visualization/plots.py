"""Publication-quality visualizations for the solar forecasting pipeline.

Every figure is saved at the configured DPI with titles, axis labels, and
legends, to results/figures/.

v1 adds skill-score, per-year error and ablation figures, makes the condition
chart work for any set of sky classes, and shows only the last two test years
in the time-series overlay so it stays readable on a 24-year record.
"""

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.utils.config import resolve_path
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _setup_style(config: dict[str, Any]) -> None:
    try:
        plt.style.use(config["visualization"]["style"])
    except (OSError, ValueError):
        logger.warning("Style '%s' not found, falling back to default", config["visualization"]["style"])
    sns.set_palette("colorblind")


def _savefig(fig: plt.Figure, filename: str, config: dict[str, Any]) -> Path:
    figures_dir = resolve_path(config["visualization"]["figures_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)
    out_path = figures_dir / filename
    fig.savefig(out_path, dpi=config["visualization"]["dpi"], bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved figure to %s", out_path)
    return out_path


def plot_correlation_heatmap(
    df: pd.DataFrame, columns: list[str], config: dict[str, Any], filename: str = "correlation_heatmap.png"
) -> Path:
    """Plot a correlation heatmap of the given numeric columns.

    Args:
        df: Data frame containing the columns to correlate.
        columns: Subset of columns to include (keeps the heatmap readable).
        config: Full pipeline configuration.
        filename: Output filename.

    Returns:
        Path to the saved figure.
    """
    _setup_style(config)
    available = [c for c in columns if c in df.columns]
    corr = df[available].corr()

    fig, ax = plt.subplots(figsize=(max(8, len(available) * 0.6), max(6, len(available) * 0.55)))
    sns.heatmap(
        corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1,
        square=True, linewidths=0.5, cbar_kws={"label": "Pearson correlation"}, ax=ax,
    )
    ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    return _savefig(fig, filename, config)


def plot_pred_vs_actual(
    oof: dict[str, dict[str, np.ndarray]], config: dict[str, Any], filename: str = "pred_vs_actual.png"
) -> Path:
    """Scatter plot of predicted vs. actual next-day irradiance for every model.

    Args:
        oof: Model name -> {'y_true', 'y_pred'} out-of-fold arrays.
        config: Full pipeline configuration.
        filename: Output filename.

    Returns:
        Path to the saved figure.
    """
    _setup_style(config)
    n_models = len(oof)
    fig, axes = plt.subplots(1, n_models, figsize=(6 * n_models, 6), sharex=True, sharey=True)
    if n_models == 1:
        axes = [axes]

    all_vals = np.concatenate([np.concatenate([d["y_true"], d["y_pred"]]) for d in oof.values()])
    lo, hi = np.min(all_vals), np.max(all_vals)

    for ax, (name, data) in zip(axes, oof.items()):
        y_true, y_pred = data["y_true"], data["y_pred"]
        ax.scatter(y_true, y_pred, alpha=0.25, s=10, edgecolor="none")
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1.5, label="Perfect prediction")
        ax.set_xlabel("Actual irradiance (kWh/m²/day)")
        ax.set_ylabel("Predicted irradiance (kWh/m²/day)")
        ax.set_title(name, fontsize=12, fontweight="bold")
        ax.legend(loc="upper left", fontsize=9)
        ax.set_aspect("equal", adjustable="box")

    fig.suptitle("Predicted vs. Actual Next-Day Irradiance (Out-of-Fold)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    return _savefig(fig, filename, config)


def plot_feature_importance(
    importances: pd.Series, model_name: str, config: dict[str, Any], top_n: int = 15
) -> Path:
    """Horizontal bar chart of the top-N most important features.

    Args:
        importances: Series of feature importances indexed by feature name,
            sorted descending.
        model_name: Name of the model (used in title/filename).
        config: Full pipeline configuration.
        top_n: Number of top features to display.

    Returns:
        Path to the saved figure.
    """
    _setup_style(config)
    top = importances.head(top_n).sort_values()

    fig, ax = plt.subplots(figsize=(9, max(5, 0.4 * len(top))))
    ax.barh(top.index, top.values, color=sns.color_palette("colorblind")[0])
    ax.set_xlabel("Feature Importance")
    ax.set_title(f"{model_name} — Top {top_n} Feature Importances", fontsize=13, fontweight="bold")
    fig.tight_layout()
    return _savefig(fig, f"feature_importance_{model_name.lower()}.png", config)


def compute_shap_values(model: Any, X_sample: pd.DataFrame) -> np.ndarray | None:
    """Tree SHAP values for a fitted tree model.

    Args:
        model: A fitted forecaster exposing the underlying estimator via ``.model``.
        X_sample: Feature rows to explain.

    Returns:
        Array of SHAP values (rows x features), or None if the computation failed.
    """
    import shap

    try:
        underlying = getattr(model, "model", model)
        explainer = shap.TreeExplainer(underlying)
        return np.asarray(explainer.shap_values(X_sample))
    except Exception as exc:
        logger.warning("SHAP computation failed: %s", exc)
        return None


def plot_shap_summary(
    model: Any, X_sample: pd.DataFrame, model_name: str, config: dict[str, Any],
    shap_values: np.ndarray | None = None,
) -> Path | None:
    """SHAP summary (beeswarm) plot showing feature impact on predictions.

    Args:
        model: A fitted model object exposing the underlying estimator via
            ``.model`` (RandomForestForecaster / XGBoostForecaster wrapper).
        X_sample: Feature matrix (or a representative sample of it) to
            explain.
        model_name: Name of the model (used in title/filename).
        config: Full pipeline configuration.
        shap_values: Precomputed SHAP values for ``X_sample`` (computed here
            if omitted).

    Returns:
        Path to the saved figure, or None if SHAP computation failed.
    """
    import shap

    _setup_style(config)
    if shap_values is None:
        shap_values = compute_shap_values(model, X_sample)
    if shap_values is None:
        return None

    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_sample, show=False, plot_size=None)
    fig = plt.gcf()
    fig.suptitle(f"{model_name} — SHAP Feature Impact Summary", fontsize=13, fontweight="bold", y=1.02)
    return _savefig(fig, f"shap_summary_{model_name.lower()}.png", config)


def plot_time_series(
    dates: pd.Index,
    y_true: np.ndarray,
    predictions: dict[str, np.ndarray],
    config: dict[str, Any],
    filename: str = "time_series_actual_vs_predicted.png",
    last_n_days: int = 730,
) -> Path:
    """Line plot of actual vs. predicted next-day irradiance over time.

    Args:
        dates: Chronological index for the out-of-fold test period.
        y_true: Actual next-day irradiance values, aligned to ``dates``.
        predictions: Model name -> predicted values array, aligned to ``dates``.
        config: Full pipeline configuration.
        filename: Output filename.
        last_n_days: Only the most recent N days are drawn (24 years would be
            unreadable).

    Returns:
        Path to the saved figure.
    """
    _setup_style(config)
    sl = slice(-last_n_days, None)
    fig, ax = plt.subplots(figsize=(16, 6))
    ax.plot(dates[sl], y_true[sl], label="Actual", color="black", linewidth=1.5, alpha=0.8)
    for name, preds in predictions.items():
        ax.plot(dates[sl], preds[sl], label=name, linewidth=1.1, alpha=0.8)

    ax.set_xlabel("Date")
    ax.set_ylabel("Next-day irradiance (kWh/m²/day)")
    ax.set_title("Actual vs. Predicted Next-Day Irradiance (Out-of-Fold, last two test years)", fontsize=13, fontweight="bold")
    ax.legend(loc="upper right", ncol=len(predictions) + 1, fontsize=9)
    fig.autofmt_xdate()
    fig.tight_layout()
    return _savefig(fig, filename, config)


def plot_condition_bar_chart(
    condition_results: dict[str, Any],
    config: dict[str, Any],
    filename: str = "condition_breakdown.png",
    key: str = "sky_classes",
) -> Path:
    """Grouped bar chart of RMSE per model, split by sky condition.

    Args:
        condition_results: Output of ``evaluation.conditions.evaluate_by_condition``.
        config: Full pipeline configuration.
        filename: Output filename.
        key: Which split to draw: "sky_classes" (clear/cloudy/dusty) or
            "kt_split" (legacy clear/cloudy by KT).

    Returns:
        Path to the saved figure.
    """
    _setup_style(config)
    block = condition_results[key]
    classes = list(block["n_days"].keys())
    models = list(block["models"].keys())
    palette = sns.color_palette("colorblind")

    x = np.arange(len(models))
    width = 0.8 / len(classes)

    fig, ax = plt.subplots(figsize=(11, 6))
    for i, cls in enumerate(classes):
        rmse = [block["models"][m].get(cls, {}).get("rmse", np.nan) for m in models]
        bars = ax.bar(x + (i - (len(classes) - 1) / 2) * width, rmse, width,
                      label=f"{cls} (n={block['n_days'][cls]})", color=palette[2 + i])
        for rect, value in zip(bars, rmse):
            if not np.isnan(value):
                ax.text(rect.get_x() + rect.get_width() / 2, value, f"{value:.2f}", ha="center", va="bottom", fontsize=8)

    ax.set_xlabel("Model")
    ax.set_ylabel("RMSE (kWh/m²/day)")
    if key == "sky_classes":
        subtitle = f"cloud ≥ {block['cloud_threshold_pct']:.0f}%, AOD ≥ {block['aod_threshold']}"
    else:
        subtitle = f"KT threshold = {block['kt_threshold']}"
    ax.set_title(f"Model Performance by Sky Condition ({subtitle})", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15)
    ax.legend()
    fig.tight_layout()
    return _savefig(fig, filename, config)


def plot_skill_scores(
    cv_results: dict[str, Any], config: dict[str, Any], reference: str, filename: str = "skill_scores.png"
) -> Path:
    """Bar chart of RMSE skill against one reference, with bootstrap intervals.

    Args:
        cv_results: Output of ``evaluation.metrics.evaluate_models``.
        config: Full pipeline configuration.
        reference: Reference model name (for example "SmartPersistence").
        filename: Output filename.

    Returns:
        Path to the saved figure.
    """
    _setup_style(config)
    names, points, lows, highs = [], [], [], []
    for name, res in cv_results["models"].items():
        skill = res["skill_scores"].get(reference, {}).get("rmse_skill")
        if skill is None:
            continue
        names.append(name)
        points.append(skill["point_estimate"])
        lows.append(skill["point_estimate"] - skill["ci_lower"])
        highs.append(skill["ci_upper"] - skill["point_estimate"])

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.bar(names, points, yerr=[lows, highs], capsize=5, color=sns.color_palette("colorblind")[0])
    ax.axhline(0, color="black", linewidth=1)
    ax.set_ylabel(f"RMSE skill vs {reference}")
    ax.set_title(f"Forecast skill vs {reference} (95% block-bootstrap interval)", fontsize=13, fontweight="bold")
    plt.setp(ax.get_xticklabels(), rotation=15)
    fig.tight_layout()
    return _savefig(fig, filename, config)


def plot_yearly_rmse(
    cv_results: dict[str, Any], config: dict[str, Any], filename: str = "rmse_by_test_year.png"
) -> Path:
    """Line chart of RMSE per test year for every model.

    Args:
        cv_results: Output of ``evaluation.metrics.evaluate_models``.
        config: Full pipeline configuration.
        filename: Output filename.

    Returns:
        Path to the saved figure.
    """
    _setup_style(config)
    fig, ax = plt.subplots(figsize=(12, 5.5))
    for name, res in cv_results["models"].items():
        years = sorted(res["per_year_rmse"], key=int)
        ax.plot([int(y) for y in years], [res["per_year_rmse"][y] for y in years], marker="o", markersize=3, label=name)
    ax.set_xlabel("Test year")
    ax.set_ylabel("RMSE (kWh/m²/day)")
    ax.set_title("Out-of-fold RMSE by test year", fontsize=13, fontweight="bold")
    ax.legend(ncol=3, fontsize=9)
    fig.tight_layout()
    return _savefig(fig, filename, config)


def plot_ablation(
    ablation_results: dict[str, Any], config: dict[str, Any], filename: str = "feature_ablation.png"
) -> Path:
    """Bar chart of the RMSE increase when each feature group is removed.

    Args:
        ablation_results: Output of ``evaluation.ablation.run_feature_ablation``.
        config: Full pipeline configuration.
        filename: Output filename.

    Returns:
        Path to the saved figure.
    """
    _setup_style(config)
    groups = list(ablation_results["groups"].keys())
    models = list(ablation_results["models"].keys())
    x = np.arange(len(groups))
    width = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(12, 5.5))
    for i, model in enumerate(models):
        deltas = [ablation_results["models"][model][g]["delta_rmse"] for g in groups]
        ax.bar(x + (i - (len(models) - 1) / 2) * width, deltas, width, label=model)
    ax.axhline(0, color="black", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, rotation=25, ha="right")
    ax.set_ylabel("Change in RMSE when group removed (kWh/m²/day)")
    ax.set_title("Leave-one-group-out feature ablation (positive = group helped)", fontsize=13, fontweight="bold")
    ax.legend()
    fig.tight_layout()
    return _savefig(fig, filename, config)


def generate_all_plots(
    full_df: pd.DataFrame,
    X: pd.DataFrame,
    oof: dict[str, dict[str, Any]],
    fitted_models: dict[str, Any],
    condition_results: dict[str, Any],
    config: dict[str, Any],
    cv_results: dict[str, Any] | None = None,
    ablation_results: dict[str, Any] | None = None,
    shap_artifacts: tuple[Any, pd.DataFrame, np.ndarray | None, str] | None = None,
) -> list[Path]:
    """Generate the full suite of plots for the pipeline run.

    Args:
        full_df: Combined feature + target + raw-column data frame (for the
            correlation heatmap).
        X: Feature matrix (for SHAP explanation sampling when no explicit
            SHAP artifacts are given).
        oof: Per-model out-of-fold {'y_true', 'y_pred', 'index'} dict.
        fitted_models: Per-model instances fit on the full dataset (used for
            feature importance; RandomForest/XGBoost only).
        condition_results: Output of evaluate_by_condition.
        config: Full pipeline configuration.
        cv_results: Output of evaluate_models (skill and per-year figures).
        ablation_results: Output of run_feature_ablation.
        shap_artifacts: Optional (model, X_sample, shap_values, model_name)
            computed out of sample by main.py.

    Returns:
        List of paths to all generated figures.
    """
    paths = []

    corr_columns = [
        c for c in [
            "ALLSKY_SFC_SW_DWN_today", "CLRSKY_SFC_SW_DWN_today", "ALLSKY_KT_today",
            "T2M_today", "RH2M_today", "WS2M_today",
            "CLOUD_AMT_today", "AOD_55_today", "PW_today", "GCS_THEORY_next_day",
            "day_of_year_sin", "day_of_year_cos", "target_next_day_irradiance",
        ] if c in full_df.columns
    ]
    paths.append(plot_correlation_heatmap(full_df, corr_columns, config))

    shown = {k: v for k, v in oof.items() if k in ("SmartPersistence", "RandomForest", "XGBoost")} or oof
    paths.append(plot_pred_vs_actual(shown, config))

    for name in ("RandomForest", "XGBoost"):
        if name in fitted_models:
            paths.append(plot_feature_importance(fitted_models[name].feature_importances_, name, config))

    if shap_artifacts is not None:
        model, sample, values, model_name = shap_artifacts
        shap_path = plot_shap_summary(model, sample, model_name, config, shap_values=values)
        if shap_path:
            paths.append(shap_path)

    reference_name = next(iter(oof))
    baseline_index = oof[reference_name]["index"]
    predictions = {name: data["y_pred"] for name, data in oof.items() if name in ("SmartPersistence", "RandomForest", "XGBoost")}
    if not predictions:
        predictions = {name: data["y_pred"] for name, data in oof.items() if name != "Persistence"}
    paths.append(plot_time_series(baseline_index, oof[reference_name]["y_true"], predictions, config))

    if "sky_classes" in condition_results:
        paths.append(plot_condition_bar_chart(condition_results, config, "condition_breakdown.png", "sky_classes"))
    paths.append(plot_condition_bar_chart(condition_results, config, "condition_breakdown_kt_split.png", "kt_split"))

    if cv_results is not None:
        primary = config["evaluation"].get("primary_reference")
        if primary:
            paths.append(plot_skill_scores(cv_results, config, primary))
        paths.append(plot_yearly_rmse(cv_results, config))

    if ablation_results is not None:
        paths.append(plot_ablation(ablation_results, config))

    return paths
