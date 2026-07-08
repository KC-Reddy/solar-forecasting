"""Publication-quality visualizations for the solar forecasting pipeline.

Every figure is saved at the configured DPI with titles, axis labels, and
legends, to results/figures/.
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
        ax.scatter(y_true, y_pred, alpha=0.4, s=18, edgecolor="none")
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


def plot_shap_summary(
    model: Any, X_sample: pd.DataFrame, model_name: str, config: dict[str, Any]
) -> Path | None:
    """SHAP summary (beeswarm) plot showing feature impact on predictions.

    Args:
        model: A fitted model object exposing the underlying estimator via
            ``.model`` (RandomForestForecaster / XGBoostForecaster wrapper).
        X_sample: Feature matrix (or a representative sample of it) to
            explain.
        model_name: Name of the model (used in title/filename).
        config: Full pipeline configuration.

    Returns:
        Path to the saved figure, or None if SHAP computation failed.
    """
    import shap

    _setup_style(config)
    try:
        underlying = getattr(model, "model", model)
        explainer = shap.TreeExplainer(underlying)
        shap_values = explainer.shap_values(X_sample)
    except Exception as exc:
        logger.warning("SHAP computation failed for %s: %s", model_name, exc)
        return None

    fig = plt.figure(figsize=(10, 8))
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
) -> Path:
    """Line plot of actual vs. predicted next-day irradiance over time.

    Args:
        dates: Chronological index for the out-of-fold test period.
        y_true: Actual next-day irradiance values, aligned to ``dates``.
        predictions: Model name -> predicted values array, aligned to ``dates``.
        config: Full pipeline configuration.
        filename: Output filename.

    Returns:
        Path to the saved figure.
    """
    _setup_style(config)
    fig, ax = plt.subplots(figsize=(16, 6))
    ax.plot(dates, y_true, label="Actual", color="black", linewidth=1.5, alpha=0.8)
    for name, preds in predictions.items():
        ax.plot(dates, preds, label=name, linewidth=1.1, alpha=0.8)

    ax.set_xlabel("Date")
    ax.set_ylabel("Next-day irradiance (kWh/m²/day)")
    ax.set_title("Actual vs. Predicted Next-Day Irradiance Over Time (Out-of-Fold)", fontsize=13, fontweight="bold")
    ax.legend(loc="upper right", ncol=len(predictions) + 1, fontsize=9)
    fig.autofmt_xdate()
    fig.tight_layout()
    return _savefig(fig, filename, config)


def plot_condition_bar_chart(
    condition_results: dict[str, Any], config: dict[str, Any], filename: str = "condition_breakdown.png"
) -> Path:
    """Grouped bar chart of RMSE per model, split by clear-sky vs cloudy days.

    Args:
        condition_results: Output of ``evaluation.conditions.evaluate_by_condition``.
        config: Full pipeline configuration.
        filename: Output filename.

    Returns:
        Path to the saved figure.
    """
    _setup_style(config)
    models = list(condition_results["models"].keys())
    clear_rmse = [condition_results["models"][m].get("clear_sky", {}).get("rmse", np.nan) for m in models]
    cloudy_rmse = [condition_results["models"][m].get("cloudy", {}).get("rmse", np.nan) for m in models]

    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.bar(x - width / 2, clear_rmse, width, label="Clear sky", color=sns.color_palette("colorblind")[2])
    ax.bar(x + width / 2, cloudy_rmse, width, label="Cloudy", color=sns.color_palette("colorblind")[3])

    ax.set_xlabel("Model")
    ax.set_ylabel("RMSE (kWh/m²/day)")
    ax.set_title(
        f"Model Performance by Sky Condition (KT threshold = {condition_results['clear_sky_kt_threshold']})",
        fontsize=13, fontweight="bold",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend()

    for i, (c, cl) in enumerate(zip(clear_rmse, cloudy_rmse)):
        if not np.isnan(c):
            ax.text(i - width / 2, c, f"{c:.1f}", ha="center", va="bottom", fontsize=8)
        if not np.isnan(cl):
            ax.text(i + width / 2, cl, f"{cl:.1f}", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    return _savefig(fig, filename, config)


def generate_all_plots(
    full_df: pd.DataFrame,
    X: pd.DataFrame,
    oof: dict[str, dict[str, Any]],
    fitted_models: dict[str, Any],
    condition_results: dict[str, Any],
    config: dict[str, Any],
) -> list[Path]:
    """Generate the full suite of plots for the pipeline run.

    Args:
        full_df: Combined feature + target + raw-column data frame (for the
            correlation heatmap).
        X: Feature matrix (for SHAP explanation sampling).
        oof: Per-model out-of-fold {'y_true', 'y_pred', 'index'} dict.
        fitted_models: Per-model instances fit on the full dataset (used for
            feature importance and SHAP; RandomForest/XGBoost only).
        condition_results: Output of evaluate_by_condition.
        config: Full pipeline configuration.

    Returns:
        List of paths to all generated figures.
    """
    paths = []

    corr_columns = [
        c for c in [
            "ALLSKY_SFC_SW_DWN_today", "CLRSKY_SFC_SW_DWN_today", "ALLSKY_KT_today",
            "T2M_today", "RH2M_today", "WS2M_today",
            "day_of_year_sin", "day_of_year_cos", "target_next_day_irradiance",
        ] if c in full_df.columns
    ]
    paths.append(plot_correlation_heatmap(full_df, corr_columns, config))

    paths.append(plot_pred_vs_actual(oof, config))

    for name in ("RandomForest", "XGBoost"):
        if name in fitted_models:
            paths.append(plot_feature_importance(fitted_models[name].feature_importances_, name, config))

    for name in ("XGBoost", "RandomForest"):
        if name in fitted_models:
            sample = X.sample(min(200, len(X)), random_state=config["random_seed"])
            shap_path = plot_shap_summary(fitted_models[name], sample, name, config)
            if shap_path:
                paths.append(shap_path)
            break  # one SHAP plot (on the best-performing tree model) is sufficient

    baseline_index = oof["Persistence"]["index"]
    predictions = {name: data["y_pred"] for name, data in oof.items() if name != "Persistence"}
    paths.append(plot_time_series(baseline_index, oof["Persistence"]["y_true"], predictions, config))

    paths.append(plot_condition_bar_chart(condition_results, config))

    return paths
