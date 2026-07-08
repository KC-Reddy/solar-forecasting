"""End-to-end orchestration for the next-day solar irradiance forecasting pipeline.

Stages: fetch (real NASA POWER data) -> validate -> feature engineering ->
model training -> TimeSeriesSplit CV evaluation with significance testing ->
condition (clear/cloudy) breakdown -> visualization -> summary report.

Run with:  python main.py [--force-refetch]
"""

import argparse
import random
import sys
import time

import numpy as np

from src.data.fetch import load_or_fetch
from src.data.validate import validate_data
from src.evaluation.conditions import evaluate_by_condition
from src.evaluation.metrics import evaluate_models, run_time_series_cv
from src.features.engineering import build_feature_set
from src.models.forecaster import build_models
from src.utils.config import load_config, resolve_path
from src.utils.logger import get_logger
from src.visualization.plots import generate_all_plots


def set_global_seeds(seed: int) -> None:
    """Seed every source of randomness used across the pipeline."""
    random.seed(seed)
    np.random.seed(seed)


def print_final_summary(
    df, X, y, cv_results, condition_results, figure_paths, config
) -> None:
    """Print a human-readable end-of-run summary to stdout."""
    line = "=" * 78
    print(f"\n{line}\nSOLAR IRRADIANCE FORECASTING PIPELINE — FINAL SUMMARY\n{line}")

    print(f"\nLocation: {config['location']['name']} "
          f"({config['location']['latitude']}, {config['location']['longitude']})")
    print(f"Date range requested: {config['data']['start_date']} to {config['data']['end_date']}")
    print(f"Raw data shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Engineered feature matrix: {X.shape[0]} rows x {X.shape[1]} features")

    print(f"\n{'-'*78}\nCROSS-VALIDATED PERFORMANCE ({cv_results['n_splits']}-fold TimeSeriesSplit)\n{'-'*78}")
    header = f"{'Model':<14}{'RMSE (CV)':<18}{'MAE (CV)':<18}{'R2 (CV)':<16}"
    print(header)
    for name, res in cv_results["models"].items():
        m = res["cv_metrics_mean_std"]
        print(
            f"{name:<14}"
            f"{m['rmse']['mean']:.2f} +/- {m['rmse']['std']:.2f}    "
            f"{m['mae']['mean']:.2f} +/- {m['mae']['std']:.2f}    "
            f"{m['r2']['mean']:.3f} +/- {m['r2']['std']:.3f}"
        )

    print(f"\n{'-'*78}\nBOOTSTRAP 95% CONFIDENCE INTERVALS (out-of-fold, pooled)\n{'-'*78}")
    for name, res in cv_results["models"].items():
        ci = res["bootstrap_95ci"]
        print(f"{name}:")
        for metric in ("rmse", "mae", "r2"):
            c = ci[metric]
            print(f"   {metric.upper():<5} = {c['point_estimate']:.3f}  "
                  f"[95% CI: {c['ci_lower']:.3f}, {c['ci_upper']:.3f}]")

    print(f"\n{'-'*78}\nSTATISTICAL SIGNIFICANCE vs. PERSISTENCE BASELINE (paired t-test)\n{'-'*78}")
    for name, res in cv_results["models"].items():
        sig = res["significance_vs_baseline"]
        if sig is None:
            continue
        verdict = "SIGNIFICANT" if sig["significant_at_0.05"] else "not significant"
        print(
            f"{name}: t={sig['t_statistic']:.3f}, p={sig['p_value']:.5f} -> {verdict} (alpha=0.05)\n"
            f"   Mean absolute error reduction vs. baseline: {sig['mean_absolute_error_reduction']:.3f} kWh/m2/day "
            f"(n={sig['n_paired_samples']} paired days)"
        )

    print(f"\n{'-'*78}\nPERFORMANCE BY SKY CONDITION\n{'-'*78}")
    print(f"Clear-sky KT threshold: {condition_results['clear_sky_kt_threshold']} | "
          f"Clear-sky days: {condition_results['n_clear_sky_days']} | "
          f"Cloudy days: {condition_results['n_cloudy_days']}")
    for name, res in condition_results["models"].items():
        clear = res.get("clear_sky", {})
        cloudy = res.get("cloudy", {})
        print(
            f"{name:<14} Clear RMSE={clear.get('rmse', float('nan')):.2f} (n={clear.get('n_days', 0)})   "
            f"Cloudy RMSE={cloudy.get('rmse', float('nan')):.2f} (n={cloudy.get('n_days', 0)})"
        )

    print(f"\n{'-'*78}\nOUTPUT LOCATIONS\n{'-'*78}")
    print(f"Raw data cache:       {resolve_path(config['data']['raw_cache_path'])}")
    print(f"Processed CSV:        {resolve_path(config['data']['processed_csv_path'])}")
    print(f"Engineered features:  {resolve_path(config['features']['engineered_csv_path'])}")
    print(f"Validation report:    {resolve_path(config['validation']['validation_report_path'])}")
    print(f"CV metrics JSON:      {resolve_path(config['evaluation']['metrics_output_path'])}")
    print(f"Condition breakdown:  {resolve_path(config['evaluation']['condition_output_path'])}")
    print(f"Figures ({len(figure_paths)}):")
    for p in figure_paths:
        print(f"   {p}")
    print(f"\n{line}\nPIPELINE COMPLETE\n{line}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Next-day solar irradiance forecasting pipeline")
    parser.add_argument("--config", default=None, help="Path to config.yaml (default: config/config.yaml)")
    parser.add_argument("--force-refetch", action="store_true", help="Force a fresh NASA POWER API fetch")
    args = parser.parse_args()

    start_time = time.time()

    config = load_config(args.config) if args.config else load_config()
    set_global_seeds(config["random_seed"])

    logger = get_logger("main", log_file=config["logging"]["log_file"], level=config["logging"]["level"])
    logger.info("Starting solar irradiance forecasting pipeline")

    try:
        logger.info("STAGE 1/6: Data acquisition")
        df = load_or_fetch(config, force_refetch=args.force_refetch)

        logger.info("STAGE 2/6: Data validation")
        validate_data(df, config)

        logger.info("STAGE 3/6: Feature engineering")
        X, y, full_df = build_feature_set(df, config)
        condition_kt = full_df["target_day_condition_kt"]

        logger.info("STAGE 4/6: Model training & cross-validated evaluation")
        cv_models = build_models(config)
        per_fold_metrics, oof = run_time_series_cv(cv_models, X, y, config["evaluation"]["n_splits"])
        cv_results = evaluate_models(cv_models, X, y, config, precomputed_cv=(per_fold_metrics, oof))

        logger.info("STAGE 5/6: Performance breakdown by sky condition")
        condition_models = build_models(config)
        condition_results = evaluate_by_condition(
            condition_models, X, y, condition_kt, config, precomputed_oof=oof
        )

        logger.info("STAGE 6/6: Visualization")
        full_fit_models = build_models(config)
        for name, model in full_fit_models.items():
            model.fit(X, y)
        figure_paths = generate_all_plots(full_df, X, oof, full_fit_models, condition_results, config)

        elapsed = time.time() - start_time
        logger.info("Pipeline completed successfully in %.1fs", elapsed)

        print_final_summary(df, X, y, cv_results, condition_results, figure_paths, config)

    except Exception:
        logger.exception("Pipeline failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
