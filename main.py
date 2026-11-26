"""End-to-end orchestration for the next-day solar irradiance forecasting pipeline.

Stages: fetch (real NASA POWER data) -> validate -> feature engineering ->
expanding-window cross-validated evaluation of baselines and learned models
with Diebold-Mariano tests and skill scores -> clear/cloudy/dusty breakdown ->
nested hyperparameter tuning -> feature ablation -> SHAP and figures ->
summary report.

Run with:  python main.py [--force-refetch] [--skip-tuning] [--skip-ablation] [--skip-plots]

The v0 pipeline can be reproduced by pointing --config at a config that sets
evaluation.cv.scheme to "time_series_split" and uses the 2023-2024 date range.
"""

import argparse
import copy
import hashlib
import json
import platform
import random
import sys
import time

import numpy as np
import pandas as pd

from src.data.fetch import load_or_fetch
from src.data.validate import validate_data
from src.evaluation.ablation import run_feature_ablation
from src.evaluation.conditions import evaluate_by_condition
from src.evaluation.metrics import evaluate_models, expanding_year_splits, run_cv
from src.features.engineering import build_feature_set
from src.models.forecaster import build_learned_model, build_models
from src.models.tuning import build_tuned_models
from src.utils.config import load_config, resolve_path
from src.utils.logger import get_logger
from src.visualization.plots import compute_shap_values, generate_all_plots


def set_global_seeds(seed: int) -> None:
    """Seed every source of randomness used across the pipeline."""
    random.seed(seed)
    np.random.seed(seed)


def _write_json(path_str: str, payload: dict) -> None:
    path = resolve_path(path_str)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)


def compute_shap_artifacts(X: pd.DataFrame, y: pd.Series, config: dict):
    """Fit XGBoost on every year before the last test year and explain the last year out of sample.

    Returns:
        Tuple (model, X_sample, shap_values, model_name), or None if SHAP failed.
    """
    shap_cfg = config["shap"]
    years = np.asarray(X.index.year)
    last_year = int(years.max())
    model = build_learned_model("XGBoost", config["models"]["xgboost"], config["random_seed"])
    model.fit(X[years < last_year], y[years < last_year])
    test_rows = X[years == last_year]
    sample = test_rows.sample(min(shap_cfg["sample_size"], len(test_rows)), random_state=config["random_seed"])
    values = compute_shap_values(model, sample)
    if values is None:
        return None
    importance = pd.Series(np.abs(values).mean(axis=0), index=sample.columns).sort_values(ascending=False)
    _write_json(shap_cfg["output_path"], {
        "model": "XGBoost",
        "fit_years": f"{int(years.min())}-{last_year - 1}",
        "explained_year": last_year,
        "n_explained_rows": int(len(sample)),
        "mean_abs_shap_kwh_m2_day": importance.to_dict(),
    })
    return model, sample, values, "XGBoost"


def save_oof_predictions(oof: dict, path_str: str) -> None:
    """Write the pooled out-of-fold predictions of every model to one CSV (date, truth, one column per model)."""
    first = next(iter(oof.values()))
    frame = pd.DataFrame({"y_true": first["y_true"]}, index=first["index"])
    for name, data in oof.items():
        frame[name] = data["y_pred"]
    path = resolve_path(path_str)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index_label="date")


def write_run_manifest(config: dict, df: pd.DataFrame, X: pd.DataFrame, elapsed: float) -> None:
    """Record versions, data range and a config hash so a run can be reproduced."""
    import sklearn
    import xgboost

    config_text = json.dumps(config, sort_keys=True, default=str)
    _write_json("results/metrics/run_manifest.json", {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "config_sha256": hashlib.sha256(config_text.encode()).hexdigest(),
        "data_rows": int(len(df)),
        "data_range": [str(df.index.min().date()), str(df.index.max().date())],
        "feature_rows": int(len(X)),
        "n_features": int(X.shape[1]),
        "elapsed_seconds": round(elapsed, 1),
    })


def print_final_summary(df, X, cv_results, condition_results, tuned_results, ablation_results, figure_paths, config) -> None:
    """Print a human-readable end-of-run summary to stdout."""
    line = "=" * 92
    primary = config["evaluation"].get("primary_reference")
    print(f"\n{line}\nSOLAR IRRADIANCE FORECASTING PIPELINE — FINAL SUMMARY\n{line}")
    print(f"\nLocation: {config['location']['name']} "
          f"({config['location']['latitude']}, {config['location']['longitude']})")
    print(f"Data: {df.shape[0]} days ({df.index.min().date()} to {df.index.max().date()}), "
          f"{X.shape[0]} usable rows, {X.shape[1]} features")
    print(f"CV: {cv_results['cv_scheme']}, {cv_results['n_folds']} folds, {cv_results['n_oof_days']} out-of-fold days "
          f"({cv_results['oof_date_range'][0]} to {cv_results['oof_date_range'][1]})")

    def table(results, title):
        print(f"\n{'-'*92}\n{title}\n{'-'*92}")
        print(f"{'Model':<22}{'RMSE':<16}{'MAE':<16}{'R2':<16}{'RMSE skill vs ' + str(primary):<30}")
        for name, res in results["models"].items():
            m = res["cv_metrics_mean_std"]
            skill = res["skill_scores"].get(primary, {}).get("rmse_skill")
            skill_text = (f"{skill['point_estimate']:+.3f} [{skill['ci_lower']:+.3f}, {skill['ci_upper']:+.3f}]"
                          if skill else "-")
            print(f"{name:<22}{m['rmse']['mean']:.3f}+/-{m['rmse']['std']:.3f}  "
                  f"{m['mae']['mean']:.3f}+/-{m['mae']['std']:.3f}  "
                  f"{m['r2']['mean']:.3f}+/-{m['r2']['std']:.3f}  {skill_text}")
        print(f"\nDiebold-Mariano (squared error, HAC lags={results['dm_hac_lags']}); p-values, positive = model better:")
        for name, res in results["models"].items():
            parts = []
            for ref, tests in res["diebold_mariano"].items():
                t = tests["squared_error"]
                parts.append(f"vs {ref}: p={t['p_value']:.4f} ({'+' if t['model_better'] else '-'})")
            if parts:
                print(f"  {name:<22}" + "   ".join(parts))

    table(cv_results, "CROSS-VALIDATED PERFORMANCE (default hyperparameters)")
    if tuned_results:
        table(tuned_results, "CROSS-VALIDATED PERFORMANCE (nested tuned hyperparameters)")

    print(f"\n{'-'*92}\nPERFORMANCE BY SKY CONDITION (RMSE, kWh/m2/day)\n{'-'*92}")
    kt = condition_results["kt_split"]
    print(f"Legacy KT split (KT >= {kt['kt_threshold']}): clear {kt['n_days']['clear_sky']} days "
          f"({100 * kt['share_clear']:.0f}%), cloudy {kt['n_days']['cloudy']} days")
    if "sky_classes" in condition_results:
        sc = condition_results["sky_classes"]
        print(f"Sky classes (cloud >= {sc['cloud_threshold_pct']}%, AOD >= {sc['aod_threshold']}): {sc['n_days']}")
        header = f"{'Model':<22}" + "".join(f"{c:<14}" for c in sc["n_days"])
        print(header)
        for name, res in sc["models"].items():
            print(f"{name:<22}" + "".join(f"{res[c].get('rmse', float('nan')):<14.3f}" for c in sc["n_days"]))

    if ablation_results:
        print(f"\n{'-'*92}\nFEATURE ABLATION (change in RMSE when the group is removed)\n{'-'*92}")
        for model, groups in ablation_results["models"].items():
            ordered = sorted(((g, r) for g, r in groups.items() if g != "full"), key=lambda kv: -kv[1]["delta_rmse"])
            print(f"{model}: " + ", ".join(f"{g} {r['delta_rmse']:+.4f}" for g, r in ordered))

    print(f"\n{'-'*92}\nOUTPUT LOCATIONS\n{'-'*92}")
    print(f"Processed CSV:        {resolve_path(config['data']['processed_csv_path'])}")
    print(f"Engineered features:  {resolve_path(config['features']['engineered_csv_path'])}")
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
    parser.add_argument("--skip-tuning", action="store_true", help="Skip the nested hyperparameter tuning stage")
    parser.add_argument("--skip-ablation", action="store_true", help="Skip the feature ablation stage")
    parser.add_argument("--skip-plots", action="store_true", help="Skip figure generation")
    args = parser.parse_args()

    start_time = time.time()

    config = load_config(args.config) if args.config else load_config()
    set_global_seeds(config["random_seed"])

    logger = get_logger("main", log_file=config["logging"]["log_file"], level=config["logging"]["level"])
    logger.info("Starting solar irradiance forecasting pipeline")

    try:
        logger.info("STAGE 1/8: Data acquisition")
        df = load_or_fetch(config, force_refetch=args.force_refetch)

        logger.info("STAGE 2/8: Data validation")
        validate_data(df, config)

        logger.info("STAGE 3/8: Feature engineering")
        X, y, full_df = build_feature_set(df, config)

        logger.info("STAGE 4/8: Baselines and learned models, cross-validated evaluation")
        cv_models = build_models(config)
        per_fold_metrics, oof = run_cv(cv_models, X, y, config["evaluation"])
        cv_results = evaluate_models(cv_models, X, y, config, precomputed_cv=(per_fold_metrics, oof))

        save_oof_predictions(oof, "results/metrics/oof_predictions.csv")

        logger.info("STAGE 5/8: Performance breakdown by sky condition")
        condition_cols = [c for c in ("target_day_condition_kt", "target_day_cloud_amt", "target_day_aod") if c in full_df.columns]
        condition_results = evaluate_by_condition(
            cv_models, X, y, full_df[condition_cols], config, precomputed_oof=oof
        )

        tuned_results = None
        if config["tuning"]["enabled"] and not args.skip_tuning:
            logger.info("STAGE 6/8: Nested hyperparameter tuning")
            tuned_models = build_tuned_models(config)
            tuned_pf, tuned_oof = run_cv(tuned_models, X, y, config["evaluation"])
            merged_pf = {n: per_fold_metrics[n] for n in cv_models if n not in ("RandomForest", "XGBoost")}
            merged_oof = {n: oof[n] for n in cv_models if n not in ("RandomForest", "XGBoost")}
            for name in tuned_models:
                merged_pf[f"{name}_tuned"] = tuned_pf[name]
                merged_oof[f"{name}_tuned"] = tuned_oof[name]
            tuned_config = copy.deepcopy(config)
            tuned_config["evaluation"]["tuned_output_path"] = config["tuning"]["tuned_output_path"]
            tuned_results = evaluate_models(
                {n: None for n in merged_oof}, X, y, tuned_config,
                precomputed_cv=(merged_pf, merged_oof), output_path_key="tuned_output_path",
            )
            _write_json("results/metrics/tuning_history.json", {
                name: model.history for name, model in tuned_models.items()
            })
        else:
            logger.info("STAGE 6/8: Tuning skipped")

        ablation_results = None
        if config["ablation"]["enabled"] and not args.skip_ablation:
            logger.info("STAGE 7/8: Feature ablation")
            full_learned_oof = {n: oof[n] for n in ("RandomForest", "XGBoost")}
            ablation_results = run_feature_ablation(X, y, config, full_oof=full_learned_oof)
        else:
            logger.info("STAGE 7/8: Ablation skipped")

        figure_paths = []
        if not args.skip_plots:
            logger.info("STAGE 8/8: SHAP and visualization")
            full_fit_models = build_models(config, include_baselines=False)
            for name, model in full_fit_models.items():
                model.fit(X, y)
            shap_artifacts = compute_shap_artifacts(X, y, config) if config["shap"]["enabled"] else None
            figure_paths = generate_all_plots(
                full_df, X, oof, full_fit_models, condition_results, config,
                cv_results=cv_results, ablation_results=ablation_results, shap_artifacts=shap_artifacts,
            )
        else:
            logger.info("STAGE 8/8: Plots skipped")

        elapsed = time.time() - start_time
        write_run_manifest(config, df, X, elapsed)
        logger.info("Pipeline completed successfully in %.1fs", elapsed)

        print_final_summary(df, X, cv_results, condition_results, tuned_results, ablation_results, figure_paths, config)

    except Exception:
        logger.exception("Pipeline failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
