# Next-Day Solar Irradiance Forecasting — Muscat, Oman

A research-grade, end-to-end pipeline that forecasts **tomorrow's** daily-mean
all-sky surface shortwave irradiance (`ALLSKY_SFC_SW_DWN`, a standard proxy
for next-day PV energy yield) from real NASA POWER satellite/reanalysis
data, benchmarked against a naive persistence baseline with proper
time-series cross-validation, significance testing, and a clear/cloudy
condition breakdown.

## Table of contents

- [Architecture](#architecture)
- [Methodology & scientific rationale](#methodology--scientific-rationale)
- [Setup](#setup)
- [Running the pipeline](#running-the-pipeline)
- [Running the tests](#running-the-tests)
- [Configuration](#configuration)
- [Outputs](#outputs)
- [Results (real-data run)](#results-real-data-run)

## Architecture

```
solar-forecasting/
├── config/config.yaml          # every tunable parameter — nothing is hardcoded in src/
├── src/
│   ├── data/
│   │   ├── fetch.py             # NASA POWER API client: retries, caching, -999 handling
│   │   └── validate.py          # schema / missingness / physical-range validation
│   ├── features/
│   │   └── engineering.py       # target, lags, rolling means, cyclical seasonal encoding
│   ├── models/
│   │   ├── baseline.py          # naive persistence
│   │   └── forecaster.py        # Random Forest + XGBoost, config-driven
│   ├── evaluation/
│   │   ├── metrics.py           # TimeSeriesSplit CV, paired t-test, bootstrap CIs
│   │   └── conditions.py        # clear-sky vs. cloudy performance breakdown
│   ├── visualization/
│   │   └── plots.py             # heatmap, pred-vs-actual, importances, SHAP, time series
│   └── utils/
│       ├── config.py            # config loader + project-root-relative path resolution
│       └── logger.py            # logging setup
├── tests/                       # pytest unit tests (features + validation)
├── data/raw/                    # cached raw NASA POWER JSON
├── data/processed/              # processed CSVs + validation report
├── results/figures/             # all generated plots (PNG, 300 DPI)
├── results/metrics/             # CV metrics + condition breakdown (JSON)
└── main.py                      # orchestrates the full pipeline end to end
```

## Methodology & scientific rationale

**Why next-day `ALLSKY_SFC_SW_DWN` as the target?**
Daily PV energy yield is, to first order, proportional to plane-of-array
irradiance integrated over the day. Forecasting next-day all-sky surface
shortwave irradiance is therefore a direct, standard proxy for next-day
energy-output forecasting used throughout the solar forecasting literature.

**Why a persistence baseline?**
Persistence (`forecast(t+1) = observed(t)`) is the canonical baseline in
solar forecasting research. It is deceptively strong on clear-sky days,
where irradiance is dominated by smooth, predictable solar geometry, and it
is the benchmark any learned model must beat to be scientifically
interesting. See `src/models/baseline.py`.

**Why `TimeSeriesSplit` instead of a random / single split?**
Irradiance is autocorrelated day-to-day and has strong seasonal structure.
A random K-Fold split would let a model train on days adjacent to (or after)
a test day, leaking information through that autocorrelation and producing
optimistic metrics. `sklearn.model_selection.TimeSeriesSplit` guarantees
every training fold strictly precedes its test fold in time — the only CV
scheme consistent with a real next-day deployment. We use 5 sequential
folds so the estimate is averaged over multiple train/test boundaries and
seasons, not one arbitrary cutoff date. See `src/evaluation/metrics.py`.

**Why cyclical (sin/cos) day-of-year encoding?**
A raw day-of-year integer creates a false discontinuity between day 365 and
day 1. Sin/cos encoding preserves the smooth, periodic nature of seasonal
solar geometry and is flagged in the literature as important for
capturing seasonality in irradiance models. See
`create_cyclical_seasonal_features` in `src/features/engineering.py`.

**Why a paired t-test against persistence?**
Every model and the baseline are evaluated on the *exact same* held-out
days, so their per-day absolute errors are naturally paired. A paired
t-test (`scipy.stats.ttest_rel`) removes the day-to-day variance common to
both models and isolates the effect of the modeling approach — a more
powerful and more correct test here than an unpaired/independent test.

**Why bootstrap confidence intervals?**
Point-estimate RMSE/MAE/R² hide sampling uncertainty. Bootstrap resampling
(2000 iterations by default) of the pooled out-of-fold predictions gives a
distribution-free 95% CI on each metric without assuming normality —
standard practice for reporting uncertainty in applied forecasting
research.

**Why a clear-sky vs. cloudy breakdown?**
This directly tests the hypothesis motivating the whole project: that a
learned model's advantage over persistence should be concentrated on
cloudy days, where day-to-day cloud cover is volatile and persistence's
"tomorrow looks like today" assumption breaks down — rather than being
spread uniformly across all conditions. Days are classified by the
**target (outcome) day's** clearness index (`ALLSKY_KT`), not by the day
the forecast is issued from, so the breakdown reflects what actually
happened, not what was known at forecast time. See
`src/evaluation/conditions.py`. On the real 2023–2024 Muscat data (see
[Results](#results-real-data-run) below), the pipeline finds this
hypothesis only partially supported — the learned models' relative RMSE
improvement over persistence is actually larger on clear-sky days, though
they modestly reduce cloudy-day RMSE too. Reporting the honest result
(rather than the expected one) is the point of running this rigorously.

**Leakage discipline.** Every engineered feature uses only information
available at or before "today" (lags with `shift(k), k >= 1`; rolling means
over current/past values only; raw same-day readings). The forward shift
(`shift(-1)`) is applied exactly once, to the target column only. This is
enforced by unit tests in `tests/test_features.py`.

## Setup

Requires Python 3.11+ (developed/tested on 3.13).

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate

pip install -r requirements.txt
```

## Running the pipeline

```bash
python main.py
```

This fetches (or loads cached) NASA POWER data for Muscat, Oman
(23.5330°N, 58.5922°E, 2023-01-01 to 2024-12-31), validates it, engineers
features, trains/evaluates Random Forest and XGBoost against a persistence
baseline with 5-fold `TimeSeriesSplit` CV, runs the clear/cloudy breakdown,
generates all figures, and prints a full summary to stdout.

To force a fresh API fetch instead of using the cached processed CSV:

```bash
python main.py --force-refetch
```

## Running the tests

```bash
python -m pytest tests/ -v
```

15 unit tests cover feature-engineering correctness (target alignment, lag
correctness, rolling-window correctness, cyclical encoding, and an explicit
no-leakage check) and data validation (schema checks, missing-value
reporting, physical-range checks, and the missingness-threshold guard).

## Configuration

Every parameter — location, date range, API parameters, feature windows,
model hyperparameters, CV fold count, bootstrap iterations, clear-sky
threshold, output paths, random seed — lives in `config/config.yaml`.
Nothing in `src/` is hardcoded; change behavior by editing the config only.

## Outputs

| Path | Contents |
|---|---|
| `data/raw/nasa_power_raw.json` | Cached raw NASA POWER API response |
| `data/processed/solar_daily.csv` | Cleaned daily data (-999 → NaN) |
| `data/processed/solar_features.csv` | Full engineered feature matrix + target |
| `data/processed/validation_report.json` | Schema / missingness / range-violation report |
| `results/metrics/cv_metrics.json` | Per-fold + aggregated CV metrics, bootstrap CIs, paired t-test results |
| `results/metrics/condition_breakdown.json` | Clear-sky vs. cloudy performance per model |
| `results/figures/correlation_heatmap.png` | Feature correlation heatmap |
| `results/figures/pred_vs_actual.png` | Predicted vs. actual scatter, all models |
| `results/figures/feature_importance_{randomforest,xgboost}.png` | Top-15 feature importances |
| `results/figures/shap_summary_xgboost.png` | SHAP beeswarm summary plot |
| `results/figures/time_series_actual_vs_predicted.png` | Out-of-fold time series overlay |
| `results/figures/condition_breakdown.png` | RMSE by model x sky condition |
| `results/pipeline.log` | Full run log |

## Results (real-data run)

Muscat, Oman, 2023-01-01 to 2024-12-31 (731 raw days → 724 engineered rows,
31 features), 5-fold `TimeSeriesSplit`, NASA POWER `community=RE`.
Cloud-amount parameter dynamically resolved to `CLOUD_AMT`.

| Model | RMSE (CV mean±std) | MAE (CV mean±std) | R² (CV mean±std) | p vs. persistence |
|---|---|---|---|---|
| Persistence | 0.69 ± 0.34 | 0.44 ± 0.22 | 0.459 ± 0.279 | — (baseline) |
| Random Forest | 0.66 ± 0.25 | 0.45 ± 0.17 | 0.468 ± 0.297 | 0.7585 (not significant) |
| XGBoost | 0.67 ± 0.24 | 0.46 ± 0.16 | 0.453 ± 0.283 | 0.3994 (not significant) |

Condition breakdown (RMSE, kWh/m²/day):

| Model | Clear-sky (n=223) | Cloudy (n=377) |
|---|---|---|
| Persistence | 0.57 | 0.85 |
| Random Forest | 0.43 | 0.81 |
| XGBoost | 0.42 | 0.82 |

On this two-year window, neither learned model beats persistence at
statistical significance on overall MAE, and the *relative* RMSE gain over
persistence is actually larger on clear-sky days than cloudy days —
evidence against, not for, the "advantage concentrated on cloudy days"
hypothesis as stated. Both learned models do still reduce cloudy-day RMSE
in absolute terms, and Random Forest's overall RMSE is modestly (not
significantly) better than persistence. A longer date range, additional
exogenous features (e.g. aerosol optical depth), or a probabilistic
forecast formulation would be natural next steps to probe this further.
Full per-fold numbers, bootstrap CIs, and exact p-values are in
`results/metrics/cv_metrics.json` and `results/metrics/condition_breakdown.json`.
