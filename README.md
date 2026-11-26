# Satellite-Informed ML for Next-Day Solar Irradiance Forecasting, Muscat, Oman

GUtech SEED 2027 project. PI: Dr. Ali Al-Humairi. Researcher: Krishna Chaitanya Reddy Kothakapu.
Phase 1 uses NASA POWER daily data (2001 to 2024). Phase 2 will add Shams ground data once access is agreed.

## Run

    pip install -r requirements.txt
    python main.py                     # all 8 stages, about 40 minutes
    python main.py --skip-tuning --skip-ablation --skip-plots   # core CV only, about 4 minutes
    python main.py --config config/experiments/v0_reproduction.yaml --skip-tuning --skip-ablation --skip-plots

## Stages

1. Fetch NASA POWER (cached, refetched if config changes)
2. Validate
3. Features (44, next-day target by shift(-1) on the label only)
4. Expanding-year CV of Persistence, SmartPersistence, Climatology, RandomForest, XGBoost, with block-bootstrap CIs and Diebold-Mariano tests
5. Clear, cloudy and dusty breakdown with threshold sensitivity
6. Nested hyperparameter tuning
7. Leave-one-group-out ablation
8. SHAP and figures

## Results (v1)

See docs/RESULTS_LOG.md for numbers and docs/CHANGES_v1.md for what changed since v0 and why. Short version: with the 24-year record, RandomForest and XGBoost reduce RMSE by about 15 percent against persistence (significant). Gains are concentrated on clear and dusty days and are small on cloudy days. The v0 null result came from a 120-day first training window.

## Layout

config/ (config.yaml, experiments/), src/{data,features,models,evaluation,visualization,utils}, tests/ (33 tests), results/, docs/.

## Limits

NASA POWER is a modelled product, not ground truth. Skill here is skill at forecasting that series.
