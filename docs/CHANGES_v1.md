# Changes from v0 to v1

Project: Satellite-Informed Machine Learning for Next-Day Solar Irradiance Forecasting in Oman (GUtech SEED 2027).
Site: Muscat (23.5330 N, 58.5922 E). Data: NASA POWER daily, 2001-01-01 to 2024-12-31.
All numbers in this file come from code run in this session. Where a number is not reproduced, it is marked unverified.

## The idea in one analogy

v0 tried to judge a weather forecaster by watching them for four months and then checking five days of predictions. The forecaster looked no better than "tomorrow equals today", but four months is too little data to learn the seasons, and five test windows are too few to tell luck from skill. v1 gives the forecaster 22 years of history, tests them on 22 separate years in order, and asks a proper statistical question about whether the gap is real.

## What the v0 result really was

v0 reported that the learned models did not significantly beat persistence. That finding is correct for what v0 measured, and v1 explains why.

- v0 used 600 data rows in 5 time-series folds, so the first training window was about 120 days.
- The v0 pipeline on the unchanged code reproduces: Persistence RMSE 0.7538, RandomForest 0.6936, not significant (see the experiment table below).
- With the 2001 to 2024 record and expanding-year validation, both models beat both persistence baselines by about 15 percent in RMSE, with block-bootstrap confidence intervals that exclude zero and Diebold-Mariano p-values far below 0.001.

## Headline v1 results (22 folds, 8035 out-of-fold days, 2003 to 2024)

RMSE is in kWh/m2/day. Skill is 1 minus RMSE(model)/RMSE(reference), reference is smart persistence. CIs are 95 percent moving-block bootstrap (block 14 days, 2000 draws).

| Model | RMSE (95% CI) | Skill vs smart persistence (95% CI) | DM p (squared error) |
|---|---|---|---|
| Persistence | 0.6694 (0.6296, 0.7078) | 0.0003 (-0.0000, 0.0006) | 0.072 |
| Smart persistence | 0.6696 (0.6299, 0.7080) | reference | reference |
| Climatology | 0.6927 (0.6536, 0.7338) | -0.0344 (-0.0675, -0.0038) | 0.042 |
| RandomForest | 0.5712 (0.5401, 0.6022) | 0.147 (0.130, 0.162) | 1.2e-25 |
| XGBoost | 0.5650 (0.5341, 0.5963) | 0.156 (0.138, 0.173) | 5.9e-26 |
| RandomForest tuned | 0.5649 | 0.157 (0.140, 0.171) | not computed |
| XGBoost tuned | 0.5704 | 0.148 (0.129, 0.166) | not computed |

Reading the table honestly:

- Smart persistence is no better than naive persistence at Muscat. The clear-sky index barely changes from one day to the next, so scaling by it gains nothing.
- Climatology is worse than persistence.
- Tuning does not help robustly. RF improves by about 0.006 RMSE, XGBoost gets worse by about 0.005, and the intervals overlap with the untuned models.

## Where the gain comes from

| Experiment | Window | Folds | RandomForest skill vs persistence | XGBoost skill vs persistence |
|---|---|---|---|---|
| v0 as published (rerun) | 600 rows | 5 | 0.080 (-0.018, 0.153) | 0.065 (-0.043, 0.148) |
| v1 features, v0 window | 600 rows | 5 | 0.086 (-0.009, 0.157) | 0.082 (-0.021, 0.162) |
| v0 features, long record | 2001 to 2024 | 22 | 0.145 (0.127, 0.160) | 0.143 (0.125, 0.160) |
| v1 features, long record | 2001 to 2024 | 22 | 0.147 (0.130, 0.162) | 0.156 (0.138, 0.173) |
| v1 features, long record, 30-day embargo | 2001 to 2024 | 22 | 0.148 (0.131, 0.163) | 0.154 (0.136, 0.171) |

The long record accounts for almost all of the improvement. The new features add roughly one percentage point and the 30-day embargo changes nothing, so there is no train-to-test carry-over leakage. Diebold-Mariano p-values (squared error) for the long-record experiments are 3.4e-25 (RF) and 1.5e-24 (XGBoost) with v0 features, and 7.7e-26 and 7.5e-26 with the 30-day embargo. On the short window they are 0.113 and 0.221 (v0 rerun) and 0.086 and 0.116 (v1 features), so nothing on the short window is significant. The experiments were rerun after the p-value fix.

## Sky-condition results

Classes are assigned from the target day itself: cloudy if CLOUD_AMT is at least 50 percent, dusty if not cloudy and AOD_55 is at least 0.6, otherwise clear. Counts: clear 5775, cloudy 1323, dusty 937.

| Class | Smart persistence RMSE | RandomForest skill | XGBoost skill |
|---|---|---|---|
| Clear | 0.4919 | 0.275 | 0.288 |
| Cloudy | 1.1911 | 0.040 | 0.053 |
| Dusty | 0.5920 | 0.307 | 0.276 |

The hypothesis "the learned models gain most on cloudy days" is not supported. Gains are largest on clear and dusty days, small on cloudy days. v0 showed the same direction. Across the sensitivity grid (cloud 40/50/60, AOD 0.5/0.6/0.8) the cloudy skill stays between roughly 1 and 10 percent. The legacy split (KT at or above 0.65) gives 22 to 25 percent on clear days and about 12 percent on cloudy days and is kept for comparison with v0.

## Ablation (leave one feature group out, change in RMSE, positive means the group helped)

| Group | RandomForest delta (DM p) | XGBoost delta (DM p) |
|---|---|---|
| Cloud | +0.0053 (0.0001) | +0.0127 (<0.0001) |
| Water vapour | +0.0011 (0.016) | +0.0059 (0.0001) |
| Aerosol | -0.0006 (0.139) | +0.0030 (0.026) |
| Theoretical clear-sky | +0.0009 (0.021) | -0.0008 (0.627) |
| Lags | -0.0005 (0.695) | +0.0081 (0.002) |
| Rolling means | +0.0006 (0.385) | +0.0013 (0.337) |
| Seasonal | +0.0003 (0.474) | +0.0015 (0.236) |
| Temperature, humidity, wind | +0.0001 (0.946) | +0.0030 (0.110) |
| All v1-added features together | +0.0014 (0.074) | +0.0085 (<0.0001) |

Cloud and water vapour are the groups that help both models. Several groups do nothing measurable. SHAP on 2024 (XGBoost fitted on 2001 to 2023) ranks today's irradiance, today's clear-sky irradiance, today's cloud amount and today's precipitable water highest.

## What changed, file by file

### config/config.yaml
- What: dates now 20010101 to 20241231; AOD_55 and PW added to the request; timeout 120 s; irradiance range corrected; new blocks for theoretical clear-sky, CV scheme, bootstrap, DM lags, references, sky classes, tuning, ablation and SHAP.
- Why: every setting that affects a result now lives in one file, so a run is reproducible from its config hash.
- Note: the v0 irradiance range check used 550, a W/m2-scale bound, on data in kWh/m2/day. It could never fire. It is now 0 to 12.

### src/data/fetch.py
- What: `_cache_matches_config` compares the cached CSV with the requested dates and parameters and refetches on mismatch.
- Why: v0 silently reused a stale cached file, so changing the dates in config would have had no effect.

### src/features/engineering.py
- What: `theoretical_clearsky_daily` and `create_theoretical_clearsky_features` add GCS_THEORY_today and GCS_THEORY_next_day from pvlib Ineichen clear-sky, integrated over the local solar day. Lags added for CLOUD_AMT, AOD_55 and PW. Metadata columns for sky classes.
- Why: the plan asks for atmospheric inputs and a physical clear-sky reference. The next-day target is still made with shift(-1) on the label only. 44 features, 8759 usable rows.

### src/models/baseline.py
- What: SmartPersistenceBaseline (forecast = today's clear-sky index times tomorrow's clear-sky irradiance) and ClimatologyBaseline (day-of-year mean of training years, smoothed over 7 days each side).
- Why: naive persistence alone is a weak bar. The plan asks for stronger references.

### src/models/forecaster.py and src/models/tuning.py (new)
- What: `build_models` returns the baselines and both learners. `TunedForecaster` runs random search where the default config is always candidate 0 and the inner validation uses the last 2 years of the training window.
- Why: tuning is nested inside each fold, so the test year never influences a hyperparameter.

### src/evaluation/metrics.py
- What: `expanding_year_splits` (one fold per test year, at least 2 training years, optional embargo), `run_cv` dispatcher, `diebold_mariano` with Newey-West variance (7 lags) and the Harvey-Leybourne-Newbold correction, `skill_score`, moving-block bootstrap.
- Why: v0 compared models with a paired t-test on errors and an iid bootstrap, which ignore the strong day-to-day correlation of forecast errors. Both are kept as legacy fields.
- Fix: the v0-style DM p-value underflowed to exactly 0. It now uses `scipy.stats.t.sf`, so very small p-values are reported as real numbers.

### src/evaluation/conditions.py
- What: three target-day sky classes with a sensitivity grid. The KT split is retained.
- Why: the plan names clear, cloudy and dusty conditions. KT is a diagnostic, not a class definition.

### src/evaluation/ablation.py (new)
- What: leave-one-group-out ablation with DM tests.
- Why: the plan asks which inputs matter.

### src/visualization/plots.py
- What: skill-score chart, per-year RMSE, ablation chart, out-of-sample SHAP summary; the time-series plot shows the last 730 days.
- Why: the earlier plots covered only the short window.

### main.py
- What: 8 stages with flags `--config`, `--force-refetch`, `--skip-tuning`, `--skip-ablation`, `--skip-plots`. Writes out-of-fold predictions, the tuning history and a run manifest (library versions, config hash, row counts).
- Why: one command reproduces everything, and each result file records how it was made.

### requirements.txt, .gitignore, config/experiments/, tests/
- pvlib 0.16.1 added. Four experiment configs reproduce v0 and isolate the effect of features, record length and embargo. 33 tests pass, covering baselines, metrics, sky classes, clear-sky features, config and tuning.

### Unchanged
- src/utils/config.py, src/utils/logger.py, src/data/validate.py, and the public signature of `build_feature_set`. The repository structure is the same.

## Caveats

1. The v0 snapshot used for the unchanged rerun was rebuilt by hand from the GitHub connector, because cloning failed. Docstrings are condensed and plots are omitted. Run the real v0 tag on your laptop to confirm.
2. The XGBoost p-value in the v0 README (0.3994) does not reproduce here (0.4409 with pinned library versions). This is unverified and may come from library or hardware differences. It does not change the conclusion.
3. The claim that the longer record drives the gain rests on the four-way experiment above. It is an attribution by comparison, not a proof.
4. NASA POWER is a satellite and reanalysis product, not ground truth. Nothing here uses Shams data. The skill numbers describe forecasting the NASA POWER series.
5. The cloud-class result depends on the 50 percent threshold. The sensitivity grid shows the direction holds, with the size varying.
