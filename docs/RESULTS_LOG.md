# Results log

Run date: 2026-11-24. Full pipeline: results/metrics/run_manifest.json (python 3.13, numpy 2.4.6, pandas 3.0.3, scikit-learn 1.9.0, xgboost 3.3.0, 2295 s). Config hash 9115d519.

Data: NASA POWER daily, Muscat, 2001-01-01 to 2024-12-31, 8766 rows, 8759 usable after lags, 44 features.
Validation: expanding-year, 22 folds (test years 2003 to 2024), 8035 out-of-fold days.

Primary comparison (RMSE in kWh/m2/day, reference smart persistence):

- Smart persistence 0.6696, naive persistence 0.6694, climatology 0.6927
- RandomForest 0.5712, skill 0.147 (0.130, 0.162), DM p 1.2e-25
- XGBoost 0.5650, skill 0.156 (0.138, 0.173), DM p 5.9e-26
- RandomForest tuned 0.5649, XGBoost tuned 0.5704

Sky classes (clear 5775, cloudy 1323, dusty 937 days): skill vs smart persistence RF 0.275 / 0.040 / 0.307, XGBoost 0.288 / 0.053 / 0.276 (clear / cloudy / dusty).

Files: results/metrics/{cv_metrics, cv_metrics_tuned, condition_breakdown, ablation, shap_importance, tuning_history, run_manifest}.json, oof_predictions.csv, results/figures/*.png.

Not produced by any code and never to be cited: "89% accuracy on cloudy days", and any statement that Shams sensors drifted. No Shams data has been accessed.
