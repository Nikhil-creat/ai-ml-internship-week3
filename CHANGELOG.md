# Changelog

All notable changes to this project are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/) and the project uses semantic versioning.

## [1.0.0] - 2026-12-12
### Added
- Model development: 5 algorithms plus a voting ensemble compared with a Dummy baseline, stratified 5-fold cross-validation, tuning, no data leakage.
- Probability calibration, thresholds chosen from out-of-fold data, cost-based net benefit and a sensitivity grid.
- Conformal prediction (Stay / Churn / Uncertain), per-customer reason codes, subgroup and error analysis.
- `churn_toolkit` package: input schema validation, engineered features, uncertainty, explanations, drift monitoring (PSI and KS), predictor with SHA-256 integrity check.
- Command-line tools `predict.py` and `monitor.py`, and `benchmark.py`.
- Flask REST API: `/health`, `/model-info`, `/predict`, `/drift`, `/metrics`, `/openapi.json`, optional `X-API-Key` authentication, request logging.
- Docker, docker-compose, Makefile, GitHub Actions CI, 23 automated tests, model card.
- Churn Intelligence Console (GitHub Pages): risk simulator, model results, monitoring and API guide.

### Known limitations
- Trained on synthetic data; drift scenarios are simulated; the Docker image was not built in the development environment.
