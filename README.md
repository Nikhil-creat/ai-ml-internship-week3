# Customer Churn Prediction: From Model to Production-Ready ML System

![Customer Churn Intelligence](assets/social-preview.png)

![Python](https://img.shields.io/badge/Python-3.12-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-orange) ![Flask](https://img.shields.io/badge/API-Flask-lightgrey) ![Docker](https://img.shields.io/badge/Docker-ready-2496ED) ![Tests](https://github.com/Nikhil-creat/ai-ml-internship-week3/actions/workflows/ci.yml/badge.svg)

**AI/ML Internship, Next Gen Software Hub** - Task 3 (Week 3) - Intern: Nikhil Chary Sriramoju

Builds, tunes and evaluates models that predict which telecom customers will churn, then goes beyond the notebook: calibrated probabilities, honest uncertainty (conformal prediction), per-customer reason codes, drift monitoring, input validation, model integrity checks, a REST API, Docker packaging, automated tests and an interactive risk simulator.

## Architecture
```mermaid
flowchart LR
    A[Week 2 cleaned data] --> B[Pipeline: scale + encode + model]
    B --> C[5-fold CV, tuning, ensemble]
    C --> D[Select on CV only]
    D --> E[Calibrated final model]
    E --> F[(models/<br/>model + SHA-256<br/>schema + explainer)]
    F --> G[predict.py CLI]
    F --> H[Flask REST API<br/>validation + reasons + confidence]
    H --> I[Docker / gunicorn]
    J[New data batch] --> K[monitor.py<br/>PSI + KS drift]
    F --> L[Browser risk simulator]
```

## What is inside
| Layer | Features |
|---|---|
| **Modelling** | 5 algorithms + soft-voting ensemble + Dummy baseline, stratified 5-fold CV, randomised search, no data leakage (pipelines), test set used once |
| **Decisions** | probability calibration, thresholds from out-of-fold data, cost-based net benefit, sensitivity grid, gains and lift |
| **Trust** | conformal prediction sets (honest "uncertain" label), bootstrap confidence intervals, subgroup fairness check, error analysis |
| **Explainability** | permutation importance, odds ratios, **per-customer reason codes** (fidelity 0.996 with the model) |
| **Operations** | input schema validation, SHA-256 model integrity check, **PSI + KS drift monitoring** CLI, structured request logging |
| **Serving** | `predict.py` CLI, **Flask REST API** (`/predict`, `/drift`, `/model-info`, `/health`, `/metrics`, `/openapi.json`), optional API-key auth, Dockerfile + compose, Makefile |
| **Quality** | 23 automated tests (model, toolkit, API), GitHub Actions CI, model card, changelog, security policy, issue and PR templates |

## Results (test set, 700 customers)
| Model (threshold 0.5) | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.690 | 0.492 | 0.764 | 0.599 | 0.792 |
| Gradient Boosting | 0.680 | 0.483 | 0.788 | 0.599 | 0.791 |
| Voting Ensemble | 0.730 | 0.540 | 0.726 | 0.620 | 0.791 |
| Random Forest | 0.706 | 0.510 | 0.736 | 0.602 | 0.788 |
| Neural Network (MLP) | 0.740 | 0.587 | 0.476 | 0.526 | 0.771 |
| Dummy (always "No") | 0.697 | 0.000 | 0.000 | 0.000 | 0.500 |

The top models are statistically tied in cross-validation (ROC-AUC 0.811 to 0.816, std 0.015), so the simplest, **Logistic Regression**, was chosen and calibrated.

| Key finding | Result |
|---|---|
| Final model | Calibrated Logistic Regression, ROC-AUC **0.79** (95% CI 0.76 to 0.83), Brier 0.194 to **0.167** |
| At the profit threshold (0.28) | Recall **0.78**, Precision 0.48, F1 0.60 |
| Top 20% highest-risk customers hold | **42%** of churners (lift 2.1x) |
| Net benefit (illustrative assumptions) | about **$18,500** with the model vs **$4,000** contacting everyone |
| Conformal prediction (10% error) | decisive answer for **67%** of customers, **83%** accurate; 33% flagged for human review |
| Drift simulation | untouched data: 0 alerts (max PSI 0.02); strong shift: 6 alerts |

## Visualizations
| | |
|---|---|
| ![CV](visualizations/01_cv_model_comparison.png) | ![Gains](visualizations/08_gains_and_net_benefit.png) |
| ![Conformal](visualizations/12_conformal_prediction.png) | ![Drift](visualizations/14_drift_monitoring.png) |

## Quick start
```bash
pip install -r requirements.txt
jupyter notebook Week3_ML_Model_Development.ipynb     # full analysis (about 1 minute to run)
python predict.py --demo                              # scored customers with confidence and reasons
python predict.py --input customers.csv --output scored.csv
python monitor.py --new new_batch.csv                 # drift report, exit code 1 on alert
python api.py                                         # REST API on http://127.0.0.1:8000
python -m pytest -q                                   # 23 tests
python benchmark.py                                   # latency and throughput
```

### REST API example
```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "gender":"Male","SeniorCitizen":0,"Partner":"No","Dependents":"No","tenure":11,"PhoneService":"Yes","MultipleLines":"No",
  "InternetService":"Fiber optic","OnlineSecurity":"No","OnlineBackup":"No","DeviceProtection":"No","TechSupport":"No",
  "StreamingTV":"Yes","StreamingMovies":"Yes","Contract":"Month-to-month","PaperlessBilling":"Yes",
  "PaymentMethod":"Electronic check","MonthlyCharges":92.6,"TotalCharges":1018.6}'
```
Response (shape): `churn_probability`, `risk_tier`, `confidence` (Stay / Churn / Uncertain), `raises_risk`, `lowers_risk`. Invalid input returns HTTP 422 with a list of problems; malformed JSON returns 400; more than 1000 rows returns 413.

| Endpoint | Purpose |
|---|---|
| `GET /health` | liveness, version and model checksum |
| `GET /model-info` | metrics, thresholds, required fields and allowed values |
| `POST /predict` | probability, tier, confidence and reasons (1 to 1000 customers) |
| `POST /drift` | drift report for a batch of 30 to 5000 customers |
| `GET /metrics` | Prometheus-style counters |
| `GET /openapi.json` | OpenAPI 3 description |

**Security:** `export CHURN_API_KEY=your-secret` makes `/predict` and `/drift` require the header `X-API-Key`. Use HTTPS in any real deployment (see `SECURITY.md`).

**Performance** (measured with `benchmark.py` on a 1-CPU development sandbox; your machine will differ): about **26 ms** per single prediction including reason codes (p50, p95 28 ms) and about **3,800 customers per second** in batch.

### Docker
```bash
docker build -t churn-api .
docker run --rm -p 8000:8000 churn-api
```
(The Dockerfile and compose file follow the standard pattern but were not built in the development environment.)

**Churn Intelligence Console** (live demo: risk simulator with presets and confidence, model results, monitoring, API guide): `https://nikhil-creat.github.io/ai-ml-internship-week3/`

## Project structure
```
Week3_ML_Model_Development.ipynb   notebook (18 steps, with outputs)
churn_toolkit/                     reusable package: features, schema, uncertainty, explain, monitoring, predictor
api.py                             Flask REST API
predict.py / monitor.py / benchmark.py   scoring, drift monitoring, latency benchmark
models/                            churn_model.joblib, model_metadata.json, schema.json, explainer.json
tests/                             23 tests (model, toolkit, API)
MODEL_CARD.md                      intended use, performance, limits, ethics, maintenance
CHANGELOG.md, SECURITY.md, CONTRIBUTING.md, CITATION.cff, LICENSE
assets/social-preview.png          banner (also used as the GitHub social preview)
.github/                           CI workflow, issue templates, PR template
Dockerfile, docker-compose.yml, Makefile, requirements*.txt
dashboard/index.html               Churn Intelligence Console (GitHub Pages)
model_comparison.csv, cross_validation_results.csv, threshold_comparison.csv, metrics.json
customer_churn_cleaned.csv         input data from Week 2
visualizations/                    14 charts
```

## Honest notes
- The data is **synthetic** (Week 2 generator, roughly logistic relationship), so a linear model fitting well is expected. Real data needs a fresh comparison.
- Business numbers rest on stated assumptions (offer cost $75, 30% saved, customer value $889); the notebook includes a sensitivity grid.
- Conformal coverage on the test set is 0.7 to 2.4 points below target in every case (sampling error is about 1.6 points), so the guarantee holds approximately.
- Drift scenarios are **simulated**; no real production drift was observed.
- Reason codes come from the linear model, so they would not apply unchanged to a tree-based final model.

## Next (Week 4)
End-to-end project: Streamlit or Gradio front end on this API, project report, screenshots, and a re-run on the real Kaggle Telco dataset.
