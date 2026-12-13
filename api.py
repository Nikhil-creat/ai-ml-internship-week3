"""
REST API for the churn model (Flask).

    python api.py                      # development server on http://127.0.0.1:8000
    gunicorn -b 0.0.0.0:8000 api:app   # production-style server (used in the Dockerfile)

Endpoints
    GET  /health        liveness check and model checksum
    GET  /model-info    model description, thresholds, metrics, required fields and allowed values
    GET  /metrics       Prometheus-style counters (requests, latency, predictions by risk tier)
    GET  /openapi.json  machine-readable API description
    POST /predict       one customer object, a list of customers, or {"customers": [...]}  -> probability, tier, confidence, reasons
    POST /drift         a batch of customers (30 to 5000) -> drift report against the training data

Security: set the environment variable CHURN_API_KEY to require the header  X-API-Key  on /predict and /drift.
"""
import hmac
import json
import logging
import os
import threading
import time
import uuid
from collections import Counter
from flask import Flask, jsonify, request

import pandas as pd
from churn_toolkit.features import add_engineered_features
from churn_toolkit.monitoring import drift_report, drift_summary
from churn_toolkit.predictor import Predictor
from churn_toolkit.schema import ValidationError

MAX_BATCH, MIN_DRIFT, MAX_DRIFT = 1000, 30, 5000
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges", "num_services", "avg_monthly_spend"]
CATEGORICAL = ["Contract", "InternetService", "PaymentMethod", "TechSupport", "OnlineSecurity", "PaperlessBilling", "SeniorCitizen"]
PROTECTED = {"/predict", "/drift"}
HERE = os.path.dirname(os.path.abspath(__file__))
logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("churn-api")


def openapi_spec(version: str) -> dict:
    err = {"description": "error", "content": {"application/json": {"schema": {"type": "object", "properties": {"error": {"type": "string"}, "details": {"type": "array", "items": {"type": "string"}}}}}}}
    body = {"required": True, "content": {"application/json": {"schema": {"type": "object", "description": "customer fields from /model-info, or {'customers': [...]}"}}}}
    sec = [{"ApiKey": []}]
    return {"openapi": "3.0.3", "info": {"title": "Churn Prediction API", "version": version, "description": "Calibrated churn model with confidence and reason codes."},
            "components": {"securitySchemes": {"ApiKey": {"type": "apiKey", "in": "header", "name": "X-API-Key"}}},
            "paths": {
                "/health": {"get": {"summary": "Liveness check", "responses": {"200": {"description": "ok"}}}},
                "/model-info": {"get": {"summary": "Model, thresholds, metrics and input contract", "responses": {"200": {"description": "model description"}}}},
                "/metrics": {"get": {"summary": "Prometheus-style metrics", "responses": {"200": {"description": "text metrics"}}}},
                "/predict": {"post": {"summary": "Score customers", "security": sec, "requestBody": body,
                                      "responses": {"200": {"description": "predictions"}, "400": err, "401": err, "413": err, "422": err}}},
                "/drift": {"post": {"summary": "Drift report for a batch (30 to 5000 customers)", "security": sec, "requestBody": body,
                                    "responses": {"200": {"description": "drift summary and per-feature PSI"}, "400": err, "401": err, "422": err}}}}}


def create_app(predictor: Predictor = None, api_key: str = None) -> Flask:
    app = Flask(__name__)
    pred = predictor or Predictor()
    key = api_key if api_key is not None else os.environ.get("CHURN_API_KEY")
    version = pred.meta.get("model_version", "1.0.0")
    stats, lock = {"req": Counter(), "ms": 0.0, "tiers": Counter()}, threading.Lock()
    ref = {}

    @app.before_request
    def _start():
        request.environ["t0"], request.environ["rid"] = time.time(), uuid.uuid4().hex[:8]
        if key and request.path in PROTECTED and not hmac.compare_digest(request.headers.get("X-API-Key", ""), key):
            return jsonify(error="missing or invalid X-API-Key header"), 401

    @app.after_request
    def _log(resp):
        ms = (time.time() - request.environ.get("t0", time.time())) * 1000
        resp.headers["X-Request-ID"] = request.environ.get("rid", "")
        with lock:
            stats["req"][(request.path, resp.status_code)] += 1; stats["ms"] += ms
        log.info(json.dumps({"id": request.environ.get("rid"), "path": request.path, "status": resp.status_code, "ms": round(ms, 1)}))
        return resp

    @app.get("/health")
    def health():
        return jsonify(status="ok", model=pred.meta["model"], version=version, sha256=pred.meta["model_sha256"][:12])

    @app.get("/model-info")
    def info():
        m = pred.meta
        return jsonify(model=m["model"], version=version, test_roc_auc=m["test_roc_auc"], thresholds=m["thresholds"], conformal=m["conformal"],
                       test_metrics=m["test_metrics_at_profit_threshold"], data_note=m["data_note"],
                       required_fields=pred.schema["features"], numeric_ranges=pred.schema["numeric"], categorical_values=pred.schema["categorical"],
                       note="num_services, avg_monthly_spend and is_autopay are calculated automatically when omitted")

    @app.get("/openapi.json")
    def spec():
        return jsonify(openapi_spec(version))

    @app.get("/metrics")
    def metrics():
        with lock:
            lines = ["# TYPE churn_api_requests_total counter"]
            lines += [f'churn_api_requests_total{{path="{p}",status="{s}"}} {n}' for (p, s), n in sorted(stats["req"].items())]
            lines += ["# TYPE churn_api_request_duration_ms_sum counter", f"churn_api_request_duration_ms_sum {stats['ms']:.1f}",
                      "# TYPE churn_api_predictions_total counter"]
            lines += [f'churn_api_predictions_total{{risk_tier="{t}"}} {n}' for t, n in sorted(stats["tiers"].items())]
        return "\n".join(lines) + "\n", 200, {"Content-Type": "text/plain; version=0.0.4"}

    def read_rows():
        body = request.get_json(silent=True)
        if body is None:
            return None, (jsonify(error="request body must be valid JSON"), 400)
        rows = body.get("customers") if isinstance(body, dict) and "customers" in body else body
        rows = [rows] if isinstance(rows, dict) else rows
        if not isinstance(rows, list) or not rows or not all(isinstance(r, dict) for r in rows):
            return None, (jsonify(error="send a customer object, a list of customers, or {'customers': [...]}"), 400)
        return rows, None

    @app.post("/predict")
    def predict():
        rows, err = read_rows()
        if err: return err
        if len(rows) > MAX_BATCH:
            return jsonify(error=f"at most {MAX_BATCH} customers per request"), 413
        df = pd.DataFrame(rows)
        try:
            _, warnings = pred.prepare(df)
            res = pred.score(df, explain=True)
        except ValidationError as e:
            return jsonify(error="validation failed", details=e.errors), 422
        with lock:
            stats["tiers"].update(res["risk_tier"])
        out = [{"churn_probability": float(r.churn_probability), "risk_tier": r.risk_tier, "confidence": r.confidence,
                "raises_risk": r.raises_risk.split("; ") if r.raises_risk != "none" else [],
                "lowers_risk": r.lowers_risk.split("; ") if r.lowers_risk != "none" else []} for r in res.itertuples()]
        return jsonify(count=len(out), predictions=out, warnings=warnings)

    @app.post("/drift")
    def drift():
        rows, err = read_rows()
        if err: return err
        if not MIN_DRIFT <= len(rows) <= MAX_DRIFT:
            return jsonify(error=f"drift checks need between {MIN_DRIFT} and {MAX_DRIFT} customers"), 422
        cur = add_engineered_features(pd.DataFrame(rows))
        missing = [c for c in NUMERIC + CATEGORICAL if c not in cur.columns]
        if missing:
            return jsonify(error="validation failed", details=[f"Input is missing required columns: {missing}"]), 422
        if "df" not in ref:
            ref["df"] = add_engineered_features(pd.read_csv(os.path.join(HERE, "customer_churn_cleaned.csv")))
        rep = drift_report(ref["df"], cur, NUMERIC, CATEGORICAL)
        return jsonify(summary=drift_summary(rep), features=json.loads(rep.round(4).to_json(orient="records")))

    return app


app = create_app() if __name__ != "__main__" else None

if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=8000)
