"""
REST API for the churn model (Flask).

    python api.py                      # development server on http://127.0.0.1:8000
    gunicorn -b 0.0.0.0:8000 api:app   # production-style server (used in the Dockerfile)

Endpoints
    GET  /health       liveness check and model checksum
    GET  /model-info   model description, thresholds, metrics, required fields and allowed values
    POST /predict      body: one customer object, a list of customers, or {"customers": [...]}
"""
import json
import logging
import time
import uuid
from flask import Flask, jsonify, request

import pandas as pd
from churn_toolkit.predictor import Predictor
from churn_toolkit.schema import ValidationError

MAX_BATCH = 1000
logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("churn-api")


def create_app(predictor: Predictor = None) -> Flask:
    app = Flask(__name__)
    pred = predictor or Predictor()
    app.config["JSON_SORT_KEYS"] = False

    @app.before_request
    def _start():
        request.environ["t0"], request.environ["rid"] = time.time(), uuid.uuid4().hex[:8]

    @app.after_request
    def _log(resp):
        resp.headers["X-Request-ID"] = request.environ.get("rid", "")
        log.info(json.dumps({"id": request.environ.get("rid"), "path": request.path, "status": resp.status_code,
                             "ms": round((time.time() - request.environ.get("t0", time.time())) * 1000, 1)}))
        return resp

    @app.get("/health")
    def health():
        return jsonify(status="ok", model=pred.meta["model"], sha256=pred.meta["model_sha256"][:12])

    @app.get("/model-info")
    def info():
        m = pred.meta
        return jsonify(model=m["model"], test_roc_auc=m["test_roc_auc"], thresholds=m["thresholds"], conformal=m["conformal"],
                       test_metrics=m["test_metrics_at_profit_threshold"], data_note=m["data_note"],
                       required_fields=pred.schema["features"], numeric_ranges=pred.schema["numeric"], categorical_values=pred.schema["categorical"],
                       note="num_services, avg_monthly_spend and is_autopay are calculated automatically when omitted")

    @app.post("/predict")
    def predict():
        body = request.get_json(silent=True)
        if body is None:
            return jsonify(error="request body must be valid JSON"), 400
        rows = body.get("customers") if isinstance(body, dict) and "customers" in body else body
        rows = [rows] if isinstance(rows, dict) else rows
        if not isinstance(rows, list) or not rows or not all(isinstance(r, dict) for r in rows):
            return jsonify(error="send a customer object, a list of customers, or {'customers': [...]}"), 400
        if len(rows) > MAX_BATCH:
            return jsonify(error=f"at most {MAX_BATCH} customers per request"), 413
        df = pd.DataFrame(rows)
        try:
            _, warnings = pred.prepare(df)
            res = pred.score(df, explain=True)
        except ValidationError as e:
            return jsonify(error="validation failed", details=e.errors), 422
        out = [{"churn_probability": float(r.churn_probability), "risk_tier": r.risk_tier, "confidence": r.confidence,
                "raises_risk": r.raises_risk.split("; ") if r.raises_risk != "none" else [],
                "lowers_risk": r.lowers_risk.split("; ") if r.lowers_risk != "none" else []} for r in res.itertuples()]
        return jsonify(count=len(out), predictions=out, warnings=warnings)

    return app


app = create_app() if __name__ != "__main__" else None

if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=8000)
