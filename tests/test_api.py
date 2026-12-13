"""Tests for the REST API using Flask's test client."""
import os, sys
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from api import create_app

CLIENT = create_app().test_client()
DF = pd.read_csv(os.path.join(ROOT, "customer_churn_cleaned.csv"))
RAW = ["gender", "SeniorCitizen", "Partner", "Dependents", "tenure", "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
       "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod", "MonthlyCharges", "TotalCharges"]


def customer(i=0):
    return DF.loc[i, RAW].to_dict()


def test_health_and_model_info():
    r = CLIENT.get("/health"); assert r.status_code == 200 and r.json["status"] == "ok"
    r = CLIENT.get("/model-info"); assert r.status_code == 200 and "required_fields" in r.json and r.json["test_roc_auc"] > 0.75


def test_predict_single_customer_with_raw_fields_only():
    r = CLIENT.post("/predict", json=customer(0))
    assert r.status_code == 200 and r.json["count"] == 1
    p = r.json["predictions"][0]
    assert 0 <= p["churn_probability"] <= 1 and p["risk_tier"] in {"Low", "Medium", "High"}


def test_predict_batch_returns_one_prediction_per_customer():
    rows = [customer(i) for i in range(5)]
    r = CLIENT.post("/predict", json={"customers": rows})
    assert r.status_code == 200 and r.json["count"] == 5
    assert all(0 <= p["churn_probability"] <= 1 for p in r.json["predictions"])


def test_invalid_input_returns_helpful_errors():
    bad = customer(0); bad["Contract"] = "Weekly"
    r = CLIENT.post("/predict", json=bad)
    assert r.status_code == 422 and any("Contract" in d for d in r.json["details"])
    r = CLIENT.post("/predict", json={"tenure": 5})
    assert r.status_code == 422 and "missing required columns" in r.json["details"][0]


def test_malformed_requests_are_rejected():
    assert CLIENT.post("/predict", data="not json", content_type="application/json").status_code == 400
    assert CLIENT.post("/predict", json=[]).status_code == 400
    assert CLIENT.post("/predict", json={"customers": [customer(0)] * 1001}).status_code == 413


def test_openapi_spec_lists_all_endpoints():
    r = CLIENT.get("/openapi.json")
    assert r.status_code == 200 and r.json["openapi"].startswith("3.")
    assert {"/health", "/model-info", "/metrics", "/predict", "/drift"} <= set(r.json["paths"])


def test_metrics_endpoint_counts_requests_and_predictions():
    c = create_app().test_client()
    c.get("/health"); c.post("/predict", json=customer(0))
    text = c.get("/metrics").get_data(as_text=True)
    assert 'churn_api_requests_total{path="/predict",status="200"} 1' in text
    assert "churn_api_predictions_total" in text


def test_api_key_is_enforced_when_configured():
    c = create_app(api_key="secret").test_client()
    assert c.get("/health").status_code == 200                       # health stays open
    assert c.post("/predict", json=customer(0)).status_code == 401
    assert c.post("/predict", json=customer(0), headers={"X-API-Key": "wrong"}).status_code == 401
    assert c.post("/predict", json=customer(0), headers={"X-API-Key": "secret"}).status_code == 200


def test_drift_endpoint_detects_shifted_batch_and_rejects_small_batch():
    rows = [customer(i) for i in range(200)]
    ok = CLIENT.post("/drift", json=rows)
    assert ok.status_code == 200 and ok.json["summary"]["alerts"] == 0
    shifted = [dict(r, MonthlyCharges=r["MonthlyCharges"] * 1.8, TotalCharges=r["TotalCharges"] * 1.8) for r in rows]
    bad = CLIENT.post("/drift", json=shifted)
    assert bad.status_code == 200 and bad.json["summary"]["alerts"] >= 1
    assert CLIENT.post("/drift", json=rows[:5]).status_code == 422
