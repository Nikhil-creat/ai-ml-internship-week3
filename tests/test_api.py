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
