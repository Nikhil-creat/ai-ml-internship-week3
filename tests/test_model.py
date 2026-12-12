"""Run with:  python -m pytest -q"""
import json, os, sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import predict

DF = pd.read_csv(os.path.join(ROOT, "customer_churn_cleaned.csv"))
META = json.load(open(os.path.join(ROOT, "models", "model_metadata.json")))


def _test_split():
    y = (DF["Churn"] == "Yes").astype(int)
    X = DF.drop(columns=["customerID", "Churn", "tenure_group"])
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=META["random_seed"])


def test_model_loads_and_outputs_valid_probabilities():
    model, _ = predict.load_model()
    _, X_test, _, _ = _test_split()
    p = model.predict_proba(X_test)[:, 1]
    assert p.shape == (len(X_test),) and ((p >= 0) & (p <= 1)).all()


def test_holdout_auc_matches_reported_value():
    model, _ = predict.load_model()
    _, X_test, _, y_test = _test_split()
    auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    assert auc > 0.75
    assert abs(auc - META["test_roc_auc"]) < 1e-3


def test_scoring_adds_probability_and_valid_tiers():
    res = predict.score(DF.head(50))
    assert {"churn_probability", "risk_tier"} <= set(res.columns)
    assert set(res["risk_tier"]) <= {"Low", "Medium", "High"}


def test_missing_columns_are_reported():
    try:
        predict.score(DF[["tenure"]])
    except ValueError as e:
        assert "missing required columns" in str(e)
    else:
        raise AssertionError("expected a ValueError")


def test_high_risk_customers_churn_more_than_low_risk():
    res = predict.score(DF)
    rate = res.groupby("risk_tier")["Churn"].apply(lambda s: (s == "Yes").mean())
    assert rate["High"] > rate["Low"]
