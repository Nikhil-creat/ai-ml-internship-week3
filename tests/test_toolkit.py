"""Tests for validation, uncertainty, explanations, monitoring and model integrity."""
import json, os, sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from churn_toolkit.predictor import Predictor
from churn_toolkit.schema import validate, ValidationError
from churn_toolkit.uncertainty import conformal_threshold, prediction_sets
from churn_toolkit.explain import group_contributions, explanation_fidelity
from churn_toolkit.monitoring import psi_numeric, psi_categorical, drift_report, drift_summary
from churn_toolkit.features import add_engineered_features

DF = pd.read_csv(os.path.join(ROOT, "customer_churn_cleaned.csv"))
P = Predictor()
FEATURES = P.meta["features"]


def test_model_checksum_matches_metadata():
    assert P.sha256() == P.meta["model_sha256"]


def test_tampered_model_is_rejected(tmp_path):
    import shutil
    shutil.copytree(os.path.join(ROOT, "models"), tmp_path / "models")
    with open(tmp_path / "models" / "churn_model.joblib", "ab") as f:
        f.write(b"tamper")
    try:
        Predictor(str(tmp_path))
    except RuntimeError:
        return
    raise AssertionError("a tampered model file must be rejected")


def test_validation_accepts_training_data_and_flags_problems():
    X = DF[FEATURES]
    errors, _ = validate(X, P.schema)
    assert errors == []
    bad = X.head(3).copy(); bad["Contract"] = "Weekly"; bad["tenure"] = "abc"
    errors, _ = validate(bad, P.schema)
    assert any("Contract" in e for e in errors) and any("tenure" in e for e in errors)


def test_engineered_features_are_created_from_raw_fields():
    raw = DF.drop(columns=["num_services", "avg_monthly_spend", "is_autopay", "tenure_group", "customerID", "Churn"]).head(20)
    full = add_engineered_features(raw)
    assert np.allclose(full["num_services"], DF["num_services"].head(20))
    assert np.allclose(full["avg_monthly_spend"], DF["avg_monthly_spend"].head(20), atol=0.02)
    assert (full["is_autopay"] == DF["is_autopay"].head(20)).all()


def test_conformal_coverage_is_close_to_target():
    rng = np.random.default_rng(0)
    p = rng.beta(2, 5, 6000); y = (rng.random(6000) < p).astype(int)
    q = conformal_threshold(p[:3000], y[:3000], 0.1)
    in_stay, in_churn = prediction_sets(p[3000:], q)
    cov = np.where(y[3000:] == 1, in_churn, in_stay).mean()
    assert 0.86 <= cov <= 0.94


def test_reason_codes_follow_the_final_model():
    X = DF[FEATURES].sample(400, random_state=3)
    assert explanation_fidelity(P.model, P.explainer, X) > 0.95
    G = group_contributions(P.model, P.explainer, X)
    assert set(G.columns) <= set(FEATURES) and len(G) == 400


def test_psi_is_zero_for_same_data_and_large_for_shifted_data():
    a = np.random.default_rng(1).normal(0, 1, 5000)
    assert psi_numeric(a, a) < 0.01
    assert psi_numeric(a, a + 2) > 0.25
    assert psi_categorical(["a"] * 90 + ["b"] * 10, ["a"] * 40 + ["b"] * 60) > 0.25


def test_drift_report_raises_alert_on_shifted_batch():
    ref = DF.copy(); cur = DF.sample(1000, random_state=1).copy()
    cur["MonthlyCharges"] *= 1.6
    rep = drift_report(ref, cur, ["tenure", "MonthlyCharges"], ["Contract"])
    assert rep.set_index("feature").loc["MonthlyCharges", "status"] == "ALERT"
    assert drift_summary(rep)["alerts"] >= 1


def test_scoring_output_columns_and_confidence_labels():
    res = P.score(DF.head(60))
    assert {"churn_probability", "risk_tier", "confidence", "raises_risk", "lowers_risk"} <= set(res.columns)
    assert set(res["confidence"]) <= {"Stay", "Churn", "Uncertain", "Unusual"}
