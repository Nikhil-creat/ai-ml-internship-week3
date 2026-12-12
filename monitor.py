"""
Drift monitoring CLI.

    python monitor.py --new new_customers.csv [--reference customer_churn_cleaned.csv] [--output drift_report.json]

Compares a new batch with the training data (PSI and KS test per feature) and prints a status per feature.
Exit code 1 when at least one feature is in ALERT state, so it can be used in a scheduled job.
"""
import argparse
import json
import os
import sys
import pandas as pd

from churn_toolkit.features import add_engineered_features
from churn_toolkit.monitoring import drift_report, drift_summary

HERE = os.path.dirname(os.path.abspath(__file__))
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges", "num_services", "avg_monthly_spend"]
CATEGORICAL = ["Contract", "InternetService", "PaymentMethod", "TechSupport", "OnlineSecurity", "PaperlessBilling", "SeniorCitizen"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", required=True)
    ap.add_argument("--reference", default=os.path.join(HERE, "customer_churn_cleaned.csv"))
    ap.add_argument("--output", default="drift_report.json")
    a = ap.parse_args()
    ref, new = add_engineered_features(pd.read_csv(a.reference)), add_engineered_features(pd.read_csv(a.new))
    rep = drift_report(ref, new, NUMERIC, CATEGORICAL)
    summary = drift_summary(rep)
    print(rep.round(3).to_string(index=False)); print(); print(summary)
    with open(a.output, "w") as f:
        json.dump({"summary": summary, "features": rep.to_dict(orient="records")}, f, indent=1, default=str)
    sys.exit(1 if summary["alerts"] else 0)
