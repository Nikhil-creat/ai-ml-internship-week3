"""
Churn prediction system (Week 3).

    python predict.py --demo                                   # score 5 sample customers with reasons
    python predict.py --input customers.csv --output scored.csv

Input: a CSV in the format of customer_churn_cleaned.csv. The engineered columns (num_services, avg_monthly_spend,
is_autopay) are created automatically when only the raw Telco fields are given. Input is validated first.

Output adds: churn_probability, risk_tier (Low / Medium / High), confidence (Stay / Churn / Uncertain from conformal
prediction) and the main reasons that raise or lower the risk.
"""
import argparse
import os
import pandas as pd

from churn_toolkit.predictor import Predictor
from churn_toolkit.schema import ValidationError

HERE = os.path.dirname(os.path.abspath(__file__))


def load_model():
    p = Predictor(HERE)
    return p.model, p.meta


def score(df: pd.DataFrame, explain: bool = True) -> pd.DataFrame:
    return Predictor(HERE).score(df, explain=explain)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Score customers for churn risk")
    ap.add_argument("--input"); ap.add_argument("--output", default="scored_customers.csv"); ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    try:
        if a.demo:
            data = pd.read_csv(os.path.join(HERE, "customer_churn_cleaned.csv")).sample(5, random_state=7)
            res = score(data)
            pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 60)
            print(res[["customerID", "Contract", "tenure", "churn_probability", "risk_tier", "confidence", "raises_risk"]].to_string(index=False))
        elif a.input:
            res = score(pd.read_csv(a.input))
            res.to_csv(a.output, index=False)
            print(f"Scored {len(res)} customers -> {a.output}")
            print(res["risk_tier"].value_counts().to_string())
        else:
            ap.print_help()
    except ValidationError as e:
        raise SystemExit("Input validation failed:\n- " + "\n- ".join(e.errors))
