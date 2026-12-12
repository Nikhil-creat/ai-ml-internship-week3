"""Production-style predictor: verifies model integrity, validates input, scores, adds uncertainty and reason codes."""
import hashlib
import json
import os
import joblib
import numpy as np
import pandas as pd

from .features import add_engineered_features
from .schema import ValidationError, validate
from .uncertainty import set_labels
from .explain import reason_table

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Predictor:
    def __init__(self, root: str = ROOT, verify: bool = True):
        mdir = os.path.join(root, "models")
        self.path = os.path.join(mdir, "churn_model.joblib")
        with open(os.path.join(mdir, "model_metadata.json")) as f: self.meta = json.load(f)
        with open(os.path.join(mdir, "schema.json")) as f: self.schema = json.load(f)
        with open(os.path.join(mdir, "explainer.json")) as f: self.explainer = json.load(f)
        if verify and self.sha256() != self.meta["model_sha256"]:
            raise RuntimeError("model file does not match the checksum in model_metadata.json (file changed or corrupted)")
        self.model = joblib.load(self.path)

    def sha256(self) -> str:
        with open(self.path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()

    def prepare(self, df: pd.DataFrame):
        df = add_engineered_features(df)
        errors, warnings = validate(df, self.schema)
        if errors:
            raise ValidationError(errors)
        return df[self.meta["features"]], warnings

    def score(self, df: pd.DataFrame, explain: bool = True) -> pd.DataFrame:
        X, _ = self.prepare(df)
        p = self.model.predict_proba(X)[:, 1]
        t = self.meta["thresholds"]
        out = df.copy()
        out["churn_probability"] = p.round(4)
        out["risk_tier"] = np.select([p >= t["high_risk"], p >= t["medium_risk"]], ["High", "Medium"], "Low")
        out["confidence"] = set_labels(p, self.meta["conformal"]["qhat"])
        if explain:
            r = reason_table(self.model, self.explainer, X.reset_index(drop=True))
            out["raises_risk"], out["lowers_risk"] = r["raises_risk"].values, r["lowers_risk"].values
        return out
