"""Input data contract: which columns are required, allowed categories and plausible numeric ranges."""
import numpy as np
import pandas as pd


class ValidationError(ValueError):
    def __init__(self, errors):
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


def build_schema(X: pd.DataFrame) -> dict:
    num = X.select_dtypes(include="number").columns
    cat = X.columns.difference(num)
    return {"features": X.columns.tolist(),
            "numeric": {c: [float(X[c].min()), float(X[c].max())] for c in num},
            "categorical": {c: sorted(map(str, X[c].dropna().unique())) for c in cat}}


def validate(df: pd.DataFrame, schema: dict, margin: float = 0.25):
    """Return (errors, warnings). Errors block scoring; warnings flag values far outside the training range."""
    errors, warnings = [], []
    missing = [c for c in schema["features"] if c not in df.columns]
    if missing:
        return [f"Input is missing required columns: {missing}"], warnings
    for c, (lo, hi) in schema["numeric"].items():
        col = pd.to_numeric(df[c], errors="coerce")
        bad = int(col.isna().sum())
        if bad:
            errors.append(f"column '{c}' has {bad} non-numeric or empty value(s)")
            continue
        span = max(hi - lo, 1e-9)
        out = int(((col < lo - margin * span) | (col > hi + margin * span)).sum())
        if out:
            warnings.append(f"column '{c}' has {out} value(s) far outside the training range [{lo:g}, {hi:g}]")
    for c, allowed in schema["categorical"].items():
        vals = df[c].astype("string")
        unknown = sorted(set(vals.dropna()) - set(allowed))
        if vals.isna().any():
            errors.append(f"column '{c}' has empty value(s)")
        if unknown:
            errors.append(f"column '{c}' has unknown value(s) {unknown[:3]}; allowed: {allowed}")
    return errors, warnings
