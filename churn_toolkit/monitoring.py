"""Data drift monitoring: Population Stability Index (PSI) and the Kolmogorov-Smirnov test.

PSI rule of thumb: < 0.10 stable, 0.10 to 0.25 moderate shift (watch), > 0.25 major shift (investigate / retrain).
"""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

WARN, ALERT = 0.10, 0.25
EPS = 1e-4


def psi_numeric(ref, cur, bins: int = 10) -> float:
    ref, cur = np.asarray(ref, dtype=float), np.asarray(cur, dtype=float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(ref, edges)[0] / len(ref) + EPS
    a = np.histogram(cur, edges)[0] / len(cur) + EPS
    return float(np.sum((a - e) * np.log(a / e)))


def psi_categorical(ref, cur) -> float:
    cats = sorted(set(pd.Series(ref).astype(str)) | set(pd.Series(cur).astype(str)))
    e = pd.Series(ref).astype(str).value_counts(normalize=True).reindex(cats, fill_value=0).values + EPS
    a = pd.Series(cur).astype(str).value_counts(normalize=True).reindex(cats, fill_value=0).values + EPS
    return float(np.sum((a - e) * np.log(a / e)))


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, numeric, categorical) -> pd.DataFrame:
    rows = []
    for c in numeric:
        p = psi_numeric(reference[c], current[c])
        rows.append({"feature": c, "type": "numeric", "psi": p, "ks_p_value": float(ks_2samp(reference[c], current[c]).pvalue)})
    for c in categorical:
        rows.append({"feature": c, "type": "categorical", "psi": psi_categorical(reference[c], current[c]), "ks_p_value": np.nan})
    rep = pd.DataFrame(rows)
    rep["status"] = np.select([rep.psi >= ALERT, rep.psi >= WARN], ["ALERT", "WARN"], "OK")
    return rep.sort_values("psi", ascending=False).reset_index(drop=True)


def drift_summary(report: pd.DataFrame) -> dict:
    alerts, warns = int((report.status == "ALERT").sum()), int((report.status == "WARN").sum())
    action = "Investigate the alerts and consider retraining" if alerts else ("Keep watching the warned features" if warns else "No action needed")
    return {"alerts": alerts, "warnings": warns, "max_psi": round(float(report.psi.max()), 3), "recommended_action": action}
