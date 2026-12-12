"""Per-customer reason codes from the linear model inside the final pipeline.

For a linear (logistic) model the log-odds are a sum of feature contributions. Each contribution is coef * (x - average x),
so it says how much a feature pushes this customer above or below an average customer. Contributions of one-hot columns are
added back to their original column (for example Contract). If the final model is not linear this module reports that.
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def _linear_parts(model):
    est = model.calibrated_classifiers_[0].estimator if hasattr(model, "calibrated_classifiers_") else model
    prep, lr = est.named_steps["prep"], est.named_steps["model"]
    if not hasattr(lr, "coef_"):
        raise TypeError("reason codes need a linear final model")
    return prep, lr


def _match(name: str, columns):
    raw = name.split("__", 1)[-1]
    hits = [c for c in columns if raw == c or raw.startswith(c + "_")]
    return max(hits, key=len)


def build_explainer(model, X_train: pd.DataFrame) -> dict:
    prep, lr = _linear_parts(model)
    names = prep.get_feature_names_out().tolist()
    return {"columns": X_train.columns.tolist(), "feature_names": names,
            "group": [_match(n, X_train.columns) for n in names],
            "ref_mean": prep.transform(X_train).mean(axis=0).tolist()}


def group_contributions(model, explainer: dict, X: pd.DataFrame) -> pd.DataFrame:
    prep, lr = _linear_parts(model)
    Xt = prep.transform(X[explainer["columns"]])
    contrib = (Xt - np.asarray(explainer["ref_mean"])) * lr.coef_[0]
    groups = pd.Series(explainer["group"])
    out = pd.DataFrame({g: contrib[:, np.where(groups == g)[0]].sum(axis=1) for g in groups.unique()}, index=X.index)
    return out


def reason_table(model, explainer: dict, X: pd.DataFrame, top_k: int = 3) -> pd.DataFrame:
    G = group_contributions(model, explainer, X)
    rows = []
    for idx in X.index:
        c = G.loc[idx].sort_values(ascending=False)
        up = [f"{k} = {_fmt(X.loc[idx, k])}" for k, v in c.items() if v > 0.05][:top_k]
        down = [f"{k} = {_fmt(X.loc[idx, k])}" for k, v in c[::-1].items() if v < -0.05][:top_k]
        rows.append({"raises_risk": "; ".join(up) or "none", "lowers_risk": "; ".join(down) or "none"})
    return pd.DataFrame(rows, index=X.index)


def explanation_fidelity(model, explainer: dict, X: pd.DataFrame) -> float:
    """Spearman rank agreement between the linear explanation score and the final model's probability."""
    prep, lr = _linear_parts(model)
    z = prep.transform(X[explainer["columns"]]) @ lr.coef_[0] + lr.intercept_[0]
    return float(spearmanr(z, model.predict_proba(X[explainer["columns"]])[:, 1])[0])


def _fmt(v):
    return f"{v:.1f}" if isinstance(v, (float, np.floating)) else str(v)
