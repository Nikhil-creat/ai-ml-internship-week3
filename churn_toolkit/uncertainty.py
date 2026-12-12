"""Split conformal prediction for binary classification.

Calibration scores come from out-of-fold predictions on the training data: score = 1 - probability of the true class.
For a new customer a class is kept in the prediction set when 1 - P(class) <= q. Under exchangeability the set contains
the true class with probability >= 1 - alpha. A set with both classes means 'uncertain'.
"""
import numpy as np


def conformal_threshold(p_oof, y, alpha: float) -> float:
    p, y = np.asarray(p_oof, dtype=float), np.asarray(y)
    scores = np.where(y == 1, 1 - p, p)
    n = len(scores)
    k = min(int(np.ceil((n + 1) * (1 - alpha))), n)
    return float(np.sort(scores)[k - 1])


def prediction_sets(p_churn, qhat: float):
    p = np.asarray(p_churn, dtype=float)
    return (p <= qhat), ((1 - p) <= qhat)          # (stay in set, churn in set)


def set_labels(p_churn, qhat: float):
    in_stay, in_churn = prediction_sets(p_churn, qhat)
    return np.select([in_stay & in_churn, in_churn, in_stay], ["Uncertain", "Churn", "Stay"], "Unusual")
