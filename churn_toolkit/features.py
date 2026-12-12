import numpy as np
import pandas as pd

ADDONS = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
BASE_FOR_ENGINEERING = ADDONS + ["tenure", "TotalCharges", "MonthlyCharges", "PaymentMethod"]


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create num_services, avg_monthly_spend and is_autopay when the caller supplies only raw Telco fields."""
    out = df.copy()
    if not all(c in out.columns for c in BASE_FOR_ENGINEERING):
        return out  # validation will report what is missing
    if "num_services" not in out:
        out["num_services"] = (out[ADDONS] == "Yes").sum(axis=1)
    if "avg_monthly_spend" not in out:
        safe = out["tenure"].replace(0, np.nan)
        out["avg_monthly_spend"] = np.where(out["tenure"] > 0, out["TotalCharges"] / safe, out["MonthlyCharges"]).round(2)
    if "is_autopay" not in out:
        out["is_autopay"] = np.where(out["PaymentMethod"].astype(str).str.contains("automatic"), "Yes", "No")
    return out
