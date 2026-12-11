"""Predict churn for one example customer."""
import joblib
import pandas as pd

from src.data import MODEL_PATH

EXAMPLE = {
    "Age": 30, "Tenure": 39, "Usage Frequency": 14, "Support Calls": 5,
    "Payment Delay": 18, "Total Spend": 932, "Last Interaction": 17,
    "Gender": "Female", "Subscription Type": "Standard",
    "Contract Length": "Annual",
}

if __name__ == "__main__":
    model = joblib.load(MODEL_PATH)
    churn = model.predict(pd.DataFrame([EXAMPLE]))[0]
    print("Likely to churn" if churn == 1 else "Likely to stay")
