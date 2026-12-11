"""Load and clean the churn dataset."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "train.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"

TARGET = "Churn"
CATEGORICAL = ["Gender", "Subscription Type", "Contract Length"]
NUMERIC = [
    "Age", "Tenure", "Usage Frequency", "Support Calls",
    "Payment Delay", "Total Spend", "Last Interaction",
]
FEATURES = NUMERIC + CATEGORICAL


def load_split(path=DATA_PATH):
    """Return X_train, X_test, y_train, y_test (raw, unencoded features)."""
    df = pd.read_csv(path).dropna()
    df = df.drop(columns=["CustomerID"]).drop_duplicates()
    return train_test_split(
        df[FEATURES], df[TARGET].astype(int),
        test_size=0.2, random_state=42, stratify=df[TARGET],
    )
