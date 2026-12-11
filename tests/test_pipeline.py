"""End-to-end smoke test on generated data (no dataset download needed)."""
import joblib
import numpy as np
import pandas as pd

from src.data import CATEGORICAL, NUMERIC
from src.train import train


def make_data(rows=200):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({c: rng.integers(1, 50, rows) for c in NUMERIC})
    for column in CATEGORICAL:
        df[column] = rng.choice(["a", "b"], rows)
    df["CustomerID"] = range(rows)
    df["Churn"] = (df["Support Calls"] > 25).astype(int)
    return df


def test_train_saves_usable_model(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/m.db")
    monkeypatch.chdir(tmp_path)
    data, model_path = tmp_path / "train.csv", tmp_path / "model.joblib"
    make_data().to_csv(data, index=False)

    metrics = train(data, model_path)

    assert metrics["accuracy"] > 0.8
    sample = make_data(3).drop(columns=["CustomerID", "Churn"])
    assert len(joblib.load(model_path).predict(sample)) == 3
