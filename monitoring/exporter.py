"""Expose model metrics to Prometheus.

Replays held-out customers through the model to simulate live traffic.
"""
import time

import joblib
from prometheus_client import Counter, Gauge, start_http_server
from sklearn.metrics import accuracy_score

from src.data import MODEL_PATH, load_split

PREDICTIONS = Counter("customer_churn_predictions_total", "Predictions served")
ACCURACY = Gauge("customer_churn_model_accuracy", "Accuracy on the test split")

if __name__ == "__main__":
    model = joblib.load(MODEL_PATH)
    _, X_test, _, y_test = load_split()
    ACCURACY.set(accuracy_score(y_test, model.predict(X_test)))

    start_http_server(8000)
    print("Metrics at http://localhost:8000/metrics")

    while True:
        for start in range(0, len(X_test), 5):
            batch = X_test.iloc[start:start + 5]
            model.predict(batch)
            PREDICTIONS.inc(len(batch))
            time.sleep(5)
