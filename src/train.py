"""Train a Random Forest churn model and track it with MLflow.

Usage:
    python -m src.train          # baseline
    python -m src.train --tune   # grid search
"""
import argparse
import os

import joblib
import mlflow
import mlflow.sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

from src.data import (CATEGORICAL, DATA_PATH, MODEL_PATH, NUMERIC, ROOT,
                      load_split)

PARAM_GRID = {
    "model__n_estimators": [50, 100],
    "model__max_depth": [10, 20, None],
    "model__min_samples_split": [2, 5],
}


def build_pipeline():
    preprocess = ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC),
        ("categorical",
         OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
         CATEGORICAL),
    ])
    return Pipeline([
        ("preprocess", preprocess),
        ("model", RandomForestClassifier(random_state=42, n_jobs=-1)),
    ])


def train(data_path=DATA_PATH, model_path=MODEL_PATH, tune=False):
    X_train, X_test, y_train, y_test = load_split(data_path)

    mlflow.set_tracking_uri(
        os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}"))
    mlflow.set_experiment("customer-churn")

    with mlflow.start_run(run_name="tuning" if tune else "baseline"):
        model = build_pipeline()
        if tune:
            search = GridSearchCV(model, PARAM_GRID, cv=3, scoring="accuracy")
            search.fit(X_train, y_train)
            model = search.best_estimator_
            mlflow.log_params(search.best_params_)
        else:
            model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "f1_score": f1_score(y_test, y_pred),
        }
        mlflow.log_metrics(metrics)

        figure = ConfusionMatrixDisplay.from_predictions(
            y_test, y_pred, cmap="Blues", values_format="d").figure_
        mlflow.log_figure(figure, "confusion_matrix.png")

        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, model_path)
        mlflow.log_artifact(str(model_path), "model")

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tune", action="store_true")
    for name, value in train(tune=parser.parse_args().tune).items():
        print(f"{name}: {value:.4f}")
