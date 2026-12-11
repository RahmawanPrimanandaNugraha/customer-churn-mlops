# Customer Churn Prediction with MLOps

Predicts which customers are likely to cancel their subscription, with
experiment tracking (MLflow), metrics monitoring (Prometheus) and CI
(GitHub Actions). A learning project by Rahmawan Primananda Nugraha.

## Structure

    src/data.py             load, clean, split
    src/train.py            preprocessing + Random Forest pipeline, MLflow
    src/predict.py          predict one example customer
    monitoring/             Prometheus exporter and config
    tests/                  end-to-end smoke test on generated data

## Run

Requires Python 3.12+.

    pip install -r requirements.txt
    # put train.csv in data/ (see Dataset)
    python -m src.train            # baseline
    python -m src.train --tune     # grid search (a few minutes)
    python -m src.predict
    mlflow ui --backend-store-uri sqlite:///mlflow.db

Monitoring:

    python -m monitoring.exporter
    prometheus --config.file=monitoring/prometheus.yml

Grafana can then use Prometheus as a data source.

## Dataset

[Customer Churn Dataset](https://www.kaggle.com/datasets/muhammadshahidazeem/customer-churn-dataset)
from Kaggle, using its training file (440,833 rows, not included here).
Download it and save it as `data/train.csv`.

10 features such as age, tenure, support calls, payment delay and total spend.

## Results (20% hold-out of train.csv)

| Model | Accuracy | F1 |
|---|---|---|
| Random Forest, default | 99.98% | 99.98% |
| Random Forest, grid search | 99.97% | 99.98% |

## Screenshots

From the first version of this project, which used different experiment names
and simulated the prediction count with random numbers.

MLflow experiment tracking:

![MLflow experiment](docs/images/mlflow_experiment.png)

Prediction counter in Grafana:

![Grafana prediction counter](docs/images/grafana_predictions.png)

## Limitations

- Scores this high suggest the data is synthetic or rule-based: for example,
  every customer on a monthly contract churned. Do not expect this on real data.
- The model has not been evaluated on a separate dataset.
- The exporter replays hold-out rows to simulate traffic. Its accuracy gauge is
  computed once at startup; it is not live production monitoring.
