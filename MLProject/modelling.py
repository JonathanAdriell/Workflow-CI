from __future__ import annotations

import argparse
import os
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline

RANDOM_STATE = 42


def load_data(data_dir: Path):
    train_df = pd.read_csv(data_dir / "train.csv")
    test_df = pd.read_csv(data_dir / "test.csv")
    return (
        train_df["clean_text"],
        train_df["label"],
        test_df["clean_text"],
        test_df["label"],
    )


def build_model() -> Pipeline:
    features = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(max_features=15000, ngram_range=(1, 2), min_df=2),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    max_features=8000,
                    min_df=2,
                ),
            ),
        ]
    )
    classifier = LogisticRegression(C=1.0, max_iter=2000, random_state=RANDOM_STATE)
    return Pipeline([("features", features), ("classifier", classifier)])


def train(data_dir: Path, experiment_name: str) -> None:
    in_project_run = os.environ.get("MLFLOW_RUN_ID") is not None

    if not in_project_run:
        tracking_uri = Path(__file__).resolve().parent.parent / "mlruns"
        tracking_uri.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(tracking_uri.as_uri())
        mlflow.set_experiment(experiment_name)

    mlflow.sklearn.autolog(log_models=True)

    x_train, y_train, x_test, y_test = load_data(data_dir)
    model = build_model()

    def fit_and_log() -> None:
        model.fit(x_train, y_train)
        y_pred = model.predict(x_test)
        mlflow.log_metric("ci_test_accuracy", accuracy_score(y_test, y_pred))
        mlflow.log_metric("ci_test_f1", f1_score(y_test, y_pred))

    if not in_project_run and mlflow.active_run() is None:
        with mlflow.start_run(run_name="ci_retrain"):
            fit_and_log()
    else:
        fit_and_log()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--experiment-name", default="sentiment_ci")
    args = parser.parse_args()
    train(args.data_dir, args.experiment_name)


if __name__ == "__main__":
    main()
