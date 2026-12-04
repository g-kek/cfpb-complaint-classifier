"""Small, bounded-memory training run for the observability demonstration."""

import csv
import logging
import os
import random
from collections import Counter
from importlib.metadata import version as package_version
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from training.data import file_digest

logger = logging.getLogger(__name__)


def sample_split(path: Path, limit: int, max_chars: int, seed: int = 42):
    """Two CSV passes; retain only a capped reservoir per class, then hold out 20%."""
    if limit < 4 or max_chars < 1:
        raise ValueError("Demo sample limit must be >= 4 and max_chars must be > 0")
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not {"text", "product"}.issubset(reader.fieldnames or []):
            raise ValueError("Training CSV must contain text and product columns")
        counts = Counter(row["product"] for row in reader)
    if len(counts) < 2 or min(counts.values()) < 2:
        raise ValueError("Demo training requires at least two rows per class")
    quota = limit // len(counts)
    if quota < 2:
        raise ValueError("Increase DEMO_TRAIN_MAX_SAMPLES to retain every class")
    rng = random.Random(seed)  # noqa: S311 - reproducible sampling, not security
    samples = {label: [] for label in counts}
    seen = Counter()
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            label = row["product"]
            text = row["text"][:max_chars]
            seen[label] += 1
            reservoir = samples[label]
            if len(reservoir) < quota:
                reservoir.append(text)
            else:
                index = rng.randrange(seen[label])
                if index < quota:
                    reservoir[index] = text
    train_text, train_labels, test_text, test_labels = [], [], [], []
    for label in sorted(samples):
        rows = samples[label]
        rng.shuffle(rows)
        holdout = max(1, len(rows) // 5)
        test_text.extend(rows[:holdout])
        test_labels.extend([label] * holdout)
        train_text.extend(rows[holdout:])
        train_labels.extend([label] * (len(rows) - holdout))
    return train_text, train_labels, test_text, test_labels


def train_demo(directory: Path, model_name: str, alias: str):
    path = directory / "train.csv"
    if not path.is_file():
        from training.prepare import main as prepare_data

        prepare_data()
    limit = int(os.getenv("DEMO_TRAIN_MAX_SAMPLES", "1200"))
    features = int(os.getenv("DEMO_TRAIN_MAX_FEATURES", "3000"))
    max_chars = int(os.getenv("DEMO_TRAIN_MAX_TEXT_CHARS", "2000"))
    train_text, train_labels, test_text, test_labels = sample_split(
        path, limit, max_chars
    )
    model = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=features, ngram_range=(1, 1), dtype=np.float32
                ),
            ),
            ("classifier", MultinomialNB(alpha=0.5)),
        ]
    )
    client = MlflowClient()
    with mlflow.start_run(run_name="observability-demo"):
        mlflow.set_tags(
            {"training.mode": "demo", "dataset.train_sha256": file_digest(path)}
        )
        mlflow.log_params(
            {
                "classifier": "MultinomialNB",
                "max_features": features,
                "max_text_chars": max_chars,
                "sample_limit": limit,
                "seed": 42,
                "train_rows": len(train_text),
                "holdout_rows": len(test_text),
                "classes": len(set(train_labels)),
                "sampling": "balanced_reservoir_per_class",
            }
        )
        logger.info("Training demo model on %d rows", len(train_text))
        model.fit(train_text, train_labels)
        predicted = model.predict(test_text)
        mlflow.log_metrics(
            {
                "holdout_accuracy": accuracy_score(test_labels, predicted),
                "holdout_macro_f1": f1_score(
                    test_labels, predicted, average="macro", zero_division=0
                ),
            }
        )
        example = np.asarray(train_text[:2])
        logged = mlflow.sklearn.log_model(
            model,
            name="model",
            signature=infer_signature(example, model.predict(example)),
            input_example=example,
            pip_requirements=[
                f"{package}=={package_version(package)}"
                for package in (
                    "mlflow",
                    "scikit-learn",
                    "numpy",
                    "scipy",
                    "cloudpickle",
                )
            ],
        )
        registered = mlflow.register_model(logged.model_uri, model_name)
        client.set_model_version_tag(
            model_name, registered.version, "training.mode", "demo"
        )
        client.set_registered_model_alias(model_name, alias, registered.version)
    logger.info(
        "Demo model registered: %s@%s version %s", model_name, alias, registered.version
    )
    return registered.version
