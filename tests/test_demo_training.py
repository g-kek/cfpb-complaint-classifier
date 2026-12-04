import csv
from unittest.mock import Mock

import mlflow.sklearn
import pytest
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST

from training import bootstrap
from training.demo import sample_split, train_demo
from training.tracking import configure_tracking


def write_training_csv(path):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["text", "product"])
        writer.writeheader()
        for label, word in (
            ("Mortgage", "mortgage escrow"),
            ("Debt", "debt collector"),
        ):
            for index in range(100):
                writer.writerow({"text": f"{word} complaint {index}", "product": label})


def test_demo_sampling_is_bounded_reproducible_balanced_and_disjoint(tmp_path):
    path = tmp_path / "train.csv"
    write_training_csv(path)
    split = sample_split(path, limit=40, max_chars=100)
    assert split == sample_split(path, limit=40, max_chars=100)
    train_text, train_labels, test_text, test_labels = split
    assert len(train_text) + len(test_text) == 40
    assert train_labels.count("Debt") == train_labels.count("Mortgage") == 16
    assert test_labels.count("Debt") == test_labels.count("Mortgage") == 4
    assert set(train_text).isdisjoint(test_text)
    assert all(
        len(text) <= 8 for part in sample_split(path, 40, 8)[::2] for text in part
    )
    with pytest.raises(ValueError, match="sample limit"):
        sample_split(path, 3, 100)


def test_demo_training_registers_real_model_and_alias(tmp_path, monkeypatch):
    write_training_csv(tmp_path / "train.csv")
    monkeypatch.setenv("DEMO_TRAIN_MAX_SAMPLES", "40")
    monkeypatch.setenv("DEMO_TRAIN_MAX_FEATURES", "30")
    configure_tracking(f"sqlite:///{tmp_path / 'mlflow.db'}", "test-demo")
    version = train_demo(tmp_path, "demo-classifier", "champion")
    client = MlflowClient()
    assert (
        client.get_model_version_by_alias("demo-classifier", "champion").version
        == version
    )
    model = mlflow.sklearn.load_model("models:/demo-classifier@champion")
    assert model.predict(["debt collector complaint"]).tolist() == ["Debt"]
    assert model.named_steps["tfidf"].max_features == 30
    versions = client.search_model_versions("name='demo-classifier'")
    assert len(versions) == 1
    run = client.get_run(versions[0].run_id)
    assert run.data.params["train_rows"] == "32"
    assert run.data.metrics["holdout_accuracy"] > 0.5


def test_demo_bootstrap_selects_small_training_without_eda(monkeypatch):
    registry = Mock()
    registry.get_registered_model.side_effect = MlflowException(
        "missing", RESOURCE_DOES_NOT_EXIST
    )
    monkeypatch.setattr(bootstrap, "MlflowClient", lambda: registry)
    monkeypatch.setenv("BOOTSTRAP_TRAINING_MODE", "demo")
    monkeypatch.setattr(bootstrap, "configure_tracking", Mock())
    small_train = Mock()
    full_train = Mock()
    monkeypatch.setattr("training.demo.train_demo", small_train)
    monkeypatch.setattr("training.train.train_models", full_train)
    bootstrap.main()
    small_train.assert_called_once()
    full_train.assert_not_called()
