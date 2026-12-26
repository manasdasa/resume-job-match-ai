"""Train three role classifiers and track every run in local MLflow.

Usage:
    python ml/train.py
"""

import json
import sys
from pathlib import Path

import joblib
import mlflow
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.data import (
    EMBEDDINGS_PATH,
    JOBS_CSV_PATH,
    SEED,
    add_title_labels,
    drop_other_and_conflicts,
    load_jobs_and_embeddings,
    split_by_description,
    verify_alignment,
)
from ml.labels import TRAINING_LABELS
from ml.metrics import format_confusion_matrix, score_predictions
from ml.models import MajorityClassifier, TorchClassifier, train_logistic_regression


ARTIFACT_DIR = Path("ml/artifacts")
MLFLOW_DIR = Path("mlruns")
EXPERIMENT_NAME = "job-role-classifiers"


def predict_with(model, X):
    return model.predict(X)


def log_metrics(prefix, scores):
    mlflow.log_metric(f"{prefix}_accuracy", scores["accuracy"])
    mlflow.log_metric(f"{prefix}_macro_f1", scores["macro_f1"])


def save_best_model(name, model, class_names):
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    metadata = {
        "model_name": name,
        "class_names": list(class_names),
        "embedding_model": "all-MiniLM-L6-v2",
    }
    (ARTIFACT_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2))

    if name == "pytorch":
        torch.save(
            {
                "state_dict": model.model.state_dict(),
                "class_names": list(class_names),
                "input_dim": 384,
            },
            ARTIFACT_DIR / "pytorch_model.pt",
        )
        leftover = ARTIFACT_DIR / "sklearn_model.joblib"
        if leftover.exists():
            leftover.unlink()
    else:
        joblib.dump(model, ARTIFACT_DIR / "sklearn_model.joblib")
        leftover = ARTIFACT_DIR / "pytorch_model.pt"
        if leftover.exists():
            leftover.unlink()


def main():
    jobs, embeddings = load_jobs_and_embeddings(JOBS_CSV_PATH, EMBEDDINGS_PATH)
    alignment = verify_alignment(jobs, embeddings)
    print("Alignment check passed:")
    for key, value in alignment.items():
        print(f"  {key}: {value}")

    labeled = add_title_labels(jobs)
    trainable, drop_info = drop_other_and_conflicts(labeled)
    print("Training rows:")
    for key, value in drop_info.items():
        print(f"  {key}: {value}")

    splits = split_by_description(trainable, embeddings, seed=SEED)
    print(
        "Split sizes:",
        f"train={len(splits['train']['y'])}",
        f"val={len(splits['val']['y'])}",
        f"test={len(splits['test']['y'])}",
    )

    class_names = [name for name in TRAINING_LABELS if name in set(splits["train"]["y"])]
    mlflow.set_tracking_uri(MLFLOW_DIR.resolve().as_uri())
    mlflow.set_experiment(EXPERIMENT_NAME)

    candidates = {}

    with mlflow.start_run(run_name="majority_baseline"):
        mlflow.log_params({"model": "majority", "seed": SEED, "split": "70/15/15"})
        model = MajorityClassifier().fit(splits["train"]["X"], splits["train"]["y"])
        val_pred = predict_with(model, splits["val"]["X"])
        val_scores = score_predictions(splits["val"]["y"], val_pred, class_names)
        log_metrics("val", val_scores)
        mlflow.log_text(
            format_confusion_matrix(val_scores["confusion_matrix"], class_names),
            "val_confusion_matrix.txt",
        )
        candidates["majority"] = {"model": model, "val": val_scores}
        print("\nmajority validation accuracy", val_scores["accuracy"], "macro F1", val_scores["macro_f1"])
        print(format_confusion_matrix(val_scores["confusion_matrix"], class_names))

    with mlflow.start_run(run_name="logistic_regression"):
        mlflow.log_params({"model": "logistic_regression", "seed": SEED, "split": "70/15/15"})
        model = train_logistic_regression(splits["train"]["X"], splits["train"]["y"], seed=SEED)
        val_pred = predict_with(model, splits["val"]["X"])
        val_scores = score_predictions(splits["val"]["y"], val_pred, class_names)
        log_metrics("val", val_scores)
        mlflow.log_text(
            format_confusion_matrix(val_scores["confusion_matrix"], class_names),
            "val_confusion_matrix.txt",
        )
        candidates["logistic_regression"] = {"model": model, "val": val_scores}
        print("\nlogistic_regression validation accuracy", val_scores["accuracy"], "macro F1", val_scores["macro_f1"])
        print(format_confusion_matrix(val_scores["confusion_matrix"], class_names))

    with mlflow.start_run(run_name="pytorch_tiny_net"):
        mlflow.log_params(
            {
                "model": "pytorch",
                "seed": SEED,
                "split": "70/15/15",
                "epochs": 20,
                "hidden_size": 64,
            }
        )
        model = TorchClassifier(class_names, seed=SEED).fit(splits["train"]["X"], splits["train"]["y"])
        val_pred = predict_with(model, splits["val"]["X"])
        val_scores = score_predictions(splits["val"]["y"], val_pred, class_names)
        log_metrics("val", val_scores)
        mlflow.log_text(
            format_confusion_matrix(val_scores["confusion_matrix"], class_names),
            "val_confusion_matrix.txt",
        )
        candidates["pytorch"] = {"model": model, "val": val_scores}
        print("\npytorch validation accuracy", val_scores["accuracy"], "macro F1", val_scores["macro_f1"])
        print(format_confusion_matrix(val_scores["confusion_matrix"], class_names))

    # Choose on validation macro F1. If tied, keep the simpler model.
    order = ["majority", "logistic_regression", "pytorch"]
    best_name = max(order, key=lambda name: (candidates[name]["val"]["macro_f1"], -order.index(name)))
    print(f"\nBest model on validation macro F1: {best_name}")

    best = candidates[best_name]["model"]
    test_pred = predict_with(best, splits["test"]["X"])
    test_scores = score_predictions(splits["test"]["y"], test_pred, class_names)

    with mlflow.start_run(run_name=f"final_test_{best_name}"):
        mlflow.log_params({"model": best_name, "seed": SEED, "evaluated_split": "test"})
        log_metrics("test", test_scores)
        mlflow.log_text(
            format_confusion_matrix(test_scores["confusion_matrix"], class_names),
            "test_confusion_matrix.txt",
        )

    save_best_model(best_name, best, class_names)

    print("\nTest set used once, on the chosen model only:")
    print("  accuracy", test_scores["accuracy"])
    print("  macro F1", test_scores["macro_f1"])
    print(format_confusion_matrix(test_scores["confusion_matrix"], class_names))
    print(f"\nSaved the chosen model under {ARTIFACT_DIR}")
    print(f"MLflow runs are in {MLFLOW_DIR}")

    results = {
        "alignment": alignment,
        "drop_info": drop_info,
        "split_sizes": {
            "train": int(len(splits["train"]["y"])),
            "val": int(len(splits["val"]["y"])),
            "test": int(len(splits["test"]["y"])),
        },
        "validation": {
            name: {
                "accuracy": candidates[name]["val"]["accuracy"],
                "macro_f1": candidates[name]["val"]["macro_f1"],
                "confusion_matrix": candidates[name]["val"]["confusion_matrix"],
            }
            for name in order
        },
        "best_model": best_name,
        "test": test_scores,
        "class_names": class_names,
    }
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    (ARTIFACT_DIR / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
