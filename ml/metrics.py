"""Accuracy, macro F1, and a confusion matrix."""

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def score_predictions(y_true, y_pred, class_names):
    matrix = confusion_matrix(y_true, y_pred, labels=class_names)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=class_names, average="macro", zero_division=0)),
        "confusion_matrix": matrix.tolist(),
        "class_names": list(class_names),
    }


def format_confusion_matrix(matrix, class_names):
    header = "true\\pred".ljust(18) + "".join(name[:12].rjust(13) for name in class_names)
    lines = [header]
    for name, row in zip(class_names, matrix):
        lines.append(name.ljust(18) + "".join(str(value).rjust(13) for value in row))
    return "\n".join(lines)
