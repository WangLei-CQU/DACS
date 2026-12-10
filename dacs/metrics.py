from __future__ import annotations

import warnings

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


def classification_metrics(labels, probabilities, num_classes):
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities)
    if labels.ndim != 1 or probabilities.shape != (len(labels), num_classes):
        raise ValueError("incompatible labels and probabilities")
    if not len(labels) or not np.isfinite(probabilities).all():
        raise ValueError("empty labels or nonfinite probabilities")
    if labels.min() < 0 or labels.max() >= num_classes:
        raise ValueError("class labels out of range")
    predictions = probabilities.argmax(axis=1)
    one_hot = np.eye(num_classes, dtype=np.int64)[labels]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        auprc = float(average_precision_score(one_hot, probabilities, average="macro"))
        try:
            auroc = float(roc_auc_score(one_hot, probabilities, average="macro"))
        except ValueError:
            auroc = None
        balanced = float(balanced_accuracy_score(labels, predictions))
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "balanced_accuracy": balanced,
        "auprc": auprc,
        "auroc": auroc,
        "confusion_matrix": confusion_matrix(labels, predictions, labels=np.arange(num_classes)).tolist(),
    }
