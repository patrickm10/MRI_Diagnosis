"""Evaluation metrics for held-out test data."""

from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from tensorflow.keras.models import Model


def collect_predictions(model: Model, generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run inference and align predictions with ground-truth labels."""
    generator.reset()
    probabilities = model.predict(generator, verbose=1).reshape(-1)
    predictions = (probabilities >= 0.5).astype(int)
    labels = generator.classes[: len(predictions)]
    return labels, predictions, probabilities


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    class_indices: Dict[str, int],
) -> Dict[str, object]:
    """Compute standard binary classification metrics."""
    index_to_name = {index: name for name, index in class_indices.items()}

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "class_indices": class_indices,
        "classification_report": classification_report(
            y_true,
            y_pred,
            target_names=[index_to_name[i] for i in sorted(index_to_name)],
            zero_division=0,
        ),
    }

    if len(np.unique(y_true)) > 1:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
    else:
        metrics["roc_auc"] = None

    return metrics


def print_metrics(metrics: Dict[str, object]) -> None:
    """Pretty-print evaluation results."""
    print("\n=== Test Set Evaluation ===")
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1:        {metrics['f1']:.4f}")
    if metrics["roc_auc"] is not None:
        print(f"ROC-AUC:   {metrics['roc_auc']:.4f}")
    else:
        print("ROC-AUC:   n/a (only one class present in test split)")

    print("\nConfusion matrix [rows=true, cols=pred]:")
    print(metrics["confusion_matrix"])
    print("\nClassification report:")
    print(metrics["classification_report"])
