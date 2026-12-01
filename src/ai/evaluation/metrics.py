
"""Classification metrics for leaf disease training and evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)


def _as_numpy(values: Any) -> np.ndarray:
    """Convert labels or predictions to a one-dimensional NumPy array."""

    array = np.asarray(values)
    return array.reshape(-1)


def compute_summary_metrics(
    y_true: Any,
    y_pred: Any,
    num_classes: int,
) -> dict[str, float]:
    """Compute dataset-level metrics used during training.

    Args:
        y_true: Ground-truth class indices.
        y_pred: Predicted class indices.
        num_classes: Expected number of classes. Missing classes in a
            batch are counted as zeros via ``labels``.

    Returns:
        Accuracy, macro precision, macro recall, macro F1 and balanced
        accuracy.
    """

    if num_classes <= 0:
        raise ValueError("num_classes must be a positive integer.")

    true_labels = _as_numpy(y_true)
    predicted_labels = _as_numpy(y_pred)
    labels = list(range(num_classes))

    return {
        "accuracy": float(
            accuracy_score(true_labels, predicted_labels)
        ),
        "macro_precision": float(
            precision_score(
                true_labels,
                predicted_labels,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        ),
        "macro_recall": float(
            recall_score(
                true_labels,
                predicted_labels,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        ),
        "macro_f1": float(
            f1_score(
                true_labels,
                predicted_labels,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(true_labels, predicted_labels)
        ),
    }


def compute_per_class_metrics(
    y_true: Any,
    y_pred: Any,
    class_names: list[str],
) -> pd.DataFrame:
    """Return per-class precision, recall, F1 and support."""

    if not class_names:
        raise ValueError("class_names must not be empty.")

    true_labels = _as_numpy(y_true)
    predicted_labels = _as_numpy(y_pred)
    labels = list(range(len(class_names)))

    precision, recall, f1, support = precision_recall_fscore_support(
        true_labels,
        predicted_labels,
        labels=labels,
        average=None,
        zero_division=0,
    )

    return pd.DataFrame(
        {
            "class": class_names,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
    )


def compute_confusion_matrix_frame(
    y_true: Any,
    y_pred: Any,
    class_names: list[str],
) -> pd.DataFrame:
    """Return a labelled confusion-matrix DataFrame."""

    if not class_names:
        raise ValueError("class_names must not be empty.")

    labels = list(range(len(class_names)))
    matrix = confusion_matrix(
        _as_numpy(y_true),
        _as_numpy(y_pred),
        labels=labels,
    )
    return pd.DataFrame(matrix, index=class_names, columns=class_names)


def compute_classification_report_frame(
    y_true: Any,
    y_pred: Any,
    class_names: list[str],
) -> pd.DataFrame:
    """Return sklearn's classification report as a DataFrame."""

    if not class_names:
        raise ValueError("class_names must not be empty.")

    report = classification_report(
        _as_numpy(y_true),
        _as_numpy(y_pred),
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    return pd.DataFrame(report).transpose()
