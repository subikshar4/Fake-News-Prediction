"""Model metrics and evaluation visualizations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

LABEL_ORDER = ["FAKE", "REAL"]


def evaluate_predictions(
    actual: list[str] | pd.Series, predicted: list[str] | pd.Series
) -> dict[str, Any]:
    """Return the requested metrics and a detailed classification report."""
    precision, recall, f1_score, _ = precision_recall_fscore_support(
        actual,
        predicted,
        labels=LABEL_ORDER,
        average="binary",
        pos_label="FAKE",
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1_score),
        "classification_report": classification_report(
            actual,
            predicted,
            labels=LABEL_ORDER,
            output_dict=True,
            zero_division=0,
        ),
    }


def save_confusion_matrix(
    actual: list[str] | pd.Series,
    predicted: list[str] | pd.Series,
    output_path: Path,
    model_name: str,
) -> None:
    matrix = confusion_matrix(actual, predicted, labels=LABEL_ORDER)
    figure, axis = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=LABEL_ORDER,
        yticklabels=LABEL_ORDER,
        ax=axis,
    )
    axis.set(title=f"Confusion Matrix - {model_name}", xlabel="Predicted", ylabel="Actual")
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def save_model_comparison(results: dict[str, dict[str, Any]], output_path: Path) -> None:
    rows = [
        {"model": name, **{key: metrics[key] for key in ("accuracy", "precision", "recall", "f1_score")}}
        for name, metrics in results.items()
    ]
    frame = pd.DataFrame(rows).set_index("model")
    axis = frame.plot(kind="bar", figsize=(10, 6), ylim=(0, 1), rot=0)
    axis.set_ylabel("Score")
    axis.set_title("Model Comparison on the Held-out Test Set")
    axis.legend(loc="lower right")
    axis.figure.tight_layout()
    axis.figure.savefig(output_path, dpi=150)
    plt.close(axis.figure)


def save_json(data: dict[str, Any], output_path: Path) -> None:
    output_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
