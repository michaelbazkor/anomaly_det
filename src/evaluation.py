"""Evaluation and plotting helpers shared across model notebooks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_curve,
)

sns.set_style("whitegrid")


@dataclass
class EvaluationResult:
    """Container holding model predictions, probabilities, and summary metrics."""

    model_name: str
    y_true: np.ndarray
    y_pred: np.ndarray
    y_scores: Optional[np.ndarray]
    metrics: Dict[str, float]


def _get_score_vector(model, X) -> Optional[np.ndarray]:
    """Return probability or decision scores if supported by the estimator."""

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        if proba.shape[1] == 1:
            return proba[:, 0]
        return proba[:, 1]
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        scores = np.atleast_1d(scores)
        if scores.ndim > 1:
            return scores[:, 1]
        return scores
    return None


def evaluate_classifier(
    model,
    X_test,
    y_test,
    *,
    model_name: str = "model",
    positive_label: int = 1,
) -> EvaluationResult:
    """
    Evaluate a trained classifier on a hold-out set.

    Parameters
    ----------
    model:
        Fitted estimator implementing ``predict`` (and optionally ``predict_proba`` or
        ``decision_function``).
    X_test, y_test:
        Hold-out features and labels.
    model_name:
        Display name for plots/tables.
    positive_label:
        Label treated as the positive class for precision/recall/F1.
    """

    y_pred = np.asarray(model.predict(X_test))
    y_true = np.asarray(y_test)
    y_scores = _get_score_vector(model, X_test)

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, pos_label=positive_label),
        "recall": recall_score(y_true, y_pred, pos_label=positive_label),
        "f1": f1_score(y_true, y_pred, pos_label=positive_label),
    }

    if y_scores is not None:
        fpr, tpr, _ = roc_curve(y_true, y_scores, pos_label=positive_label)
        precision, recall, _ = precision_recall_curve(
            y_true, y_scores, pos_label=positive_label
        )
        metrics["roc_auc"] = auc(fpr, tpr)
        metrics["pr_auc"] = auc(recall, precision)

    return EvaluationResult(
        model_name=model_name,
        y_true=y_true,
        y_pred=y_pred,
        y_scores=y_scores,
        metrics=metrics,
    )


def evaluation_dataframe(results: Sequence[EvaluationResult]) -> pd.DataFrame:
    """Convert a list of EvaluationResult objects into a tidy dataframe."""

    rows: List[Dict[str, float]] = []
    for result in results:
        row = {"model": result.model_name}
        row.update(result.metrics)
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")


def plot_confusion_matrix(
    result: EvaluationResult,
    *,
    normalize: bool = True,
    cmap: str = "Blues",
    ax: Optional[plt.Axes] = None,
):
    """Plot (optionally normalized) confusion matrix for a model."""

    ax = ax or plt.gca()
    cm = confusion_matrix(result.y_true, result.y_pred, normalize="true" if normalize else None)
    fmt = ".2f" if normalize else "d"
    sns.heatmap(
        cm,
        annot=True,
        fmt=fmt,
        cmap=cmap,
        cbar=False,
        ax=ax,
    )
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"{result.model_name} - Confusion Matrix")
    return ax


def plot_roc_curve(
    result: EvaluationResult,
    *,
    ax: Optional[plt.Axes] = None,
):
    """Plot ROC curve if score/probability vector is available."""

    if result.y_scores is None:
        raise ValueError("ROC curve requires probability or decision scores.")

    ax = ax or plt.gca()
    fpr, tpr, _ = roc_curve(result.y_true, result.y_scores)
    roc_auc = result.metrics.get("roc_auc")
    ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}" if roc_auc is not None else None)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"{result.model_name} - ROC Curve")
    if roc_auc is not None:
        ax.legend(loc="lower right")
    return ax


def plot_precision_recall_curve(
    result: EvaluationResult,
    *,
    ax: Optional[plt.Axes] = None,
):
    """Plot the precision-recall curve for a model."""

    if result.y_scores is None:
        raise ValueError("Precision-Recall curve requires probability or decision scores.")

    ax = ax or plt.gca()
    precision, recall, _ = precision_recall_curve(result.y_true, result.y_scores)
    pr_auc = result.metrics.get("pr_auc")
    ax.plot(recall, precision, label=f"AUC = {pr_auc:.3f}" if pr_auc is not None else None)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"{result.model_name} - Precision-Recall Curve")
    if pr_auc is not None:
        ax.legend(loc="lower left")
    return ax


__all__ = [
    "EvaluationResult",
    "evaluate_classifier",
    "evaluation_dataframe",
    "plot_confusion_matrix",
    "plot_roc_curve",
    "plot_precision_recall_curve",
]

