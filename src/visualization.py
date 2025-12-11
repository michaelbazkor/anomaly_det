"""Dimensionality reduction helpers (PCA, t-SNE) and plotting utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

sns.set_style("whitegrid")


def _to_numpy(array) -> np.ndarray:
    """Convert dense/sparse feature matrices to a NumPy array."""

    if hasattr(array, "toarray"):
        return array.toarray()
    return np.asarray(array)


def run_pca(
    X,
    *,
    n_components: int = 2,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run PCA on the provided feature matrix.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        The embedded representation and explained variance ratios.
    """

    X_array = _to_numpy(X)
    pca = PCA(n_components=n_components, random_state=random_state)
    embedding = pca.fit_transform(X_array)
    return embedding, pca.explained_variance_ratio_


def run_tsne(
    X,
    *,
    n_components: int = 2,
    perplexity: float = 30.0,
    learning_rate: float = 200.0,
    n_iter: int = 1000,
    random_state: int = 42,
    sample_size: Optional[int] = 5000,
    y: Optional[Sequence[int]] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """
    Run t-SNE on a (potentially sampled) subset of the feature matrix.

    Returns
    -------
    embedding:
        2D t-SNE coordinates.
    indices:
        Indices of the samples included in the embedding (relative to the original X).
    y_subset:
        Optional labels for the sampled points.
    """

    X_array = _to_numpy(X)
    rng = np.random.default_rng(random_state)
    n_samples = X_array.shape[0]

    if sample_size is not None and sample_size < n_samples:
        if y is None:
            indices = rng.choice(n_samples, size=sample_size, replace=False)
        else:
            y_array = np.asarray(y)
            classes, counts = np.unique(y_array, return_counts=True)
            target_counts = np.maximum((counts / counts.sum() * sample_size).astype(int), 1)
            chosen_indices = []
            for cls, target_count in zip(classes, target_counts):
                cls_indices = np.where(y_array == cls)[0]
                take = min(target_count, cls_indices.shape[0])
                chosen_indices.extend(rng.choice(cls_indices, size=take, replace=False))
            indices = np.array(chosen_indices)
            if indices.size > sample_size:
                indices = rng.choice(indices, size=sample_size, replace=False)
    else:
        indices = np.arange(n_samples)

    X_subset = X_array[indices]
    y_subset = None if y is None else np.asarray(y)[indices]

    perplexity = min(perplexity, max(5, X_subset.shape[0] // 3))

    tsne = TSNE(
        n_components=n_components,
        perplexity=perplexity,
        learning_rate=learning_rate,
        n_iter=n_iter,
        random_state=random_state,
        init="pca",
        verbose=0,
    )
    embedding = tsne.fit_transform(X_subset)
    return embedding, indices, y_subset


def plot_embedding(
    embedding: np.ndarray,
    labels: Sequence,
    *,
    title: str,
    palette: Optional[Sequence[str]] = None,
    ax: Optional[plt.Axes] = None,
    clip_percentile: Optional[float] = 99.0,
):
    """Scatter plot helper for PCA/t-SNE embeddings.
    
    Parameters
    ----------
    clip_percentile:
        If set, filter out points outside this percentile range (e.g., 99.0 keeps
        points between 0.5th and 99.5th percentile). Helps remove outliers that
        skew the visualization. Set to None to disable.
    """

    ax = ax or plt.gca()
    
    # Filter outliers if requested
    plot_embedding = embedding
    plot_labels = np.asarray(labels)
    if clip_percentile is not None:
        lower = (100 - clip_percentile) / 2
        upper = 100 - lower
        x_low, x_high = np.percentile(embedding[:, 0], [lower, upper])
        y_low, y_high = np.percentile(embedding[:, 1], [lower, upper])
        mask = (
            (embedding[:, 0] >= x_low) & (embedding[:, 0] <= x_high) &
            (embedding[:, 1] >= y_low) & (embedding[:, 1] <= y_high)
        )
        plot_embedding = embedding[mask]
        plot_labels = plot_labels[mask]
    
    sns.scatterplot(
        x=plot_embedding[:, 0],
        y=plot_embedding[:, 1],
        hue=plot_labels,
        palette=palette,
        s=18,
        alpha=0.7,
        ax=ax,
    )
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    ax.set_title(title)
    ax.legend(title="Label", loc="best", fontsize="small")
    return ax


__all__ = ["run_pca", "run_tsne", "plot_embedding"]

