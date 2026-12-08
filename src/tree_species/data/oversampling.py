"""Sampling helpers for class-aware training batches."""

import numpy as np

DEFAULT_OVERSAMPLING_ALPHA = 0.5
DEFAULT_MAX_OVERSAMPLING_FACTOR = 8.0


def class_sampling_factors(
    y: np.ndarray,
    *,
    num_classes: int,
    alpha: float = DEFAULT_OVERSAMPLING_ALPHA,
    max_oversampling_factor: float = DEFAULT_MAX_OVERSAMPLING_FACTOR,
) -> np.ndarray:
    """Return per-class sampling multipliers, with absent classes left at one."""
    labels = np.asarray(y)
    if labels.ndim != 1 or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("y must be a one-dimensional array of integer class labels")
    if labels.size == 0:
        raise ValueError("y must contain at least one class label")
    if num_classes < 1 or np.any(labels < 0) or np.any(labels >= num_classes):
        raise ValueError("y contains labels outside the configured class range")
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be a finite non-negative number")
    if not np.isfinite(max_oversampling_factor) or max_oversampling_factor < 1:
        raise ValueError("max_oversampling_factor must be finite and at least 1")

    counts = np.bincount(labels, minlength=num_classes)
    present = counts > 0
    reference_count = np.median(counts[present])
    factors = np.ones(num_classes, dtype=np.float64)
    factors[present] = np.minimum(
        max_oversampling_factor,
        np.maximum(1.0, (reference_count / counts[present]) ** alpha),
    )
    return factors.astype(np.float32)


def sample_class_aware_indices(
    y: np.ndarray,
    class_factors: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample buffer positions with replacement, returning the original buffer size."""
    labels = np.asarray(y)
    factors = np.asarray(class_factors)
    if labels.ndim != 1 or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("y must be a one-dimensional array of integer class labels")
    if labels.size == 0:
        raise ValueError("y must contain at least one class label")
    if factors.ndim != 1 or factors.size == 0:
        raise ValueError("class_factors must be a non-empty one-dimensional array")
    if np.any(labels < 0) or np.any(labels >= len(factors)):
        raise ValueError("y contains labels outside the class_factors range")
    if not np.isfinite(factors).all() or np.any(factors <= 0):
        raise ValueError("class_factors must contain finite positive values")

    row_weights = factors[labels]
    if np.all(row_weights == row_weights[0]):
        return rng.permutation(len(labels))
    probabilities = row_weights / row_weights.sum()
    return rng.choice(len(labels), size=len(labels), replace=True, p=probabilities)
