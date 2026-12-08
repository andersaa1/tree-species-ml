import numpy as np
import pytest

from tree_species.data.oversampling import (
    class_sampling_factors,
    sample_class_aware_indices,
)
from tree_species.features.pixels import CLASSES, BandScaler
from tree_species.models.train_vit_estonia import (
    class_weights,
    sequential_batches,
    shuffled_batches,
)


class _Split:
    """Stand-in for SavedSplit whose pixel values equal the row index."""

    def __init__(self, n: int) -> None:
        self.X = np.arange(n, dtype=np.float32)[:, None, None] * np.ones((1, 3, 14), np.float32)
        self.y = np.arange(n)
        self.dates = ("2025-04-01", "2025-05-01", "2025-06-01")
        self.scaler = BandScaler(mean=np.zeros(14, np.float32), std=np.ones(14, np.float32))

    def __len__(self) -> int:
        return len(self.y)


@pytest.mark.parametrize(
    "batch_size, block_rows, blocks_per_buffer", [(4, 5, 2), (7, 3, 4), (64, 10, 1)]
)
def test_shuffled_batches_cover_every_row_once_with_matching_labels(
    batch_size, block_rows, blocks_per_buffer
):
    split = _Split(53)
    batches = list(
        shuffled_batches(
            split,
            batch_size,
            np.random.default_rng(0),
            block_rows=block_rows,
            blocks_per_buffer=blocks_per_buffer,
        )
    )
    values = np.concatenate([X[:, 0, 0, 0] for X, _ in batches])
    labels = np.concatenate([y for _, y in batches])

    assert sorted(labels.tolist()) == list(range(53))
    np.testing.assert_array_equal(values, labels.astype(np.float32))
    assert all(X.shape[1:] == (3, 14, 3) for X, _ in batches)


def test_shuffled_batches_change_order_between_seeds():
    def order(seed):
        rng = np.random.default_rng(seed)
        return np.concatenate([y for _, y in shuffled_batches(_Split(53), 8, rng, block_rows=5)])

    assert not np.array_equal(order(0), order(1))
    np.testing.assert_array_equal(order(0), order(0))


@pytest.mark.parametrize("batch_size, chunk_rows", [(4, 10), (7, 10), (16, 10), (5, 53)])
def test_sequential_batches_keep_file_order_and_alignment(batch_size, chunk_rows):
    batches = list(sequential_batches(_Split(53), batch_size, chunk_rows=chunk_rows))
    values = np.concatenate([X[:, 0, 0, 0] for X, _ in batches])
    labels = np.concatenate([y for _, y in batches])

    np.testing.assert_array_equal(labels, np.arange(53))
    np.testing.assert_array_equal(values, labels.astype(np.float32))


def test_class_weights_balance_present_classes_and_ignore_absent():
    y = np.array([0, 0, 0, 1])

    weights = class_weights(y)

    assert weights.shape == (len(CLASSES),)
    np.testing.assert_allclose(weights[:2], [4 / (2 * 3), 4 / (2 * 1)])
    np.testing.assert_array_equal(weights[2:], 1)


def test_class_sampling_factors_are_smoothed_capped_and_ignore_absent_classes():
    y = np.array([0] * 10_000 + [1] * 100 + [2])

    factors = class_sampling_factors(y, num_classes=4)

    np.testing.assert_allclose(factors, [1, 1, 8, 1])


def test_class_aware_sampling_keeps_buffer_size_and_raises_rare_class_frequency():
    y = np.array([0] * 1_000 + [1] * 250 + [2] * 10)
    factors = class_sampling_factors(y, num_classes=3)

    picks = sample_class_aware_indices(y, factors, np.random.default_rng(42))
    sampled_labels = y[picks]

    assert len(picks) == len(y)
    assert picks.min() >= 0
    assert picks.max() < len(y)
    assert np.count_nonzero(sampled_labels == 2) > np.count_nonzero(y == 2)


def test_shuffled_batches_class_oversampling_keeps_epoch_length_and_label_alignment():
    split = _Split(80)
    split.y = np.array([0] * 60 + [1] * 20)
    factors = class_sampling_factors(split.y, num_classes=2)
    batches = list(
        shuffled_batches(
            split,
            8,
            np.random.default_rng(0),
            block_rows=10,
            blocks_per_buffer=2,
            class_factors=factors,
        )
    )
    values = np.concatenate([X[:, 0, 0, 0] for X, _ in batches]).astype(int)
    labels = np.concatenate([y for _, y in batches])

    assert len(values) == len(split)
    np.testing.assert_array_equal(labels, split.y[values])
