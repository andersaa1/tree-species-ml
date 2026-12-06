import numpy as np
import pytest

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
