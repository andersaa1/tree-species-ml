import json

import numpy as np
import pandas as pd
import pytest

from tree_species.data.split_files import SavedSplit
from tree_species.evaluation.evaluate_cnn_estonia import predict_saved_split
from tree_species.features.pixels import CLASSES, BandScaler, class_weights
from tree_species.models.train_cnn_estonia import (
    _validate_split_dir,
    sequential_batches,
    shuffled_batches,
)


class _Split(SavedSplit):
    def __init__(self, n: int) -> None:
        raw = np.zeros((n, 3, 14), dtype=np.float32)
        raw[:, 0, 0] = np.arange(n, dtype=np.float32)
        labels = pd.DataFrame(
            {
                "id": np.arange(n),
                "target": np.resize(np.array(CLASSES), n),
                "label": np.arange(n) % len(CLASSES),
            }
        )
        super().__init__(
            X=raw,
            labels=labels,
            dates=("2025-04-01", "2025-05-01", "2025-06-01"),
            bands=tuple(f"B{i}" for i in range(14)),
            classes=CLASSES,
            scaler=BandScaler(np.zeros(14, np.float32), np.ones(14, np.float32)),
        )


@pytest.mark.parametrize(
    "batch_size, block_rows, blocks_per_buffer", [(4, 5, 2), (7, 3, 4), (64, 10, 1)]
)
def test_shuffled_batches_cover_rows_once_and_keep_labels_aligned(
    batch_size, block_rows, blocks_per_buffer
):
    split = _Split(53)
    y = split.y
    weights = class_weights(y)
    batches = list(
        shuffled_batches(
            split,
            batch_size,
            np.random.default_rng(0),
            weights,
            labels=y,
            block_rows=block_rows,
            blocks_per_buffer=blocks_per_buffer,
        )
    )
    values = np.concatenate([X[:, 0, 0, 0] for X, _, _ in batches])
    labels = np.concatenate([batch_y for _, batch_y, _ in batches])
    row_weights = np.concatenate([sample_weight for _, _, sample_weight in batches])

    np.testing.assert_array_equal(np.sort(values), np.arange(53))
    np.testing.assert_array_equal(labels, values.astype(np.int64) % len(CLASSES))
    np.testing.assert_array_equal(row_weights, weights[labels])
    assert all(X.shape[1:] == (3, 14, 3) for X, _, _ in batches)


def test_sequential_batches_preserve_saved_row_order():
    split = _Split(53)
    batches = list(sequential_batches(split, 7, labels=split.y, chunk_rows=10))
    values = np.concatenate([X[:, 0, 0, 0] for X, _ in batches])
    labels = np.concatenate([y for _, y in batches])

    np.testing.assert_array_equal(values, np.arange(53))
    np.testing.assert_array_equal(labels, np.arange(53) % len(CLASSES))


def test_evaluation_predicts_in_batches_from_saved_scaler():
    split = _Split(11)
    calls = []

    def predict(X, batch_size):
        calls.append(len(X))
        return X[:, 0, 0, 0, None]

    probabilities = predict_saved_split(predict, split, batch_size=4)

    assert calls == [4, 4, 3]
    np.testing.assert_array_equal(probabilities[:, 0], np.arange(11))


def test_split_validation_requires_final_estonia_split(tmp_path):
    (tmp_path / "meta.json").write_text(
        json.dumps({"split_file": "/data/final_split_clean.gpkg", "classes": list(CLASSES)}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="expected final_split_val10.gpkg"):
        _validate_split_dir(tmp_path, "final_split_val10.gpkg")
