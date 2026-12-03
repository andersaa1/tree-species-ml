"""Read the train/val/test pixel files written by src/preproccessing/split_pixels.py.

Each split is one memory-mapped (N, T, B) float32 array of raw pixel values (NaN = cloudy), so
a model can read just the rows of a batch and encode them with the scaler of the train split:

    train = open_split(".../cnn_splits_estonia", "train")   # nothing is read yet
    X_batch = train.encode(rows)                            # (len(rows), T, B, 3) CNN input
    y_batch = train.y[rows]

Reading sorted rows (or contiguous slices) is much faster than random rows from disk.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from tree_species.features.pixels import BandScaler, encode_pixels

META_FILENAME = "meta.json"


def x_filename(split: str) -> str:
    return f"{split}_X.npy"


def labels_filename(split: str) -> str:
    return f"{split}_labels.csv"


@dataclass(frozen=True)
class SavedSplit:
    """One split on disk: memory-mapped pixels, their labels, dates and the train scaler."""

    X: np.ndarray
    labels: pd.DataFrame
    dates: tuple[str, ...]
    bands: tuple[str, ...]
    classes: tuple[str, ...]
    scaler: BandScaler

    @property
    def y(self) -> np.ndarray:
        """Class index into ``classes`` of every row of X."""
        return self.labels["label"].to_numpy()

    def __len__(self) -> int:
        return self.X.shape[0]

    def encode(self, rows: slice | np.ndarray = slice(None)) -> np.ndarray:
        """CNN input (N, T, B, 3) of the given rows: scaled value, clear mask, scaled date."""
        return encode_pixels(np.asarray(self.X[rows]), self.dates, self.scaler)


def open_split(split_dir: str | Path, split: str) -> SavedSplit:
    split_dir = Path(split_dir)
    meta = json.loads((split_dir / META_FILENAME).read_text())
    X = np.load(split_dir / x_filename(split), mmap_mode="r")
    labels = pd.read_csv(split_dir / labels_filename(split))
    if len(labels) != X.shape[0]:
        raise ValueError(f"{split}: {X.shape[0]} pixel rows but {len(labels)} label rows")
    scaler = BandScaler(
        mean=np.asarray(meta["scaler_mean"], dtype=np.float32),
        std=np.asarray(meta["scaler_std"], dtype=np.float32),
    )
    return SavedSplit(
        X=X,
        labels=labels,
        dates=tuple(meta["dates"]),
        bands=tuple(meta["bands"]),
        classes=tuple(meta["classes"]),
        scaler=scaler,
    )
