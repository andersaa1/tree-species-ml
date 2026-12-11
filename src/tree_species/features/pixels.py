"""Turn pixel time series into CNN input: scaled values plus clear-mask and date channels."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from tree_species.data.loading import SPLITS
from tree_species.data.pixels import PixelTiles

CLASSES = ("MA", "KS", "KU", "LV", "LM", "HB", "MUU")


@dataclass(frozen=True)
class BandScaler:
    """Per-band mean and std over the clear training cells."""

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, X: np.ndarray) -> "BandScaler":
        flat = X.reshape(-1, X.shape[-1])
        mean, std = np.nanmean(flat, axis=0), np.nanstd(flat, axis=0)
        if np.isnan(mean).any() or (std == 0).any():
            raise ValueError("Every band needs clear training values with nonzero spread")
        return cls(mean=mean.astype(np.float32), std=std.astype(np.float32))


@dataclass(frozen=True)
class CnnSplit:
    """CNN input, integer labels, and pixel labels for one dataset split."""

    X: np.ndarray
    y: np.ndarray
    labels: pd.DataFrame


def date_channel(dates: tuple[str, ...]) -> np.ndarray:
    """Day of year of each date scaled to [0, 1] over the date axis."""
    doy = pd.to_datetime(list(dates)).dayofyear.to_numpy()
    span = max(doy.max() - doy.min(), 1)
    return ((doy - doy.min()) / span).astype(np.float32)


def encode_pixels(X: np.ndarray, dates: tuple[str, ...], scaler: BandScaler) -> np.ndarray:
    """(N, T, B) -> (N, T, B, 3): z-scored value (missing = 0), observed mask, scaled date.

    The mask is per band, so Sentinel-1 bands stay marked as observed on dates that are cloudy
    in Sentinel-2. For Sentinel-2 alone it equals the per-date cloud mask.
    """
    n, t, b = X.shape
    out = np.empty((n, t, b, 3), dtype=np.float32)
    out[..., 0] = np.nan_to_num((X - scaler.mean) / scaler.std, nan=0.0)
    out[..., 1] = ~np.isnan(X)
    out[..., 2] = date_channel(dates)[None, :, None]
    return out


def encode_targets(target: pd.Series) -> np.ndarray:
    """Class codes -> integer indices into CLASSES."""
    unknown = sorted(set(target).difference(CLASSES))
    if unknown:
        raise ValueError(f"Unknown classes: {unknown}")
    return target.map({c: i for i, c in enumerate(CLASSES)}).to_numpy("int64")


def class_weights(y: np.ndarray) -> np.ndarray:
    """Balanced weights n / (n_present_classes * count), with 1 for absent classes."""
    counts = np.bincount(y, minlength=len(CLASSES)).astype(np.float64)
    present = counts > 0
    weights = np.ones(len(CLASSES))
    weights[present] = len(y) / (present.sum() * counts[present])
    return weights.astype(np.float32)


def cap_pixels_per_stand(labels: pd.DataFrame, max_pixels: int, seed: int = 0) -> np.ndarray:
    """Positions of at most max_pixels randomly chosen pixels per stand, in original order."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(labels))
    rank = labels.iloc[order].groupby("id").cumcount().to_numpy()
    return np.sort(order[rank < max_pixels])


def build_cnn_splits(
    pixels: PixelTiles,
    *,
    max_pixels_per_stand: int | None = None,
    seed: int = 0,
) -> tuple[dict[str, CnnSplit], BandScaler]:
    """Create CNN inputs for train, validation, and test from pixels with a reference split."""
    if "dataset_split" not in pixels.labels.columns:
        raise ValueError("pixels has no dataset_split column; run add_reference_split first")

    positions = {s: np.flatnonzero(pixels.labels["dataset_split"].eq(s)) for s in SPLITS}
    empty = [s for s, p in positions.items() if len(p) == 0]
    if empty:
        raise ValueError(f"No pixels in splits: {', '.join(empty)}")
    if max_pixels_per_stand is not None:
        train_labels = pixels.labels.iloc[positions["train"]]
        positions["train"] = positions["train"][
            cap_pixels_per_stand(train_labels, max_pixels_per_stand, seed)
        ]

    scaler = BandScaler.fit(pixels.X[positions["train"]])
    splits = {}
    for split_name, pos in positions.items():
        labels = pixels.labels.iloc[pos].reset_index(drop=True)
        splits[split_name] = CnnSplit(
            X=encode_pixels(pixels.X[pos], pixels.dates, scaler),
            y=encode_targets(labels["target"]),
            labels=labels,
        )
    return splits, scaler
