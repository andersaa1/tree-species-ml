"""Load the per-tile Sentinel-2 pixel arrays and attach the thesis split and labels."""

from dataclasses import dataclass, replace
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from tree_species.split.spatial import load_reference_splits

# Band order of stand_pixels.npy, as in band_order.csv of every Sentinel-2 tile
BANDS = (
    "B2",
    "B3",
    "B4",
    "B5",
    "B6",
    "B7",
    "B8",
    "B8A",
    "B11",
    "B12",
    "NDVI",
    "NDRE",
    "NDMI",
    "NBR",
)
PIXEL_FILENAME = "stand_pixels.npy"
LABELS_FILENAME = "pixel_labels.csv"
DATES_FILENAME = "dates.csv"
LABEL_COLUMNS = ("id", "target", "row", "col", "x", "y")


@dataclass(frozen=True)
class PixelTiles:
    """Pixel time series of one or more tiles on a shared date axis."""

    X: np.ndarray
    labels: pd.DataFrame
    dates: tuple[str, ...]
    bands: tuple[str, ...] = BANDS


def _read_tile(tile_dir: Path) -> tuple[np.ndarray, pd.DataFrame, list[str]]:
    X = np.load(tile_dir / PIXEL_FILENAME, mmap_mode="r")
    labels = pd.read_csv(tile_dir / LABELS_FILENAME, encoding="utf-8-sig")
    dates = pd.read_csv(tile_dir / DATES_FILENAME, encoding="utf-8-sig")["date"].tolist()
    missing = sorted(set(LABEL_COLUMNS).difference(labels.columns))
    if missing:
        raise ValueError(f"{tile_dir / LABELS_FILENAME} is missing columns: {', '.join(missing)}")
    if X.ndim != 3 or X.shape[2] != len(BANDS):
        raise ValueError(f"{tile_dir / PIXEL_FILENAME} has shape {X.shape}, expected (N, T, 14)")
    if len(labels) != X.shape[0] or len(dates) != X.shape[1]:
        raise ValueError(
            f"{tile_dir}: {X.shape} array for {len(labels)} label rows and {len(dates)} dates"
        )
    return X, labels, dates


def load_pixel_tiles(processed_dir: str | Path, tiles: list[str] | None = None) -> PixelTiles:
    """Load pixel tiles and align them on the union of their dates."""
    processed_dir = Path(processed_dir)
    if tiles is None:
        tiles = sorted(p.name for p in processed_dir.iterdir() if (p / PIXEL_FILENAME).is_file())
    if not tiles:
        raise ValueError(f"No tile folders with {PIXEL_FILENAME} found in {processed_dir}")

    read = {tile: _read_tile(processed_dir / tile) for tile in tiles}
    dates = sorted(set().union(*(tile_dates for _, _, tile_dates in read.values())))
    date_index = {d: i for i, d in enumerate(dates)}

    # Fill one preallocated array tile by tile so only one tile is read at a time
    n_pixels = sum(X.shape[0] for X, _, _ in read.values())
    X_all = np.full((n_pixels, len(dates), len(BANDS)), np.nan, dtype=np.float32)
    labels_all = []
    start = 0
    for tile, (X, labels, tile_dates) in read.items():
        stop = start + X.shape[0]
        X_all[start:stop, [date_index[d] for d in tile_dates]] = X
        labels_all.append(labels[list(LABEL_COLUMNS)].assign(tile=tile))
        start = stop

    labels = pd.concat(labels_all, ignore_index=True)
    labels["id"] = pd.to_numeric(labels["id"], errors="raise")
    return PixelTiles(X=X_all, labels=labels, dates=tuple(dates))


def add_reference_split(
    pixels: PixelTiles,
    split_file: str | Path,
    *,
    subregion: str | None = "Subregion2",
) -> PixelTiles:
    """Keep the pixels of stands in the thesis split and attach their split and class.

    ``subregion=None`` uses every stand of the split file (see load_reference_splits).
    """
    reference = gpd.read_file(
        split_file, columns=["id_left", "subregion", "group", "dataset_split", "target"]
    )
    splits = load_reference_splits(reference, subregion=subregion)
    stands = pd.concat(splits.values(), ignore_index=True)[
        ["id_left", "target", "dataset_split", "group"]
    ].rename(columns={"id_left": "id"})
    stands["id"] = pd.to_numeric(stands["id"], errors="raise")

    labels = (
        pixels.labels.drop(columns="target")
        .reset_index(names="_row")
        .merge(stands, on="id", how="inner", validate="many_to_one")
    )
    dropped = pixels.labels.loc[~pixels.labels["id"].isin(stands["id"]), "id"].nunique()
    if dropped:
        where = "the" if subregion is None else f"the {subregion}"
        print(f"stands not in {where} split (dropped): {dropped:,}")

    keep = labels.pop("_row").to_numpy()
    return replace(pixels, X=pixels.X[keep], labels=labels)
