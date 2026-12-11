"""Split the Estonia pixel tiles into train, val and test files that a model can read partially.

Input:
  * the tile folders written by scripts/preprocess_estonia.sh (stand_pixels.npy,
    pixel_labels.csv and dates.csv per tile; clear-cut stands are already removed there);
  * data/5_split/final_split_val10.gpkg from split_data.py --from-original: the thesis test set
    (Subregion2 test) and every other stand of Estonia split 90/10 into train/val.

Step 1, split, one tile at a time: each tile's pixels are put on the date axis shared by all
tiles and written to {output}/pieces/{train,val,test}/{tile}.npy and {tile}.csv. Stands that
are not in the split file are dropped.

Step 2, merge, one split at a time: the pieces of a split are joined into one file. Pixels that
come from two overlapping tiles are kept once, train is optionally capped per stand, and the
per-band scaler is computed from the train pixels. Output in {output}:

  train_X.npy, val_X.npy, test_X.npy   (N, T, B) float32 raw values, NaN = cloudy
  train_labels.csv, ...                one row per row of X: id, target, label (class index),
                                       dataset_split, group, tile, row, col, x, y
  test_stands.csv                      every thesis test stand, including stands without pixels
  meta.json                            classes, bands, dates, scaler, settings and counts

Only one tile (step 1) or one tile's piece (step 2) is in memory at a time. Read the result with
tree_species.data.split_files.open_split(), which memory-maps X.
"""

import argparse
import json
import shutil
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from numpy.lib.format import open_memmap

from tree_species.data.loading import SPLITS
from tree_species.data.pixels import DATES_FILENAME, PIXEL_FILENAME, _read_tile, common_bands
from tree_species.data.split_files import META_FILENAME, labels_filename, x_filename
from tree_species.features.pixels import BandScaler, CLASSES, cap_pixels_per_stand, encode_targets
from tree_species.split.spatial import load_reference_splits

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
PIXEL_DIR = DATA_DIR / "processed" / "cnn2d_pixels_estonia"
SPLIT_FILE = DATA_DIR / "5_split" / "final_split_val10.gpkg"
THESIS_CLEARCUT_FILE = (
    DATA_DIR / "4_feature_tables" / "stands_overlapping_clearcuts_over20pct.csv"
)
OUTPUT_DIR = DATA_DIR / "processed" / "cnn_splits_estonia"
PIECES_DIRNAME = "pieces"
TEST_STANDS_FILENAME = "test_stands.csv"


def finished_tiles(pixel_dir: Path) -> list[str]:
    """Tile folders with a stand_pixels.npy, leaving out unfinished *.partial folders."""
    return sorted(
        p.name
        for p in pixel_dir.iterdir()
        if p.is_dir() and not p.name.endswith(".partial") and (p / PIXEL_FILENAME).is_file()
    )


def read_split_table(split_file: Path) -> pd.DataFrame:
    """id, target, dataset_split and group of every stand in the split file (checked)."""
    reference = gpd.read_file(
        split_file, columns=["id_left", "subregion", "group", "dataset_split", "target"]
    )
    # The split covers all of Estonia, so no subregion filter
    splits = load_reference_splits(reference, subregion=None)
    table = pd.concat(splits.values(), ignore_index=True)[
        ["id_left", "target", "dataset_split", "group"]
    ].rename(columns={"id_left": "id"})
    table["id"] = pd.to_numeric(table["id"], errors="raise")
    return pd.DataFrame(table)


def thesis_test_stands(table: pd.DataFrame, clearcut_file: Path) -> pd.DataFrame:
    """Return the thesis test cohort after applying its Subregion2 clear-cut list."""
    clearcuts = pd.read_csv(clearcut_file, encoding="utf-8-sig")
    if "id" not in clearcuts.columns:
        raise ValueError(f"{clearcut_file} is missing required column 'id'")
    if clearcuts["id"].isna().any():
        raise ValueError(f"{clearcut_file} contains rows with a missing stand id")
    clearcut_ids = set(pd.to_numeric(clearcuts["id"], errors="raise"))
    test = table.loc[table["dataset_split"].eq("test")]
    return test.loc[~test["id"].isin(clearcut_ids)].copy().reset_index(drop=True)


def shared_dates(pixel_dir: Path, tiles: list[str]) -> list[str]:
    """Union of the tiles' dates; tiles differ because all-cloudy dates are dropped per tile."""
    dates = set()
    for tile in tiles:
        dates.update(pd.read_csv(pixel_dir / tile / DATES_FILENAME, encoding="utf-8-sig")["date"])
    return sorted(dates)


def split_tile(
    tile_dir: Path, table: pd.DataFrame, dates: list[str], pieces_dir: Path
) -> dict[str, int]:
    """Write the tile's pixels of each split to pieces_dir/{split}/{tile}.npy and .csv."""
    X, labels, tile_dates = _read_tile(tile_dir)
    date_index = {d: i for i, d in enumerate(dates)}
    columns = [date_index[d] for d in tile_dates]

    # The class comes from the split file, as in add_reference_split
    labels = (
        labels[["id", "row", "col", "x", "y"]]
        .assign(id=lambda f: pd.to_numeric(f["id"], errors="raise"), tile=tile_dir.name)
        .reset_index(names="tile_row")
        .merge(table, on="id", how="inner", validate="many_to_one")
    )
    counts = {}
    for split in SPLITS:
        part = labels[labels["dataset_split"].eq(split)]
        X_part = np.full((len(part), len(dates), X.shape[2]), np.nan, dtype=np.float32)
        X_part[:, columns] = X[np.sort(part["tile_row"].to_numpy())]
        np.save(pieces_dir / split / f"{tile_dir.name}.npy", X_part)
        part.sort_values("tile_row").drop(columns="tile_row").to_csv(
            pieces_dir / split / f"{tile_dir.name}.csv", index=False
        )
        counts[split] = len(part)
    return counts


def merge_split(
    split: str,
    pieces_dir: Path,
    tiles: list[str],
    output_dir: Path,
    *,
    max_pixels_per_stand: int | None,
    seed: int,
    test_stands: pd.DataFrame | None = None,
) -> tuple[dict, BandScaler | None]:
    """Join the pieces of one split into {split}_X.npy and {split}_labels.csv.

    Returns counts for meta.json and, for train, the scaler fitted on the written pixels.
    """
    labels = pd.concat(
        [
            pd.read_csv(pieces_dir / split / f"{tile}.csv").assign(
                _piece=tile, _piece_row=lambda f: np.arange(len(f))
            )
            for tile in tiles
        ],
        ignore_index=True,
    )
    if labels.empty:
        raise ValueError(f"No pixels in split {split!r}")

    # A stand crossing a tile edge is extracted from every tile it touches, and the gap-filling
    # tiles (t50, ...) overlap the national grid. All tiles share the EPSG:3301 10 m grid, so a
    # pixel is identified by its stand and centre.
    duplicated = labels.duplicated(["id", "x", "y"])
    labels = labels[~duplicated].reset_index(drop=True)
    if split == "train" and max_pixels_per_stand is not None:
        labels = labels.iloc[cap_pixels_per_stand(labels, max_pixels_per_stand, seed)]
        labels = labels.reset_index(drop=True)
    labels["label"] = encode_targets(labels["target"])

    first = np.load(pieces_dir / split / f"{tiles[0]}.npy", mmap_mode="r")
    shape = (len(labels), first.shape[1], first.shape[2])
    X_out = open_memmap(output_dir / x_filename(split), mode="w+", dtype=np.float32, shape=shape)

    # Running per-band sums for the scaler (float64), same result as BandScaler.fit
    n = np.zeros(shape[2])
    total = np.zeros(shape[2])
    total_sq = np.zeros(shape[2])
    start = 0
    # labels keeps the piece order and the row order within each piece
    for tile, rows in labels.groupby("_piece", sort=False)["_piece_row"]:
        piece = np.load(pieces_dir / split / f"{tile}.npy", mmap_mode="r")
        block = piece[rows.to_numpy()]
        X_out[start : start + len(block)] = block
        start += len(block)
        if split == "train":
            flat = block.reshape(-1, shape[2]).astype(np.float64)
            n += (~np.isnan(flat)).sum(axis=0)
            total += np.nansum(flat, axis=0)
            total_sq += np.nansum(flat**2, axis=0)
    assert start == len(labels)
    X_out.flush()
    del X_out

    label_columns = [
        "id",
        "target",
        "label",
        "dataset_split",
        "group",
        "tile",
        "row",
        "col",
        "x",
        "y",
    ]
    labels[label_columns].to_csv(output_dir / labels_filename(split), index=False)

    counts = {
        "stands": int(labels["id"].nunique()),
        "pixels": len(labels),
        "duplicate_pixels_dropped": int(duplicated.sum()),
        "pixels_per_class": labels["target"]
        .value_counts()
        .reindex(CLASSES, fill_value=0)
        .astype(int)
        .to_dict(),
    }
    if split == "test":
        if test_stands is None:
            raise ValueError("The thesis test cohort is required to write test_stands.csv")
        evaluable_ids = set(labels["id"].unique())
        manifest = test_stands.copy()
        manifest["has_usable_pixels"] = manifest["id"].isin(evaluable_ids)
        manifest.to_csv(output_dir / TEST_STANDS_FILENAME, index=False)
        counts["cohort_stands"] = len(manifest)
        counts["evaluable_stands"] = int(manifest["has_usable_pixels"].sum())
        counts["missing_pixel_stands"] = int((~manifest["has_usable_pixels"]).sum())

    print(
        f"{split}: {counts['stands']:,} stands, {counts['pixels']:,} pixels "
        f"(duplicates dropped: {counts['duplicate_pixels_dropped']:,})"
    )

    scaler = None
    if split == "train":
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = total / n
            std = np.sqrt(np.maximum(total_sq / n - mean**2, 0))
        if np.isnan(mean).any() or (std == 0).any():
            raise ValueError("Every band needs clear training values with nonzero spread")
        scaler = BandScaler(mean=mean.astype(np.float32), std=std.astype(np.float32))
    return counts, scaler


def split_pixels(
    pixel_dir: str | Path = PIXEL_DIR,
    split_file: str | Path = SPLIT_FILE,
    output_dir: str | Path = OUTPUT_DIR,
    *,
    thesis_clearcut_file: str | Path = THESIS_CLEARCUT_FILE,
    max_pixels_per_stand: int | None = None,
    seed: int = 0,
    keep_pieces: bool = False,
) -> Path:
    pixel_dir, split_file = Path(pixel_dir), Path(split_file)
    thesis_clearcut_file, output_dir = Path(thesis_clearcut_file), Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"{output_dir} exists; delete it to rebuild")

    tiles = finished_tiles(pixel_dir)
    if not tiles:
        raise ValueError(f"No finished tile folders in {pixel_dir}")
    table = read_split_table(split_file)
    test_stands = thesis_test_stands(table, thesis_clearcut_file)
    # Test keeps only the cohort (clear-cut stands dropped); train and val are unchanged
    table = table.loc[
        ~table["dataset_split"].eq("test") | table["id"].isin(test_stands["id"])
    ].reset_index(drop=True)
    dates = shared_dates(pixel_dir, tiles)
    bands = common_bands(pixel_dir, tiles)
    print(f"tiles: {len(tiles)} in {pixel_dir}, dates: {len(dates)}, bands: {', '.join(bands)}")

    # Everything goes to a .partial folder that is moved into place at the end, so an existing
    # output folder is always complete
    partial = output_dir.with_name(output_dir.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    pieces_dir = partial / PIECES_DIRNAME
    for split in SPLITS:
        (pieces_dir / split).mkdir(parents=True)

    print("step 1: split each tile")
    for tile in tiles:
        counts = split_tile(pixel_dir / tile, table, dates, pieces_dir)
        print(f"  {tile}: " + ", ".join(f"{s} {n:,}" for s, n in counts.items()))

    print("step 2: merge the tiles of each split")
    counts, scaler = {}, None
    for split in SPLITS:
        counts[split], split_scaler = merge_split(
            split,
            pieces_dir,
            tiles,
            partial,
            max_pixels_per_stand=max_pixels_per_stand,
            seed=seed,
            test_stands=test_stands if split == "test" else None,
        )
        scaler = split_scaler or scaler

    meta = {
        "classes": list(CLASSES),
        "bands": list(bands),
        "dates": dates,
        "scaler_mean": scaler.mean.tolist(),
        "scaler_std": scaler.std.tolist(),
        "pixel_dir": str(pixel_dir),
        "tiles": tiles,
        "split_file": str(split_file),
        "thesis_clearcut_file": str(thesis_clearcut_file),
        "max_pixels_per_stand": max_pixels_per_stand,
        "seed": seed,
        "counts": counts,
    }
    (partial / META_FILENAME).write_text(json.dumps(meta, indent=2))
    if not keep_pieces:
        shutil.rmtree(pieces_dir)
    partial.rename(output_dir)
    print(f"saved {output_dir}")
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pixel-dir", type=Path, default=PIXEL_DIR)
    parser.add_argument("--split-file", type=Path, default=SPLIT_FILE)
    parser.add_argument(
        "--thesis-clearcut-file", type=Path, default=THESIS_CLEARCUT_FILE
    )
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--max-pixels-per-stand",
        type=int,
        help="cap the training pixels of each stand (val and test are never capped)",
    )
    parser.add_argument("--seed", type=int, default=0, help="seed for the per-stand cap")
    parser.add_argument(
        "--keep-pieces",
        action="store_true",
        help=f"keep the per-tile files of step 1 in {PIECES_DIRNAME}/{{train,val,test}}/",
    )
    args = parser.parse_args()
    split_pixels(
        args.pixel_dir,
        args.split_file,
        args.output_dir,
        thesis_clearcut_file=args.thesis_clearcut_file,
        max_pixels_per_stand=args.max_pixels_per_stand,
        seed=args.seed,
        keep_pieces=args.keep_pieces,
    )


if __name__ == "__main__":
    main()
