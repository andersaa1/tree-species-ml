"""Write one NDVI value per stand and date, for the popups of the web map.

Reads the per-tile pixel arrays (stand_pixels.npy, pixel_labels.csv, dates.csv in every tile
folder, as made for training) and writes a long CSV with columns id, date, ndvi: the median NDVI
of the stand's pixels on that date. Dates where fewer than --min-valid of the stand's pixels have
a value (clouds, shadows) are left out. Needs only numpy and pandas.

    python ndvi_export.py /gpfs/helios/projects/forest-species-ml26/data/processed/cnn2d_pixels_estonia stand_ndvi.csv

Then build the map with: node build.mjs ... --ndvi stand_ndvi.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

NDVI_BAND = 10  # band order B2 B3 B4 B5 B6 B7 B8 B8A B11 B12 NDVI NDRE NDMI NBR


def tile_ndvi(tile_dir: Path, min_valid: float) -> pd.DataFrame:
    X = np.load(tile_dir / "stand_pixels.npy", mmap_mode="r")
    labels = pd.read_csv(tile_dir / "pixel_labels.csv", encoding="utf-8-sig", usecols=["id"])
    dates = pd.read_csv(tile_dir / "dates.csv", encoding="utf-8-sig")["date"].astype(str).tolist()
    if X.ndim != 3 or X.shape[0] != len(labels) or X.shape[1] != len(dates):
        raise ValueError(f"{tile_dir}: array {X.shape} does not match {len(labels)} pixels and {len(dates)} dates")

    ndvi = np.array(X[:, :, NDVI_BAND], dtype=np.float32)  # a copy: the memory-mapped file is read-only
    ndvi[(ndvi == 0) | ~np.isfinite(ndvi)] = np.nan
    if np.nanmax(np.abs(ndvi)) > 1.5:  # stored as reflectance x 10000
        ndvi /= 10000

    ids = pd.to_numeric(labels["id"]).to_numpy()
    order = np.argsort(ids, kind="stable")
    stand_ids, starts = np.unique(ids[order], return_index=True)
    date_array = np.asarray([d[:10] for d in dates])
    rows = []
    for stand_id, pixels in zip(stand_ids, np.split(order, starts[1:]), strict=True):
        values = ndvi[pixels]
        valid = np.isfinite(values).mean(axis=0) >= min_valid
        if not valid.any():
            continue
        medians = np.nanmedian(values[:, valid], axis=0)
        rows.extend(zip([stand_id] * len(medians), date_array[valid], np.round(medians, 3)))
    return pd.DataFrame(rows, columns=["id", "date", "ndvi"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("processed_dir", type=Path, help="folder with one sub-folder per Sentinel-2 tile")
    parser.add_argument("out", type=Path, help="output CSV")
    parser.add_argument("--min-valid", type=float, default=0.5, help="share of the stand's pixels needed on a date")
    args = parser.parse_args()

    tiles = sorted(p for p in args.processed_dir.iterdir() if (p / "stand_pixels.npy").is_file())
    if not tiles:
        raise SystemExit(f"no tile folders with stand_pixels.npy in {args.processed_dir}")
    parts = []
    for i, tile in enumerate(tiles, 1):
        parts.append(tile_ndvi(tile, args.min_valid))
        print(f"[{i}/{len(tiles)}] {tile.name}: {parts[-1]['id'].nunique():,} stands")
    # a stand on two overlapping tiles can have the same date twice
    table = pd.concat(parts).groupby(["id", "date"], as_index=False)["ndvi"].mean().round(3)
    table["id"] = table["id"].astype("int64")
    table.to_csv(args.out, index=False)
    print(f"{table['id'].nunique():,} stands, {len(table):,} rows -> {args.out}")


if __name__ == "__main__":
    main()
