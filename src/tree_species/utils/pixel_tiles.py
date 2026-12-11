"""Summarize the per-tile Sentinel-2 pixel arrays written by filter_and_annotate_pixels.py.

An inspection helper, not part of the training pipeline. From the repo root:

    python -m tree_species.utils.pixel_tiles

or in a notebook:

    from tree_species.utils import summarize_pixel_tiles
    summary = summarize_pixel_tiles("../data/processed/cnn2d_pixels", "../data/sentinel2_tiles")
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

# Paths are resolved from the repo root so the module works from any working directory
DATA_DIR = Path(__file__).resolve().parents[3] / "data"
PROCESSED_DIR = DATA_DIR / "processed" / "cnn2d_pixels"
RASTER_DIR = DATA_DIR / "sentinel2_tiles"

PIXEL_FILENAME = "stand_pixels.npy"
LABELS_FILENAME = "pixel_labels.csv"
DATES_FILENAME = "dates.csv"
PIXEL_SIZE_M = 10.0


def _tile_dirs(processed_dir: Path) -> list[Path]:
    """Tile folders under processed_dir, i.e. those holding a pixel array (skips logs/)."""
    tiles = sorted(p for p in processed_dir.iterdir() if (p / PIXEL_FILENAME).is_file())
    if not tiles:
        raise ValueError(f"No tile folders with {PIXEL_FILENAME} found in {processed_dir}")
    return tiles


def _raster_files(raster_dir: Path | None, tile: str) -> list[Path]:
    if raster_dir is None:
        return []
    return sorted((raster_dir / tile).glob("pixel_stack_*.tif"))


def _raster_dates(files: list[Path]) -> list[str]:
    return [re.search(r"(\d{4}-\d{2}-\d{2})", f.name).group(1) for f in files]


def _tile_bounds(
    rasters: list[Path], labels: pd.DataFrame
) -> tuple[tuple[float, float, float, float], str]:
    """(xmin, ymin, xmax, ymax) of the tile raster, or of the labelled pixels if no raster."""
    if rasters:
        with rasterio.open(rasters[0]) as r:
            return tuple(r.bounds), "raster"
    if labels.empty:
        return (np.nan, np.nan, np.nan, np.nan), "unknown"
    half = PIXEL_SIZE_M / 2
    return (
        labels["x"].min() - half,
        labels["y"].min() - half,
        labels["x"].max() + half,
        labels["y"].max() + half,
    ), "labelled pixels"


def summarize_pixel_tiles(
    processed_dir: str | Path = PROCESSED_DIR,
    raster_dir: str | Path | None = RASTER_DIR,
) -> pd.DataFrame:
    """Print and return an overview of every pixel tile in ``processed_dir``.

    ``processed_dir`` is ``data/processed/cnn2d_pixels``. ``raster_dir`` is
    ``data/sentinel2_tiles``; when the tile's rasters are there, the tile border and the
    planned dates are read from them. Otherwise the border is the extent of the labelled
    pixels and the planned dates are the union over all tiles.
    """
    processed_dir = Path(processed_dir)
    raster_dir = None if raster_dir is None else Path(raster_dir)
    tiles = _tile_dirs(processed_dir)

    dates = {
        t.name: pd.read_csv(t / DATES_FILENAME, encoding="utf-8-sig")["date"].tolist()
        for t in tiles
    }
    all_dates = sorted(set().union(*dates.values()))

    rows = []
    for tile_dir in tiles:
        tile = tile_dir.name
        X = np.load(tile_dir / PIXEL_FILENAME, mmap_mode="r")
        labels = pd.read_csv(tile_dir / LABELS_FILENAME, encoding="utf-8-sig")
        if len(labels) != X.shape[0]:
            raise ValueError(f"{tile}: {len(labels)} label rows for {X.shape[0]} pixels")
        if len(dates[tile]) != X.shape[1]:
            raise ValueError(f"{tile}: {len(dates[tile])} dates for {X.shape[1]} time steps")

        rasters = _raster_files(raster_dir, tile)
        (xmin, ymin, xmax, ymax), bounds_source = _tile_bounds(rasters, labels)
        planned = _raster_dates(rasters) or all_dates
        missing = sorted(set(planned).difference(dates[tile]))

        width_km, height_km = (xmax - xmin) / 1000, (ymax - ymin) / 1000
        print(f"=== {tile}")
        print(
            f"  border ({bounds_source}, EPSG:3301): x {xmin:,.0f} – {xmax:,.0f}, "
            f"y {ymin:,.0f} – {ymax:,.0f}  ({width_km:.1f} x {height_km:.1f} km)"
        )
        row = {
            "tile": tile,
            "xmin": xmin,
            "ymin": ymin,
            "xmax": xmax,
            "ymax": ymax,
            "bounds_source": bounds_source,
            "pixels": X.shape[0],
            "dates": X.shape[1],
            "bands": X.shape[2],
            "missing_dates": missing,
            "stands": labels["id"].nunique(),
        }
        # A tile without stands is saved with shape (0, 0, B)
        if X.shape[0] == 0:
            print("  no stands")
            rows.append(row)
            continue

        # Band 0 is Sentinel-2 B2 and all Sentinel-2 bands share one cloud mask (appended
        # Sentinel-1 bands are not cloudy), so the first band is enough
        cloudy_share = float(np.isnan(X[..., 0]).mean())
        pixels_per_stand = labels.groupby("id").size()
        per_class = labels.groupby("target").agg(stands=("id", "nunique"), pixels=("id", "size"))
        per_class = per_class.sort_values("pixels", ascending=False)

        print(
            f"  array: {X.shape} (pixels, dates, bands), {X.dtype}, {X.nbytes / 1e6:,.0f} MB, "
            f"{100 * cloudy_share:.1f}% cloudy cells"
        )
        print(
            f"  dates: {len(dates[tile])} of {len(planned)}, {dates[tile][0]} – {dates[tile][-1]}, "
            f"missing: {', '.join(missing) or 'none'}"
        )
        print(
            f"  stands: {len(pixels_per_stand):,}, pixels per stand: "
            f"min {pixels_per_stand.min()}, median {pixels_per_stand.median():.0f}, "
            f"max {pixels_per_stand.max()}"
        )
        print(
            "  classes (stands / pixels): "
            + ", ".join(f"{c} {r.stands:,}/{r.pixels:,}" for c, r in per_class.iterrows())
        )

        rows.append(
            {
                **row,
                "first_date": dates[tile][0],
                "last_date": dates[tile][-1],
                "cloudy_share": cloudy_share,
                **{f"stands_{c}": int(n) for c, n in per_class["stands"].items()},
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--raster-dir", type=Path, default=RASTER_DIR)
    summarize_pixel_tiles(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
