"""Extract Sentinel-2 pixel time series inside forest stands and label them by main species.

With --s1-dir, the Sentinel-1 bands of the same tile (scripts/download_sentinel1_tiles.py, same
grid and dates) are appended after the Sentinel-2 bands of every date.
"""

import argparse
import glob
import os
import re
from pathlib import Path

import affine
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.coords import BoundingBox
from rasterio.crs import CRS
from rasterio.features import rasterize
from shapely.geometry import box

NODATA = -9999.0

# Paths are resolved from the repo root so the module works from any working directory
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
PILOT_RASTER_DIR = DATA_DIR / "pixel_stack_rasters_subregion2_pilot"
STAND_FILE = DATA_DIR / "1_forest_register" / "puuliik_filt_pindala2.shp"
CLEARCUT_FILE = DATA_DIR / "4_feature_tables" / "stands_overlapping_clearcuts_over20pct.csv"
OUTPUT_DIR = DATA_DIR / "processed"

SENTINEL2_BANDS = [
    {"id": "B01", "name": "Coastal Aerosol", "wavelength_nm": 443, "resolution_m": 60},
    {"id": "B02", "name": "Blue", "wavelength_nm": 490, "resolution_m": 10},
    {"id": "B03", "name": "Green", "wavelength_nm": 560, "resolution_m": 10},
    {"id": "B04", "name": "Red", "wavelength_nm": 665, "resolution_m": 10},
    {"id": "B05", "name": "Red Edge 1", "wavelength_nm": 705, "resolution_m": 20},
    {"id": "B06", "name": "Red Edge 2", "wavelength_nm": 740, "resolution_m": 20},
    {"id": "B07", "name": "Red Edge 3", "wavelength_nm": 783, "resolution_m": 20},
    {"id": "B08", "name": "NIR", "wavelength_nm": 842, "resolution_m": 10},
    {"id": "B08A", "name": "Narrow NIR", "wavelength_nm": 865, "resolution_m": 20},
    {"id": "B09", "name": "Water Vapor", "wavelength_nm": 945, "resolution_m": 60},
    {"id": "B10", "name": "Cirrus", "wavelength_nm": 1375, "resolution_m": 60},
    {"id": "B11", "name": "SWIR 1", "wavelength_nm": 1610, "resolution_m": 20},
    {"id": "B12", "name": "SWIR 2", "wavelength_nm": 2190, "resolution_m": 20},
]


def list_stacks(
    stack_dir: str | Path, prefix: str = "pixel_stack"
) -> tuple[list[str], list[str], list[str]]:
    """Stack files sorted by date, their dates, and the band names in file order."""
    files = sorted(glob.glob(os.path.join(stack_dir, f"{prefix}_*.tif")))
    dates = [re.search(r"(\d{4}-\d{2}-\d{2})", os.path.basename(f)).group(1) for f in files]
    bands = pd.read_csv(os.path.join(stack_dir, "band_order.csv"), encoding="utf-8-sig")
    return files, dates, bands.sort_values("band_index")["band_name"].tolist()


def read_pixels(files: list[str], rows: np.ndarray, cols: np.ndarray, n_bands: int) -> np.ndarray:
    """(N, T, B) float32 array of the given pixels over all dates, NaN where not clear."""
    X = np.empty((len(rows), len(files), n_bands), dtype=np.float32)
    for t, f in enumerate(files):
        with rasterio.open(f) as r:
            a = r.read()  # (B, H, W), one date at a time to keep memory down
        X[:, t, :] = a[:, rows, cols].T
        del a
    X[X == NODATA] = np.nan
    return X


def get_raster_metadata(
    file_name: str | Path,
) -> tuple[affine.Affine, tuple[int, int], BoundingBox, CRS | None]:
    """Transform, (height, width), bounds and CRS of a raster file."""
    with rasterio.open(file_name) as r:
        return r.transform, (r.height, r.width), r.bounds, r.crs


def load_stands(stand_file: str | Path, clearcut_file: str | Path) -> gpd.GeoDataFrame:
    """Stands of one subregion with clear-cut stands removed."""
    stands = gpd.read_file(stand_file).rename(columns={"id_left": "id"})
    cc = pd.read_csv(clearcut_file, encoding="utf-8-sig")
    removed = stands["id"].isin(cc["id"])
    print(f"stands in subregion: {len(stands):,}, overlapping a clear-cut: {removed.sum():,}")
    return stands[~removed].reset_index(drop=True)


def stand_pixels(
    stands: gpd.GeoDataFrame,
    transform: affine.Affine,
    shape: tuple[int, int],
    edge_buffer_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row, col and stand index of every pixel whose centre is inside a stand shrunk by
    edge_buffer_m."""
    geoms = stands.geometry.buffer(-edge_buffer_m) if edge_buffer_m else stands.geometry
    keep = ~geoms.is_empty
    # Burn stand index + 1 so that 0 can mean "no stand"
    shapes = ((g, i + 1) for i, g in zip(stands.index[keep], geoms[keep], strict=True))
    idx = rasterize(shapes, out_shape=shape, transform=transform, fill=0, dtype="int32")
    rows, cols = np.nonzero(idx)
    return rows, cols, idx[rows, cols] - 1


def sentinel1_files(
    s1_dir: str | Path, dates: list[str], s2_file: str
) -> tuple[list[str], list[str]]:
    """Sentinel-1 stack files for the given dates and their band names, checked against the
    Sentinel-2 grid."""
    files, s1_dates, bands = list_stacks(s1_dir, prefix="s1_stack")
    by_date = dict(zip(s1_dates, files, strict=True))
    missing = [d for d in dates if d not in by_date]
    if missing:
        raise ValueError(f"{s1_dir} has no Sentinel-1 stack for dates: {missing}")
    s2_transform, s2_shape = get_raster_metadata(s2_file)[:2]
    for d in dates:
        transform, shape = get_raster_metadata(by_date[d])[:2]
        # Tolerance for float rounding: t50 and t64 have a pixel size that is not a round number
        if shape != s2_shape or not transform.almost_equals(s2_transform, precision=1e-6):
            raise ValueError(f"{by_date[d]} is not on the grid of {s2_file}")
    return [by_date[d] for d in dates], bands


def get_pilot_pixel_matrix_with_stands(
    raster_dir: str | Path = PILOT_RASTER_DIR,
    stand_file: str | Path = STAND_FILE,
    clearcut_file: str | Path = CLEARCUT_FILE,
    edge_buffer_m: float = 20,
    output_dir: str | Path = OUTPUT_DIR,
    s1_dir: str | Path | None = None,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Pixel time series (N, T, B) of all stand pixels in the pilot raster plus their labels.

    With s1_dir, the Sentinel-1 bands of each date are appended after the Sentinel-2 bands.
    Dates with no observed pixel and pixels with no observed date are dropped; a cell counts
    as observed if any band has a value, so Sentinel-1 keeps dates that are cloudy in
    Sentinel-2. Results are also saved to output_dir as stand_pixels.npy, pixel_labels.csv,
    dates.csv (the T axis, which differs between tiles because dropped dates do) and bands.csv
    (the B axis).
    """
    files, dates, bands = list_stacks(raster_dir)
    transform, shape, bounds, crs = get_raster_metadata(files[0])
    if s1_dir is not None:
        s1_files, s1_bands = sentinel1_files(s1_dir, dates, files[0])

    stands = load_stands(stand_file, clearcut_file).to_crs(crs)
    stands = stands[stands.intersects(box(*bounds))].reset_index(drop=True)

    rows, cols, sid = stand_pixels(stands, transform, shape, edge_buffer_m)
    X = read_pixels(files, rows, cols, len(bands))
    if s1_dir is not None:
        X = np.concatenate([X, read_pixels(s1_files, rows, cols, len(s1_bands))], axis=2)
        bands = bands + s1_bands

    # Dates where no band of any stand pixel is observed carry no information. All Sentinel-2
    # bands share one cloud mask, so without Sentinel-1 this means all-cloudy dates.
    observed = ~np.isnan(X).all(axis=-1)
    keep_t = observed.any(axis=0)
    dropped = [d for d, k in zip(dates, keep_t, strict=True) if not k]
    print(f"dates: {len(dates)}, dropped as unobserved: {dropped}")
    X = X[:, keep_t]

    # Pixels that are never observed carry no information
    has_obs = observed[:, keep_t].any(axis=1)
    print(f"pixels with no observation (dropped): {(~has_obs).sum():,}")
    X, rows, cols, sid = X[has_obs], rows[has_obs], cols[has_obs], sid[has_obs]

    labels = pd.DataFrame(
        {
            "id": stands["id"].values[sid],
            "target": stands["peapuuliik"].values[sid],
            "row": rows,
            "col": cols,
        }
    )
    labels["x"], labels["y"] = rasterio.transform.xy(transform, rows, cols)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    labels.to_csv(output_dir / "pixel_labels.csv", index=False)
    pd.Series(np.array(dates)[keep_t], name="date").to_csv(output_dir / "dates.csv", index=False)
    pd.Series(bands, name="band").to_csv(output_dir / "bands.csv", index=False)
    np.save(output_dir / "stand_pixels.npy", X)
    return X, labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raster-dir", type=Path, default=PILOT_RASTER_DIR)
    parser.add_argument("--stand-file", type=Path, default=STAND_FILE)
    parser.add_argument("--clearcut-file", type=Path, default=CLEARCUT_FILE)
    parser.add_argument("--edge-buffer-m", type=float, default=20)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--s1-dir",
        type=Path,
        help="Sentinel-1 folder of the same tile (s1_stack_<date>.tif) to append its bands",
    )
    get_pilot_pixel_matrix_with_stands(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
