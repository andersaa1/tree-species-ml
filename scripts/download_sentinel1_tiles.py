"""Download Sentinel-1 backscatter stacks on the grid of already downloaded Sentinel-2 tiles.

For every Sentinel-2 tile folder (one holding ``band_order.csv`` and ``pixel_stack_*.tif``, as
written by ``download_sentinel2_tiles.py`` or the national-grid download), the bounds and size of
its first ``pixel_stack_*.tif`` are reused, so each Sentinel-1 pixel lines up 1:1 with a
Sentinel-2 pixel. Dates are the same 26 ten-day windows as Sentinel-2. Each tile/date is saved as
``<out-dir>/<tile>/s1_stack_<date>.tif`` (2 float32 bands on the Sentinel-2 grid).

To save processing units (the CDSE free tier has 10,000 a month per account), each request asks
for a grid ``--factor`` times coarser (default 2, so 20 m, about the true resolution of IW GRD)
and for 16-bit integers (dB x 100) instead of float32. The result is repeated back onto the 10 m
Sentinel-2 grid (nearest neighbour) and saved as float32 dB, so the files line up 1:1 with
Sentinel-2 as before. ``--factor 1`` requests the full 10 m grid.

Bands, in dB: ``VV`` and ``VH``, terrain-corrected gamma0 (GAMMA0_TERRAIN, orthorectified with
the Copernicus 30 m DEM) from Sentinel-1 GRD, IW mode, dual polarisation. All acquisitions
in a window, ascending and descending orbits together, are averaged in linear power and then
converted to dB, which also lowers speckle. A pixel with no acquisition in the window is -9999,
the same nodata value as Sentinel-2. Sentinel-1 is not affected by clouds, so most windows have
data for every pixel.

Credentials, account switching, retries and ``.part`` files work as in
``download_sentinel2_tiles.py``. Orthorectification and terrain correction raise the processing
unit cost per request, so try one tile first and check the units used in the CDSE dashboard.

Needs rasterio (to read the Sentinel-2 grid), so run it with the project's venv. Examples::

    python scripts/download_sentinel1_tiles.py --list
    python scripts/download_sentinel1_tiles.py --tiles t49_pilot
    python scripts/download_sentinel1_tiles.py --tiles all \\
        --s2-dir /gpfs/.../data/sentinel2_tiles --out-dir /gpfs/.../data/sentinel1_tiles
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import rasterio
import rasterio.errors
from download_sentinel2_tiles import (
    DATES,
    REPO_ROOT,
    TARGET_EPSG,
    NoAccountsLeft,
    date_window,
    download_date,
    load_accounts,
)

BAND_NAMES = ("VV", "VH")
NODATA = -9999  # nodata of the saved files, as in Sentinel-2
INT_NODATA = -32768  # nodata of the 16-bit integers the Process API returns
SCALE = 100  # the Process API returns dB x SCALE, rounded

EVALSCRIPT = """
//VERSION=3
function setup() {
  return {
    input: [{bands: ["VV", "VH", "dataMask"]}],
    output: {bands: 2, sampleType: "INT16", nodataValue: -32768},
    mosaicking: "ORBIT"
  };
}

// dB x 100 as a 16-bit integer (0.01 dB steps); -32768 is nodata
function toInt(db) {
  return Math.max(-32767, Math.min(32767, Math.round(100 * db)));
}

// Mean of all acquisitions in the window, in linear power, then converted to dB
function evaluatePixel(samples) {
  let vv = 0, vh = 0, n = 0;
  for (const s of samples) {
    if (s.dataMask == 1 && s.VV > 0 && s.VH > 0) {
      vv += s.VV;
      vh += s.VH;
      n += 1;
    }
  }
  if (n == 0) {
    return [-32768, -32768];
  }
  return [toInt(10 * Math.log(vv / n) / Math.LN10), toInt(10 * Math.log(vh / n) / Math.LN10)];
}
"""


def s2_tiles(s2_dir: Path) -> list[str]:
    """Sentinel-2 tile folders that have at least one downloaded date."""
    return sorted(
        p.name
        for p in s2_dir.iterdir()
        if p.is_dir() and (p / "band_order.csv").is_file() and any(p.glob("pixel_stack_*.tif"))
    )


def tile_grid(s2_tile_dir: Path) -> dict:
    """Profile (crs, transform, width, height) of the tile's Sentinel-2 rasters (EPSG:3301)."""
    first = sorted(s2_tile_dir.glob("pixel_stack_*.tif"))[0]
    with rasterio.open(first) as r:
        if r.crs is None or r.crs.to_epsg() != TARGET_EPSG:
            raise SystemExit(f"{first} is in {r.crs}, expected EPSG:{TARGET_EPSG}")
        return {"crs": r.crs, "transform": r.transform, "width": r.width, "height": r.height}


def coarse_grid(grid: dict, factor: int) -> tuple[tuple[float, float, float, float], int, int]:
    """Bounds, width and height of a grid factor times coarser, aligned to the top-left corner.

    When the size does not divide by factor, the bounds grow by up to factor - 1 Sentinel-2
    pixels to the right and bottom, so every coarse pixel covers exactly factor x factor of them.
    """
    t = grid["transform"]
    width = math.ceil(grid["width"] / factor)
    height = math.ceil(grid["height"] / factor)
    left, top = t.c, t.f
    right = left + width * factor * t.a
    bottom = top + height * factor * t.e
    return (left, bottom, right, top), width, height


def to_s2_grid(raw: np.ndarray, width: int, height: int, factor: int) -> np.ndarray:
    """(2, h, w) int16 dB x SCALE on the coarse grid -> (2, height, width) float32 dB."""
    out = raw.astype(np.float32) / SCALE
    out[raw == INT_NODATA] = NODATA
    if factor > 1:
        out = out.repeat(factor, axis=1).repeat(factor, axis=2)
    if out.shape[1] < height or out.shape[2] < width:
        raise ValueError(f"grid {out.shape[1:]} is smaller than {(height, width)}")
    return out[:, :height, :width]


def save_on_s2_grid(raw_tif: Path, out_tif: Path, grid: dict, factor: int) -> None:
    """Write the downloaded coarse raster as float32 dB on the Sentinel-2 grid."""
    with rasterio.open(raw_tif) as r:
        raw = r.read()
    data = to_s2_grid(raw, grid["width"], grid["height"], factor)
    part = out_tif.with_suffix(".tif.part")
    profile = {
        "driver": "GTiff",
        "dtype": "float32",
        "count": len(BAND_NAMES),
        "nodata": NODATA,
        "compress": "deflate",
        "tiled": True,
        **grid,
    }
    with rasterio.open(part, "w", **profile) as dst:
        dst.write(data)
        for i, name in enumerate(BAND_NAMES, start=1):
            dst.set_band_description(i, name)
    part.replace(out_tif)
    raw_tif.unlink()


def make_payload(
    bbox: tuple[float, float, float, float], width: int, height: int, date_str: str
) -> bytes:
    start_time, end_time = date_window(date_str)
    payload = {
        "input": {
            "bounds": {
                "bbox": list(bbox),
                "properties": {"crs": f"http://www.opengis.net/def/crs/EPSG/0/{TARGET_EPSG}"},
            },
            "data": [
                {
                    "type": "sentinel-1-grd",
                    "dataFilter": {
                        "timeRange": {"from": start_time, "to": end_time},
                        "acquisitionMode": "IW",
                        "polarization": "DV",
                        "resolution": "HIGH",
                    },
                    "processing": {
                        "backCoeff": "GAMMA0_TERRAIN",
                        "orthorectify": True,
                        "demInstance": "COPERNICUS_30",
                    },
                }
            ],
        },
        "output": {
            "width": width,
            "height": height,
            "responses": [{"identifier": "default", "format": {"type": "image/tiff"}}],
        },
        "evalscript": EVALSCRIPT,
    }
    return json.dumps(payload).encode()


def write_band_order(tile_dir: Path) -> None:
    with (tile_dir / "band_order.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["band_index", "band_name"])
        writer.writerows(enumerate(BAND_NAMES, start=1))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tiles", nargs="+", default=["all"], help='tile names or "all"')
    parser.add_argument(
        "--s2-dir",
        type=Path,
        default=REPO_ROOT / "data" / "raw" / "sentinel2_tiles",
        help="folder of the Sentinel-2 tile folders whose grid is reused",
    )
    parser.add_argument(
        "--out-dir", type=Path, default=REPO_ROOT / "data" / "raw" / "sentinel1_tiles"
    )
    parser.add_argument(
        "--factor",
        type=int,
        default=2,
        help="request a grid this many times coarser than Sentinel-2 (2 = 20 m, 1 = 10 m)",
    )
    parser.add_argument("--env-file", type=Path, default=REPO_ROOT / ".env")
    parser.add_argument("--list", action="store_true", help="print the tiles and exit")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.factor < 1:
        raise SystemExit("--factor must be at least 1")
    available = s2_tiles(args.s2_dir)
    tiles = available if args.tiles == ["all"] else args.tiles
    unknown = [t for t in tiles if t not in available]
    if unknown:
        raise SystemExit(f"No Sentinel-2 tile folder in {args.s2_dir} for: {unknown}")
    if args.list:
        for tile in tiles:
            grid = tile_grid(args.s2_dir / tile)
            bbox, width, height = coarse_grid(grid, args.factor)
            print(
                f"{tile:14} {grid['width']}x{grid['height']} px, requested as {width}x{height}"
                f" px, bbox={bbox}"
            )
        return 0

    accounts = load_accounts(args.env_file)
    print(
        f"{len(accounts)} CDSE account(s), {len(tiles)} tile(s), {len(DATES)} dates each,"
        f" requested {args.factor}x coarser than Sentinel-2"
    )

    failed = []
    for tile in tiles:
        grid = tile_grid(args.s2_dir / tile)
        bbox, width, height = coarse_grid(grid, args.factor)
        tile_dir = args.out_dir / tile
        tile_dir.mkdir(parents=True, exist_ok=True)
        write_band_order(tile_dir)
        print(
            f"\n=== {tile} {grid['width']}x{grid['height']} px (requested {width}x{height})"
            f" -> {tile_dir}",
            flush=True,
        )
        for i, date_str in enumerate(DATES, start=1):
            out_tif = tile_dir / f"s1_stack_{date_str}.tif"
            if out_tif.exists():
                print(f"[{i}/{len(DATES)}] {date_str} already downloaded")
                continue
            print(f"[{i}/{len(DATES)}] {date_str}", flush=True)
            # The response is kept until it is converted, so a crash in between costs no units
            raw_tif = tile_dir / f"s1_raw_{date_str}.tif"
            try:
                if not raw_tif.exists():
                    payload = make_payload(bbox, width, height, date_str)
                    download_date(accounts, payload, date_str, raw_tif)
                save_on_s2_grid(raw_tif, out_tif, grid, args.factor)
            except NoAccountsLeft:
                print("\nAll accounts are out of processing units. Add another account to")
                print("the env file or wait for the monthly reset, then rerun.")
                print("Finished dates are kept.")
                return 2
            except (RuntimeError, ValueError, rasterio.errors.RasterioError) as error:
                print(f"  FAILED: {error}", flush=True)
                failed.append(f"{tile} {date_str}")

    if failed:
        print("\nFailed downloads (rerun the script to retry them):")
        print("\n".join(f"  {item}" for item in failed))
        return 1
    print("\nDone.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
