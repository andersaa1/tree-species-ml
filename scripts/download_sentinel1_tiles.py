"""Download Sentinel-1 backscatter stacks on the grid of already downloaded Sentinel-2 tiles.

For every Sentinel-2 tile folder (one holding ``band_order.csv`` and ``pixel_stack_*.tif``, as
written by ``download_sentinel2_tiles.py`` or the national-grid download), the bounds and size of
its first ``pixel_stack_*.tif`` are reused, so each Sentinel-1 pixel lines up 1:1 with a
Sentinel-2 pixel. Dates are the same 26 ten-day windows as Sentinel-2. Each tile/date is saved as
``<out-dir>/<tile>/s1_stack_<date>.tif`` (2 float32 bands, about 50 MB, ~1.3 GB per tile).

Bands, in dB: ``VV`` and ``VH``, terrain-corrected gamma0 (GAMMA0_TERRAIN, orthorectified with
the Copernicus 30 m DEM) from Sentinel-1 GRD, IW mode, dual polarisation, 10 m. All acquisitions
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
import sys
from pathlib import Path

import rasterio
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

EVALSCRIPT = """
//VERSION=3
function setup() {
  return {
    input: [{bands: ["VV", "VH", "dataMask"]}],
    output: {bands: 2, sampleType: "FLOAT32", nodataValue: -9999},
    mosaicking: "ORBIT"
  };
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
    return [-9999, -9999];
  }
  return [10 * Math.log(vv / n) / Math.LN10, 10 * Math.log(vh / n) / Math.LN10];
}
"""


def s2_tiles(s2_dir: Path) -> list[str]:
    """Sentinel-2 tile folders that have at least one downloaded date."""
    return sorted(
        p.name
        for p in s2_dir.iterdir()
        if p.is_dir() and (p / "band_order.csv").is_file() and any(p.glob("pixel_stack_*.tif"))
    )


def tile_grid(s2_tile_dir: Path) -> tuple[tuple[float, float, float, float], int, int]:
    """Bounds, width and height of the tile's Sentinel-2 rasters (EPSG:3301)."""
    first = sorted(s2_tile_dir.glob("pixel_stack_*.tif"))[0]
    with rasterio.open(first) as r:
        if r.crs is None or r.crs.to_epsg() != TARGET_EPSG:
            raise SystemExit(f"{first} is in {r.crs}, expected EPSG:{TARGET_EPSG}")
        return tuple(r.bounds), r.width, r.height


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
    parser.add_argument("--env-file", type=Path, default=REPO_ROOT / ".env")
    parser.add_argument("--list", action="store_true", help="print the tiles and exit")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    available = s2_tiles(args.s2_dir)
    tiles = available if args.tiles == ["all"] else args.tiles
    unknown = [t for t in tiles if t not in available]
    if unknown:
        raise SystemExit(f"No Sentinel-2 tile folder in {args.s2_dir} for: {unknown}")
    if args.list:
        for tile in tiles:
            bbox, width, height = tile_grid(args.s2_dir / tile)
            print(f"{tile:14} bbox={bbox} size={width}x{height} px")
        return 0

    accounts = load_accounts(args.env_file)
    print(f"{len(accounts)} CDSE account(s), {len(tiles)} tile(s), {len(DATES)} dates each")

    failed = []
    for tile in tiles:
        bbox, width, height = tile_grid(args.s2_dir / tile)
        tile_dir = args.out_dir / tile
        tile_dir.mkdir(parents=True, exist_ok=True)
        write_band_order(tile_dir)
        print(f"\n=== {tile} {bbox} {width}x{height} px -> {tile_dir}", flush=True)
        for i, date_str in enumerate(DATES, start=1):
            out_tif = tile_dir / f"s1_stack_{date_str}.tif"
            if out_tif.exists():
                print(f"[{i}/{len(DATES)}] {date_str} already downloaded")
                continue
            print(f"[{i}/{len(DATES)}] {date_str}", flush=True)
            try:
                payload = make_payload(bbox, width, height, date_str)
                download_date(accounts, payload, date_str, out_tif)
            except NoAccountsLeft:
                print("\nAll accounts are out of processing units. Add another account to")
                print("the env file or wait for the monthly reset, then rerun.")
                print("Finished dates are kept.")
                return 2
            except RuntimeError as error:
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
