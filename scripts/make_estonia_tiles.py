"""Build the download list of Sentinel-2 tiles that cover every labelled stand in Estonia.

Reads the partner's ``final_split_clean.gpkg`` (stands of all 8 subregions) and writes
``scripts/estonia_tiles.csv`` for ``download_sentinel2_tiles.py --tiles estonia``.

* Cells are 25 x 25 km on the partner's tiling grid (EPSG:3301), so pixels line up with
  the tiles that are already downloaded.
* Each tile is shrunk to the stands it holds plus a buffer and snapped to the 10 m grid,
  so sea and empty land cost no processing units.
* Stands whose centre lies in an already downloaded tile (``TILES`` in the download
  script) are skipped, so those areas are not paid for twice.
* Rows are sorted by the number of stands, so an interrupted run has the most labels.

Uses only the standard library (a GeoPackage is SQLite with an R-tree of bounding boxes)::

    python scripts/make_estonia_tiles.py path/to/final_split_clean.gpkg
"""

from __future__ import annotations

import argparse
import csv
import math
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_sentinel2_tiles import (  # noqa: E402
    ESTONIA_TILES_CSV,
    GRID_ORIGIN,
    GRID_STEP,
    PU_PER_PIXEL,
    RESOLUTION,
    TILES,
)

BUFFER_M = 100.0
RARE = ("HB", "LM")


def snap_down(value: float, origin: float) -> float:
    return origin + math.floor((value - origin) / RESOLUTION) * RESOLUTION


def snap_up(value: float, origin: float) -> float:
    return origin + math.ceil((value - origin) / RESOLUTION) * RESOLUTION


def inside(x: float, y: float, bbox: tuple[float, float, float, float]) -> bool:
    return bbox[0] <= x < bbox[2] and bbox[1] <= y < bbox[3]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("gpkg", type=Path)
    parser.add_argument("--out", type=Path, default=ESTONIA_TILES_CSV)
    args = parser.parse_args()

    con = sqlite3.connect(f"file:{args.gpkg}?mode=ro", uri=True)
    rows = con.execute(
        "SELECT r.minx, r.miny, r.maxx, r.maxy, f.target "
        "FROM rtree_final_split_clean_geom r JOIN final_split_clean f ON f.fid = r.id"
    ).fetchall()

    x0, y0 = GRID_ORIGIN
    cells: dict[tuple[int, int], dict] = defaultdict(
        lambda: {"bbox": [math.inf, math.inf, -math.inf, -math.inf], "stands": 0, "rare": 0}
    )
    skipped = 0
    for minx, miny, maxx, maxy, target in rows:
        cx, cy = (minx + maxx) / 2, (miny + maxy) / 2
        if any(inside(cx, cy, bbox) for bbox in TILES.values()):
            skipped += 1
            continue
        cell = cells[(math.floor((cx - x0) / GRID_STEP), math.floor((cy - y0) / GRID_STEP))]
        b = cell["bbox"]
        b[0], b[1] = min(b[0], minx), min(b[1], miny)
        b[2], b[3] = max(b[2], maxx), max(b[3], maxy)
        cell["stands"] += 1
        cell["rare"] += target in RARE

    tiles = []
    for (ix, iy), cell in cells.items():
        cell_minx, cell_miny = x0 + ix * GRID_STEP, y0 + iy * GRID_STEP
        b = cell["bbox"]
        bbox = (
            max(cell_minx, snap_down(b[0] - BUFFER_M, x0)),
            max(cell_miny, snap_down(b[1] - BUFFER_M, y0)),
            min(cell_minx + GRID_STEP, snap_up(b[2] + BUFFER_M, x0)),
            min(cell_miny + GRID_STEP, snap_up(b[3] + BUFFER_M, y0)),
        )
        name = f"e{int(cell_minx) // 1000}_n{int(cell_miny) // 1000}"
        pixels = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]) / RESOLUTION**2
        tiles.append((name, bbox, cell["stands"], cell["rare"], round(pixels * PU_PER_PIXEL)))
    tiles.sort(key=lambda t: -t[2])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["tile", "minx", "miny", "maxx", "maxy", "stands", "rare_stands", "est_pu"])
        for name, bbox, stands, rare, pu in tiles:
            writer.writerow([name, *(f"{v:.0f}" for v in bbox), stands, rare, pu])

    print(f"{len(rows)} stands, {skipped} already covered by downloaded tiles")
    print(f"{len(tiles)} tiles, about {sum(t[4] for t in tiles):,} PU -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
