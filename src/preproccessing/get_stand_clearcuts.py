"""List the forest stands that overlap clear-cuts by more than a threshold share of their area.

Same rule as the thesis (partner's scripts/clearcut_overlap.py): the overlap of a stand is the
summed area of its intersections with every clear-cut polygon, and stands above 20 % are
removed. Works on any stand file, so it can produce the list for the whole of Estonia instead of
Subregion 2 only. Writes a CSV with the columns of
data/4_feature_tables/stands_overlapping_clearcuts_over20pct.csv, which
filter_and_annotate_pixels.py reads with --clearcut-file.
"""

import argparse
from pathlib import Path

import geopandas as gpd
import pandas as pd
import shapely

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
STAND_FILE = DATA_DIR / "1_forest_register" / "puuliik_filt_pindala2.shp"
CLEARCUT_FILE = (
    DATA_DIR / "external" / "EestiLRjaan2025_kuni_veebr2026" / "EestiLRjaan2025_kuni_veebr2026.shp"
)


def stand_clearcut_overlap(
    stands: gpd.GeoDataFrame, cuts: gpd.GeoDataFrame
) -> pd.DataFrame:
    """id, peapuuliik, stand area, overlap area and overlap percentage of every stand."""
    cuts = cuts.to_crs(stands.crs)
    # buffer(0) repairs invalid polygons, as in the thesis script
    stand_geoms = stands.geometry.buffer(0).values
    cut_geoms = cuts.geometry.buffer(0).values

    stand_idx, cut_idx = cuts.sindex.query(stand_geoms, predicate="intersects")
    pair_area = shapely.area(shapely.intersection(stand_geoms[stand_idx], cut_geoms[cut_idx]))
    overlap = pd.Series(pair_area).groupby(stand_idx).sum()

    result = pd.DataFrame(
        {
            "id": stands["id"].values,
            "peapuuliik": stands["peapuuliik"].values,
            "stand_area_m2": shapely.area(stand_geoms),
        }
    )
    result["overlap_area_m2"] = overlap.reindex(range(len(result)), fill_value=0.0).values
    result["overlap_pct"] = result["overlap_area_m2"] / result["stand_area_m2"] * 100
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--stand-file", type=Path, default=STAND_FILE)
    parser.add_argument(
        "--clearcut-files",
        type=Path,
        nargs="+",
        default=[CLEARCUT_FILE],
        help="one or more clear-cut polygon layers; the thesis used only the 2025-2026 one",
    )
    parser.add_argument("--threshold-pct", type=float, default=20.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    stands = gpd.read_file(args.stand_file).rename(columns={"id_left": "id"})
    stands = stands[~stands.geometry.is_empty].reset_index(drop=True)
    cuts = pd.concat(
        [gpd.read_file(f)[["geometry"]].to_crs(stands.crs) for f in args.clearcut_files],
        ignore_index=True,
    )
    cuts = gpd.GeoDataFrame(cuts, crs=stands.crs)
    cuts = cuts[~cuts.geometry.is_empty].reset_index(drop=True)
    print(f"stands: {len(stands):,}, clear-cut polygons: {len(cuts):,}")

    result = stand_clearcut_overlap(stands, cuts)
    bad = result[result["overlap_pct"] > args.threshold_pct]
    bad = bad.sort_values("overlap_pct", ascending=False)
    print(f"stands overlapping clear-cuts by more than {args.threshold_pct:g} %: {len(bad):,}")
    print(bad["peapuuliik"].value_counts().to_string())

    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_name(args.output.name + ".partial")
    bad.to_csv(partial, index=False, encoding="utf-8-sig")
    partial.replace(args.output)  # a file at --output is always complete
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
