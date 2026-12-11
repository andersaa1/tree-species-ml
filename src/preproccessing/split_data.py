import argparse
from pathlib import Path

import geopandas as gpd
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

# =========================
# CONFIG
# =========================
# Original (thesis) split: train / val / test per subregion, grouped by 5 km grid cell
ORIGINAL_SPLIT_FILE = DATA_DIR / "5_split" / "final_split_clean.gpkg"
# Thesis test set (Subregion2 test) + all other stands re-split 90/10 into train/val
VAL10_SPLIT_FILE = DATA_DIR / "5_split" / "final_split_val10.gpkg"
# Thesis test set removed, all other stands re-split 80/10/10 into train/val/test
NEW_TEST_SPLIT_FILE = DATA_DIR / "5_split" / "final_split_new_test.gpkg"
TEST_SUBREGION = "Subregion2"
VAL_SIZE = 0.1
TEST_SIZE = 0.1
ID_COL = "id_left"

# Stand file (tree species)
STANDS_FILE = DATA_DIR / "1_forest_register" / "puuliik_filt_pindala2.shp"

# Subregion folder (one shp file per subregion)
SUBREGION_FOLDER = DATA_DIR / "2_subregions"

# Output
OUTPUT_FILE = DATA_DIR / "processed" / "estonia_split.gpkg"

# Fields
TARGET_COL = "puuliigi_k"
PURITY_COL = "osakaal"
AREA_COL = "pindala"

# Filters
MIN_PURITY = 80
MIN_AREA = 1.0

GRID_SIZE = 5000
RANDOM_STATE = 42

# =========================
# FUNCTION: SPLIT
# =========================

def split_subregion(gdf, name):

    # filters
    gdf = gdf[
        (gdf[TARGET_COL].notna()) &
        (gdf[PURITY_COL] >= MIN_PURITY) &
        (gdf[AREA_COL] >= MIN_AREA)
    ].copy()

    if len(gdf) < 20:
        print(f"⚠ {name}: not enough data")
        return None

    # spatial group
    gdf_m = gdf.to_crs(3301)
    cent = gdf_m.geometry.centroid

    gdf_m["gx"] = (cent.x // GRID_SIZE).astype(int)
    gdf_m["gy"] = (cent.y // GRID_SIZE).astype(int)
    gdf_m["group"] = gdf_m["gx"].astype(str) + "_" + gdf_m["gy"].astype(str)

    # split
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=RANDOM_STATE)
    train_idx, temp_idx = next(gss1.split(gdf_m, groups=gdf_m["group"]))

    train = gdf_m.iloc[train_idx]
    temp = gdf_m.iloc[temp_idx]

    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=RANDOM_STATE)
    val_idx, test_idx = next(gss2.split(temp, groups=temp["group"]))

    val = temp.iloc[val_idx]
    test = temp.iloc[test_idx]

    train["dataset_split"] = "train"
    val["dataset_split"] = "val"
    test["dataset_split"] = "test"

    out = pd.concat([train, val, test])
    out = out.to_crs(gdf.crs)
    out["subregion"] = name

    print(f"\n{name}")
    print(out["dataset_split"].value_counts())

    return out


# =========================
# FUNCTIONS: KEEP TEST, RE-SPLIT TRAIN/VAL
# =========================

def assign_single_subregion(stands, subregion_folder=SUBREGION_FOLDER, id_col=ID_COL):
    """Keep one row per stand: the subregion that contains the stand's centroid.

    Stands are listed once for every subregion they intersect. Among those
    subregions, the one whose polygon contains the centroid is kept (first by
    name if several overlapping subregions contain it, or the first listed
    subregion if none does).
    """
    files = sorted(Path(subregion_folder).glob("*.shp"))
    if not files:
        raise FileNotFoundError(f"No subregion shapefiles (*.shp) in {subregion_folder}")
    subregions = pd.concat(
        gpd.read_file(f).to_crs(stands.crs).assign(subregion=f.stem)[["subregion", "geometry"]]
        for f in files
    )
    centroids = stands.drop_duplicates(id_col)[[id_col, "geometry"]].copy()
    centroids["geometry"] = centroids.geometry.centroid
    contains = gpd.sjoin(centroids, subregions, predicate="within")[[id_col, "subregion"]]
    contains["contains_centroid"] = True

    ranked = stands.merge(contains, on=[id_col, "subregion"], how="left")
    ranked["contains_centroid"] = ranked["contains_centroid"].fillna(False).astype(bool)
    ranked = ranked.sort_values(
        [id_col, "contains_centroid", "subregion"], ascending=[True, False, True]
    )
    keep = ranked.drop_duplicates(id_col)["_row"]
    return stands[stands["_row"].isin(keep)]


def get_test_split(
    original_file=ORIGINAL_SPLIT_FILE,
    output_file=VAL10_SPLIT_FILE,
    val_size=VAL_SIZE,
    test_subregion=TEST_SUBREGION,
    id_col=ID_COL,
):
    """Keep the thesis test set and split all other stands into train/val (90/10).

    1. The test rows of ``test_subregion`` in ``original_file`` are kept
       exactly as they are. This is the thesis test set.
    2. Every other row (train/val of all subregions, and the test rows of the
       other subregions) goes into the train/val pool. Rows whose stand is in
       the test set (through another, overlapping subregion) are removed, and
       so are all stands in a 5 km grid cell (``group``) that has test stands.
    3. The remaining stands get a single subregion each
       (see :func:`assign_single_subregion`).
    4. They are split into train/val over all of Estonia with GroupShuffleSplit
       on the 5 km grid cell (``group``), so no cell is in both train and val.
       ``val_size`` is the share of grid cells, so the share of stands is close
       to, but not exactly, 10 %.

    Clear-cut stands are not removed here; that is done later in preprocessing.
    """
    original = gpd.read_file(original_file)

    unknown = set(original["dataset_split"].unique()) - {"train", "val", "test"}
    if unknown:
        raise ValueError(f"{original_file} has unknown split values: {sorted(unknown)}")

    is_test = original["dataset_split"].eq("test") & original["subregion"].eq(test_subregion)
    if not is_test.any():
        raise ValueError(f"{original_file} has no test stands in {test_subregion!r}")
    test = original[is_test]
    train_val = original[~is_test].copy()

    in_test = train_val[id_col].isin(test[id_col])
    print(f"Test set: {len(test)} stands from {test_subregion}")
    print(f"Removed {in_test.sum()} train/val rows whose stand is in the test set")
    train_val = train_val[~in_test]

    in_test_cell = train_val["group"].isin(test["group"])
    print(
        f"Removed {train_val.loc[in_test_cell, id_col].nunique()} train/val stands "
        "in a grid cell that has test stands"
    )
    train_val = train_val[~in_test_cell].copy()

    train_val["_row"] = train_val.index
    n_rows = len(train_val)
    train_val = assign_single_subregion(train_val, id_col=id_col).drop(columns="_row")
    print(f"Removed {n_rows - len(train_val)} duplicate train/val rows (one subregion per stand)")

    gss = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=RANDOM_STATE)
    _, val_idx = next(gss.split(train_val, groups=train_val["group"]))
    train_val["dataset_split"] = "train"
    train_val.iloc[val_idx, train_val.columns.get_loc("dataset_split")] = "val"

    print(f"val share of train+val: {len(val_idx) / len(train_val):.1%}")

    out = gpd.GeoDataFrame(pd.concat([train_val, test]).sort_index(), crs=original.crs)
    out.to_file(output_file, driver="GPKG")

    print(f"\nSaved {output_file}")
    print(out["dataset_split"].value_counts())

    return out


def get_new_test_split(
    original_file=ORIGINAL_SPLIT_FILE,
    output_file=NEW_TEST_SPLIT_FILE,
    subregion_folder=SUBREGION_FOLDER,
    val_size=VAL_SIZE,
    test_size=TEST_SIZE,
    test_subregion=TEST_SUBREGION,
    id_col=ID_COL,
):
    """Remove the thesis test set and split all other stands into train/val/test (80/10/10).

    1. The test stands of ``test_subregion`` in ``original_file`` (the thesis
       test set) are removed, together with every stand in a 5 km grid cell
       (``group``) that has thesis test stands, so the thesis test set stays
       unseen and spatially separate from the new split.
    2. Each remaining stand keeps a single subregion
       (see :func:`assign_single_subregion`).
    3. They are split over all of Estonia with GroupShuffleSplit on the 5 km
       grid cell: first ``test_size`` of the cells become test, then
       ``val_size`` (as a share of all cells) of the rest become val. No cell is
       in two splits. The shares are of grid cells, so the shares of stands are
       close to, but not exactly, 80/10/10.

    Clear-cut stands are not removed here; that is done later in preprocessing.
    """
    output_file = Path(output_file)
    if output_file.exists():
        raise FileExistsError(f"{output_file} exists; delete it to rebuild")
    if not 0 < val_size < 1 or not 0 < test_size < 1 or val_size + test_size >= 1:
        raise ValueError("val_size and test_size must be in (0, 1) and sum to less than 1")

    original = gpd.read_file(original_file)

    unknown = set(original["dataset_split"].unique()) - {"train", "val", "test"}
    if unknown:
        raise ValueError(f"{original_file} has unknown split values: {sorted(unknown)}")

    is_thesis_test = original["dataset_split"].eq("test") & original["subregion"].eq(test_subregion)
    if not is_thesis_test.any():
        raise ValueError(f"{original_file} has no test stands in {test_subregion!r}")
    thesis_test = original[is_thesis_test]
    pool = original[~is_thesis_test].copy()
    print(f"Thesis test set: {thesis_test[id_col].nunique()} stands from {test_subregion} (removed)")

    in_thesis_test = pool[id_col].isin(thesis_test[id_col])
    print(f"Removed {in_thesis_test.sum()} rows whose stand is in the thesis test set")
    pool = pool[~in_thesis_test]

    in_thesis_cell = pool["group"].isin(thesis_test["group"])
    print(
        f"Removed {pool.loc[in_thesis_cell, id_col].nunique()} stands "
        "in a grid cell that has thesis test stands"
    )
    pool = pool[~in_thesis_cell].copy()

    pool["_row"] = pool.index
    n_rows = len(pool)
    pool = assign_single_subregion(
        pool, subregion_folder=subregion_folder, id_col=id_col
    ).drop(columns="_row")
    print(f"Removed {n_rows - len(pool)} duplicate rows (one subregion per stand)")

    pool["dataset_split"] = "train"
    split_col = pool.columns.get_loc("dataset_split")
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=RANDOM_STATE)
    rest_idx, test_idx = next(gss.split(pool, groups=pool["group"]))
    pool.iloc[test_idx, split_col] = "test"

    # val_size is a share of all stands, so rescale it to the share of the non-test rest
    rest = pool.iloc[rest_idx]
    gss = GroupShuffleSplit(
        n_splits=1, test_size=val_size / (1 - test_size), random_state=RANDOM_STATE
    )
    _, val_idx = next(gss.split(rest, groups=rest["group"]))
    pool.iloc[rest_idx[val_idx], split_col] = "val"

    shared = pool.groupby("group")["dataset_split"].nunique().gt(1)
    if shared.any():
        raise RuntimeError(f"{shared.sum()} grid cells are in more than one split")

    out = gpd.GeoDataFrame(pool.sort_index(), crs=original.crs)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    out.to_file(output_file, driver="GPKG")

    print(f"\nSaved {output_file}")
    counts = out["dataset_split"].value_counts().reindex(["train", "val", "test"])
    print(pd.DataFrame({"stands": counts, "share": (counts / counts.sum()).round(3)}))

    return out


# =========================
# MAIN
# =========================

def main():

    stands = gpd.read_file(STANDS_FILE)

    all_results = []

    sub_files = sorted(Path(SUBREGION_FOLDER).glob("*.shp"))

    for sub_file in sub_files:
        print(f"\n=== {sub_file.name} ===")

        subregion = gpd.read_file(sub_file)

        # same CRS
        if stands.crs != subregion.crs:
            subregion = subregion.to_crs(stands.crs)

        # clip stands into subregion
        stands_sub = gpd.sjoin(stands, subregion, predicate="intersects")

        if len(stands_sub) == 0:
            print("⚠ empty subregion")
            continue

        result = split_subregion(stands_sub, sub_file.stem)

        if result is not None:
            all_results.append(result)

    final = pd.concat(all_results)

    final.to_file(OUTPUT_FILE, driver="GPKG")

    print("\nDONE")
    print(final["dataset_split"].value_counts())

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--from-original",
        action="store_true",
        help=f"keep the {TEST_SUBREGION} test set of {ORIGINAL_SPLIT_FILE.name} and split all other stands into train/val 90/10",
    )
    mode.add_argument(
        "--new-test",
        action="store_true",
        help=f"remove the {TEST_SUBREGION} test set of {ORIGINAL_SPLIT_FILE.name} and split all other stands into train/val/test 80/10/10",
    )
    parser.add_argument(
        "--original-file", type=Path, default=ORIGINAL_SPLIT_FILE,
        help="thesis split file (--new-test only)",
    )
    parser.add_argument(
        "--subregion-folder", type=Path, default=SUBREGION_FOLDER,
        help="folder of the Subregion*.shp files (--new-test only)",
    )
    parser.add_argument(
        "--output", type=Path, default=NEW_TEST_SPLIT_FILE,
        help="output split file (--new-test only)",
    )
    args = parser.parse_args()
    if args.from_original:
        get_test_split()
    elif args.new_test:
        get_new_test_split(args.original_file, args.output, args.subregion_folder)
    else:
        main()
