"""Create reproducible train/validation/test splits by spatial grid cell."""

from collections.abc import Mapping
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

SPLIT_NAMES = ("train", "val", "test")


def load_reference_splits(
    split_file: str | Path | gpd.GeoDataFrame,
    *,
    subregion: str | None = "Subregion2",
    id_column: str = "id_left",
) -> Mapping[str, gpd.GeoDataFrame]:
    """Load the thesis stand assignments from ``final_split_clean.gpkg``.

    Use these assignments when comparing a model with the thesis results.

    Args:
        split_file: Path to the thesis split GeoPackage or its GeoDataFrame.
        subregion: Region whose independent thesis split should be loaded, or
            ``None`` to load every row of a file that holds one split for all of
            Estonia (each stand once), such as ``final_split_val10.gpkg``.
        id_column: Stand ID field in the split file (``id_left`` by default).

    Returns:
        A mapping with the thesis-assigned ``train``, ``val``, and ``test``
        GeoDataFrames, retaining their reference group and split columns.

    Raises:
        ValueError: If required columns are missing, IDs or assignments are
            invalid, or a grid group spans multiple splits within the region.
    """
    required = {id_column, "subregion", "group", "dataset_split"}
    if isinstance(split_file, gpd.GeoDataFrame):
        reference = split_file.copy()
    else:
        reference = gpd.read_file(split_file, columns=sorted(required))

    missing = required.difference(reference.columns)
    if missing:
        raise ValueError(f"Reference split is missing columns: {', '.join(sorted(missing))}")

    where = "the split file" if subregion is None else repr(subregion)
    if subregion is not None:
        reference = reference.loc[reference["subregion"].eq(subregion)].copy()
    if reference.empty:
        raise ValueError(f"Reference split contains no stands for {where}")
    if reference[id_column].isna().any():
        raise ValueError(f"Reference split contains missing values in {id_column!r}")
    if reference[id_column].duplicated().any():
        raise ValueError(f"Reference split contains duplicate stand IDs in {where}")
    if reference["group"].isna().any() or reference["dataset_split"].isna().any():
        raise ValueError("Reference split contains missing grid groups or split assignments")

    unexpected_splits = set(reference["dataset_split"].unique()).difference(SPLIT_NAMES)
    if unexpected_splits:
        raise ValueError(
            f"Reference split contains unknown assignments: {sorted(unexpected_splits)}"
        )

    splits_per_group = reference.groupby("group")["dataset_split"].nunique()
    if splits_per_group.gt(1).any():
        raise ValueError(f"Reference grid groups span multiple splits in {where}")

    return {
        split_name: reference.loc[reference["dataset_split"].eq(split_name)]
        .copy()
        .reset_index(drop=True)
        for split_name in SPLIT_NAMES
    }


def create_spatial_splits(
    stands: gpd.GeoDataFrame,
    *,
    id_column: str = "id",
    grid_size_m: float = 5_000,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
) -> Mapping[str, gpd.GeoDataFrame]:
    """Create a new split by assigning complete 5 km grid cells.

    Grid cells are computed from each stand's centroid in projected CRS
    coordinates. GroupShuffleSplit partitions the cells (not individual stands)
    into approximately 70/15/15 percent splits. The returned GeoDataFrames
    include ``gx``, ``gy``, ``group``, and ``dataset_split`` columns.

    This creates a new random assignment and will not reproduce the thesis
    split. Use :func:`load_reference_splits` for thesis model comparisons.

    Args:
        stands: One polygon row per stand, with a projected CRS.
        id_column: Column identifying each stand. IDs must be non-null and unique.
        grid_size_m: Width and height of each square grid cell, in meters.
        val_size: Fraction of all cells assigned to validation.
        test_size: Fraction of all cells assigned to test.
        random_state: Seed controlling reproducible cell assignment.

    Returns:
        A mapping with ``train``, ``val``, and ``test`` GeoDataFrames.

    Raises:
        ValueError: If the input, CRS, grid size, split fractions, or available
            number of grid cells cannot support a valid split.
    """
    if not isinstance(stands, gpd.GeoDataFrame):
        raise TypeError("stands must be a GeoDataFrame")
    if stands.crs is None or not stands.crs.is_projected:
        raise ValueError("stands must use a projected CRS")
    if not stands.crs.axis_info:
        raise ValueError("The projected CRS must define linear units")
    meters_per_unit = stands.crs.axis_info[0].unit_conversion_factor
    if meters_per_unit is None or not np.isfinite(meters_per_unit) or meters_per_unit <= 0:
        raise ValueError("The projected CRS must define valid linear units")
    if not np.isfinite(grid_size_m) or grid_size_m <= 0:
        raise ValueError("grid_size_m must be a positive finite number")
    if not np.isfinite(val_size) or not np.isfinite(test_size):
        raise ValueError("val_size and test_size must be finite numbers")
    if val_size <= 0 or test_size <= 0 or val_size + test_size >= 1:
        raise ValueError("val_size and test_size must be positive and sum to less than 1")
    if id_column not in stands.columns:
        raise ValueError(f"stands is missing the ID column {id_column!r}")
    if stands.empty:
        raise ValueError("stands must contain at least one row")
    if stands[id_column].isna().any():
        raise ValueError(f"stands contains missing values in {id_column!r}")
    if stands[id_column].duplicated().any():
        raise ValueError(f"{id_column!r} must identify unique stands")
    if stands.geometry.isna().any() or stands.geometry.is_empty.any():
        raise ValueError("stands contains missing or empty geometries")

    centroids = stands.geometry.centroid
    centroid_x = centroids.x.to_numpy() * meters_per_unit
    centroid_y = centroids.y.to_numpy() * meters_per_unit
    if not np.isfinite(centroid_x).all() or not np.isfinite(centroid_y).all():
        raise ValueError("stand centroids must have finite coordinates")

    result = stands.copy()
    result["gx"] = np.floor(centroid_x / grid_size_m).astype("int64")
    result["gy"] = np.floor(centroid_y / grid_size_m).astype("int64")
    result["group"] = result["gx"].astype(str) + "_" + result["gy"].astype(str)

    unique_groups = pd.DataFrame({"group": result["group"].drop_duplicates().to_numpy()})
    if len(unique_groups) < len(SPLIT_NAMES):
        raise ValueError("At least three distinct spatial grid cells are required")

    train_val_indices, test_indices = next(
        GroupShuffleSplit(
            n_splits=1,
            test_size=test_size,
            random_state=random_state,
        ).split(unique_groups, groups=unique_groups["group"])
    )
    train_val_groups = unique_groups.iloc[train_val_indices]
    train_indices, val_indices = next(
        GroupShuffleSplit(
            n_splits=1,
            test_size=val_size / (1 - test_size),
            random_state=random_state,
        ).split(train_val_groups, groups=train_val_groups["group"])
    )

    assignments = pd.Series(index=unique_groups.index, dtype="object")
    assignments.iloc[test_indices] = "test"
    assignments.loc[train_val_groups.iloc[val_indices].index] = "val"
    assignments.loc[train_val_groups.iloc[train_indices].index] = "train"
    result["dataset_split"] = result["group"].map(
        dict(zip(unique_groups["group"], assignments, strict=True))
    )

    return {
        split_name: result.loc[result["dataset_split"].eq(split_name)].copy().reset_index(drop=True)
        for split_name in SPLIT_NAMES
    }
