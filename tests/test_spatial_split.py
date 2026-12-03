import geopandas as gpd
import pytest
from shapely.geometry import box

from tree_species.split import create_spatial_splits, load_reference_splits


def _stands(cell_count: int = 30) -> gpd.GeoDataFrame:
    geometries = []
    ids = []
    for cell in range(cell_count):
        x = cell * 5_000
        geometries.append(box(x, 0, x + 100, 100))
        ids.append(cell)
    return gpd.GeoDataFrame({"id": ids}, geometry=geometries, crs="EPSG:3301")


def test_create_spatial_splits_assigns_each_grid_cell_to_one_split():
    stands = _stands()

    splits = create_spatial_splits(stands)

    assert set(splits) == {"train", "val", "test"}
    cell_splits = {split_name: set(frame["group"]) for split_name, frame in splits.items()}
    assert cell_splits["train"].isdisjoint(cell_splits["val"])
    assert cell_splits["train"].isdisjoint(cell_splits["test"])
    assert cell_splits["val"].isdisjoint(cell_splits["test"])
    assert set.union(*cell_splits.values()) == {f"{cell}_0" for cell in range(len(stands))}
    assert sum(map(len, cell_splits.values())) == len(stands)
    assert set(splits["test"]["dataset_split"]) == {"test"}


def test_create_spatial_splits_is_reproducible_and_does_not_mutate_input():
    stands = _stands()
    original_columns = stands.columns.tolist()

    first = create_spatial_splits(stands, random_state=7)
    second = create_spatial_splits(stands, random_state=7)

    assert {name: frame["id"].tolist() for name, frame in first.items()} == {
        name: frame["id"].tolist() for name, frame in second.items()
    }
    assert stands.columns.tolist() == original_columns


def test_create_spatial_splits_rejects_geographic_crs():
    stands = _stands().to_crs("EPSG:4326")

    with pytest.raises(ValueError, match="projected CRS"):
        create_spatial_splits(stands)


def test_create_spatial_splits_rejects_duplicate_stand_ids():
    stands = _stands()
    stands.loc[1, "id"] = stands.loc[0, "id"]

    with pytest.raises(ValueError, match="unique stands"):
        create_spatial_splits(stands)


def test_create_spatial_splits_rejects_invalid_split_fractions():
    with pytest.raises(ValueError, match="sum to less than 1"):
        create_spatial_splits(_stands(), val_size=0.5, test_size=0.5)


def test_load_reference_splits_preserves_assignments_and_groups():
    reference = gpd.GeoDataFrame(
        {
            "id_left": [1, 2, 3, 4],
            "subregion": ["Subregion2", "Subregion2", "Subregion2", "Subregion1"],
            "group": ["10_20", "10_20", "11_20", "10_20"],
            "dataset_split": ["train", "train", "test", "val"],
        },
        geometry=[box(i, 0, i + 1, 1) for i in range(4)],
        crs="EPSG:3301",
    )

    splits = load_reference_splits(reference)

    assert splits["train"]["id_left"].tolist() == [1, 2]
    assert splits["test"]["id_left"].tolist() == [3]
    assert splits["val"].empty
    assert splits["train"]["group"].nunique() == 1


def test_load_reference_splits_rejects_groups_crossing_splits():
    reference = gpd.GeoDataFrame(
        {
            "id_left": [1, 2],
            "subregion": ["Subregion2", "Subregion2"],
            "group": ["10_20", "10_20"],
            "dataset_split": ["train", "test"],
        },
        geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)],
        crs="EPSG:3301",
    )

    with pytest.raises(ValueError, match="span multiple splits"):
        load_reference_splits(reference)


def test_load_reference_splits_without_subregion_keeps_all_rows():
    reference = gpd.GeoDataFrame(
        {
            "id_left": [1, 2, 3, 4],
            "subregion": ["Subregion2", "Subregion1", "Subregion2", "Subregion5"],
            "group": ["10_20", "10_20", "11_20", "12_20"],
            "dataset_split": ["train", "train", "test", "val"],
        },
        geometry=[box(i, 0, i + 1, 1) for i in range(4)],
        crs="EPSG:3301",
    )

    splits = load_reference_splits(reference, subregion=None)

    assert splits["train"]["id_left"].tolist() == [1, 2]
    assert splits["val"]["id_left"].tolist() == [4]
    assert splits["test"]["id_left"].tolist() == [3]
