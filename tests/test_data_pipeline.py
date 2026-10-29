import pandas as pd
import pytest

from tree_species.data.loading import load_split_tables
from tree_species.features.extraction import (
    SIGNATURE_FEATURES,
    build_feature_splits,
    long_to_wide,
)

SPECTRAL_FEATURES = (
    "B2_mean",
    "B3_mean",
    "B4_mean",
    "B5_mean",
    "B6_mean",
    "B7_mean",
    "B8_mean",
    "B8A_mean",
    "B11_mean",
    "B12_mean",
    "NDVI_mean",
    "NDRE_mean",
    "NDMI_mean",
    "NBR_mean",
)


def _time_series(stand_id: int, target: str, split: str) -> pd.DataFrame:
    row = {
        "id": stand_id,
        "date_from": "2025-05-01T00:00:00Z",
        "target": target,
        "split": split,
        **{feature: 0.5 for feature in SPECTRAL_FEATURES},
    }
    return pd.DataFrame([row])


def test_load_split_tables_removes_clearcuts_and_preserves_splits(tmp_path):
    pd.DataFrame({"id": [2]}).to_csv(
        tmp_path / "stands_overlapping_clearcuts_over20pct.csv", index=False
    )
    for split, clean_id in zip(("train", "val", "test"), (1, 3, 4), strict=True):
        pd.concat(
            [_time_series(clean_id, "MA", split), _time_series(2, "KU", split)],
            ignore_index=True,
        ).to_csv(
            tmp_path / f"Subregion2_{split}_sentinel2_10day_timeseries.csv",
            index=False,
        )

    loaded = load_split_tables(tmp_path)

    assert set(loaded) == {"train", "val", "test"}
    assert [loaded[split]["id"].tolist() for split in ("train", "val", "test")] == [
        [1],
        [3],
        [4],
    ]
    assert all(frame["split"].eq(split).all() for split, frame in loaded.items())


def test_load_split_tables_rejects_stands_shared_between_splits(tmp_path):
    pd.DataFrame({"id": []}).to_csv(
        tmp_path / "stands_overlapping_clearcuts_over20pct.csv", index=False
    )
    for split in ("train", "val", "test"):
        _time_series(1, "MA", split).to_csv(
            tmp_path / f"Subregion2_{split}_sentinel2_10day_timeseries.csv",
            index=False,
        )

    with pytest.raises(ValueError, match="occur in both"):
        load_split_tables(tmp_path)


def test_long_to_wide_creates_one_row_per_stand_with_date_suffixes():
    observations = pd.concat(
        [
            _time_series(1, "MA", "train"),
            _time_series(1, "MA", "train").assign(date_from="2025-05-11T00:00:00Z"),
        ],
        ignore_index=True,
    )

    wide = long_to_wide(observations)

    assert len(wide) == 1
    assert "NDVI_mean_2025_05_01" in wide
    assert "NDVI_mean_2025_05_11" in wide
    assert wide.loc[0, "target"] == "MA"


def test_build_feature_splits_aligns_categories_and_adds_signatures():
    dates = (
        "2025-02-20T00:00:00Z",
        "2025-04-11T00:00:00Z",
        "2025-05-01T00:00:00Z",
        "2025-05-21T00:00:00Z",
        "2025-07-20T00:00:00Z",
        "2025-09-08T00:00:00Z",
        "2025-09-28T00:00:00Z",
        "2025-10-08T00:00:00Z",
        "2025-10-18T00:00:00Z",
    )
    splits = {
        split: pd.concat(
            [_time_series(index, "MA", split).assign(date_from=date) for date in dates],
            ignore_index=True,
        )
        for index, split in enumerate(("train", "val", "test"), start=1)
    }
    auxiliary = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "height_mean": [10.0, 12.0, 14.0],
            "height_median": [10.0, 12.0, 14.0],
            "height_std": [2.0, 3.0, 4.0],
            "height_min": [5.0, 6.0, 7.0],
            "height_max": [15.0, 18.0, 21.0],
            "soil_majority": [100, 200, None],
        }
    )

    prepared = build_feature_splits(splits, auxiliary)

    assert all(len(prepared[split].features) == 1 for split in splits)
    assert all(
        prepared[split].features.columns.equals(prepared["train"].features.columns)
        for split in splits
    )
    assert set(SIGNATURE_FEATURES).issubset(prepared["train"].features.columns)
    assert "soil_majority_100.0" in prepared["train"].features
    assert "soil_majority_200.0" in prepared["train"].features
    assert "soil_majority_MISSING" in prepared["train"].features
