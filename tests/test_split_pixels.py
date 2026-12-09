import importlib.util
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box

from tree_species.data.pixels import BANDS, LABEL_COLUMNS

_SPEC = importlib.util.spec_from_file_location(
    "split_pixels",
    Path(__file__).resolve().parents[1] / "src" / "preproccessing" / "split_pixels.py",
)
split_pixels_module = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(split_pixels_module)


def _write_inputs(tmp_path: Path) -> None:
    # Two stands per split; test stand 6 is on the clear-cut list
    ids = [1, 2, 3, 4, 5, 6]
    gpd.GeoDataFrame(
        {
            "id_left": ids,
            "subregion": "Subregion2",
            "group": ["g1", "g1", "g2", "g2", "g3", "g3"],
            "dataset_split": ["train", "train", "val", "val", "test", "test"],
            "target": ["MA", "KS", "MA", "KS", "MA", "KS"],
        },
        geometry=[box(i, 0, i + 1, 1) for i in ids],
        crs=3301,
    ).to_file(tmp_path / "split.gpkg")
    pd.DataFrame({"id": [6]}).to_csv(tmp_path / "clearcuts.csv", index=False)

    tile = tmp_path / "pixels" / "tile_a"
    tile.mkdir(parents=True)
    labels = pd.DataFrame({"id": np.repeat(ids, 3)})
    for column in LABEL_COLUMNS:
        if column != "id":
            labels[column] = np.arange(len(labels)) if column in ("row", "col", "x", "y") else "MA"
    labels.to_csv(tile / "pixel_labels.csv", index=False)
    rng = np.random.default_rng(0)
    np.save(tile / "stand_pixels.npy", rng.random((len(labels), 2, len(BANDS)), dtype=np.float32))
    pd.DataFrame({"date": ["2025-05-01", "2025-06-01"]}).to_csv(tile / "dates.csv", index=False)


def test_test_split_keeps_cohort_and_drops_clearcut_stands(tmp_path):
    _write_inputs(tmp_path)

    out = split_pixels_module.split_pixels(
        tmp_path / "pixels",
        tmp_path / "split.gpkg",
        tmp_path / "out",
        thesis_clearcut_file=tmp_path / "clearcuts.csv",
    )

    test_labels = pd.read_csv(out / "test_labels.csv")
    assert set(test_labels["id"]) == {5}
    manifest = pd.read_csv(out / "test_stands.csv")
    assert manifest["id"].tolist() == [5]
    assert manifest["has_usable_pixels"].tolist() == [True]
    counts = json.loads((out / "meta.json").read_text())["counts"]
    assert counts["test"]["evaluable_stands"] == 1
    assert counts["test"]["missing_pixel_stands"] == 0
    assert set(pd.read_csv(out / "train_labels.csv")["id"]) == {1, 2}
