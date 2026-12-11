import numpy as np
import pandas as pd

from tree_species.data.pixels import load_pixel_tiles


def _write_tile(tile_dir, ids, xs, dates, value):
    tile_dir.mkdir()
    np.save(tile_dir / "stand_pixels.npy", np.full((len(ids), len(dates), 14), value, "float32"))
    pd.DataFrame(
        {"id": ids, "target": "MA", "row": 0, "col": 0, "x": xs, "y": 0.0}
    ).to_csv(tile_dir / "pixel_labels.csv", index=False)
    pd.DataFrame({"date": dates}).to_csv(tile_dir / "dates.csv", index=False)


def test_load_pixel_tiles_keeps_pixels_of_overlapping_tiles_once(tmp_path):
    _write_tile(tmp_path / "a", [1, 1, 2], [5.0, 15.0, 25.0], ["2025-01-01", "2025-02-01"], 1)
    # (2, 25) and (1, 15) were already extracted from tile a
    _write_tile(tmp_path / "b", [2, 3, 1], [25.0, 35.0, 15.0], ["2025-02-01", "2025-03-01"], 2)

    pixels = load_pixel_tiles(tmp_path)

    assert pixels.dates == ("2025-01-01", "2025-02-01", "2025-03-01")
    assert list(zip(pixels.labels["id"], pixels.labels["x"], pixels.labels["tile"])) == [
        (1, 5.0, "a"),
        (1, 15.0, "a"),
        (2, 25.0, "a"),
        (3, 35.0, "b"),
    ]
    assert pixels.X.shape == (4, 3, 14)
    np.testing.assert_array_equal(pixels.X[:3, :2, 0], 1)
    assert np.isnan(pixels.X[:3, 2]).all()
    assert np.isnan(pixels.X[3, 0]).all()
    np.testing.assert_array_equal(pixels.X[3, 1:, 0], 2)
