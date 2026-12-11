import importlib.util
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from tree_species.data.pixels import BANDS, S1_BANDS, load_pixel_tiles
from tree_species.features.pixels import BandScaler, encode_pixels

REPO_ROOT = Path(__file__).resolve().parents[1]
DATES = ("2025-06-10", "2025-06-20")
TRANSFORM = from_origin(500_000, 6_500_100, 10, 10)  # 10 x 10 pixels, EPSG:3301
NODATA = -9999.0


def _extract_module():
    path = REPO_ROOT / "src" / "preproccessing" / "filter_and_annotate_pixels.py"
    spec = importlib.util.spec_from_file_location("filter_and_annotate_pixels", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_stack(folder: Path, prefix: str, bands: tuple[str, ...], values: dict) -> None:
    folder.mkdir(parents=True)
    pd.DataFrame({"band_index": range(1, len(bands) + 1), "band_name": bands}).to_csv(
        folder / "band_order.csv", index=False
    )
    for date in DATES:
        data = np.full((len(bands), 10, 10), values[date], dtype=np.float32)
        profile = {
            "driver": "GTiff",
            "width": 10,
            "height": 10,
            "count": len(bands),
            "dtype": "float32",
            "crs": "EPSG:3301",
            "transform": TRANSFORM,
            "nodata": NODATA,
        }
        with rasterio.open(folder / f"{prefix}_{date}.tif", "w", **profile) as dst:
            dst.write(data)


def _inputs(tmp_path: Path) -> dict:
    # Sentinel-2 is all cloudy on the second date, Sentinel-1 has data on both
    _write_stack(tmp_path / "s2", "pixel_stack", BANDS, {DATES[0]: 0.1, DATES[1]: NODATA})
    _write_stack(tmp_path / "s1", "s1_stack", S1_BANDS, {DATES[0]: -12.0, DATES[1]: -14.0})
    stands = gpd.GeoDataFrame(
        {"id_left": [1], "peapuuliik": ["MA"]},
        geometry=[box(500_020, 6_500_020, 500_080, 6_500_080)],
        crs="EPSG:3301",
    )
    stands.to_file(tmp_path / "stands.gpkg")
    pd.DataFrame({"id": [999]}).to_csv(tmp_path / "clearcuts.csv", index=False)
    return {
        "raster_dir": tmp_path / "s2",
        "stand_file": tmp_path / "stands.gpkg",
        "clearcut_file": tmp_path / "clearcuts.csv",
        "edge_buffer_m": 0,
    }


def test_extraction_appends_sentinel1_and_keeps_cloudy_dates(tmp_path):
    extract = _extract_module()
    inputs = _inputs(tmp_path)

    X, labels = extract.get_pilot_pixel_matrix_with_stands(
        **inputs, output_dir=tmp_path / "out_s1", s1_dir=tmp_path / "s1"
    )

    assert X.shape == (36, 2, len(BANDS) + len(S1_BANDS))
    assert np.isnan(X[:, 1, : len(BANDS)]).all()  # cloudy Sentinel-2 date kept for Sentinel-1
    np.testing.assert_allclose(X[:, :, len(BANDS) :], [[[-12, -12], [-14, -14]]] * 36)
    assert set(labels["id"]) == {1}
    bands = pd.read_csv(tmp_path / "out_s1" / "bands.csv")["band"].tolist()
    assert bands == list(BANDS + S1_BANDS)

    tiles = load_pixel_tiles(tmp_path, tiles=["out_s1"])
    assert tiles.bands == BANDS + S1_BANDS
    assert tiles.X.shape == X.shape


def test_extraction_without_sentinel1_is_unchanged(tmp_path):
    extract = _extract_module()
    X, _ = extract.get_pilot_pixel_matrix_with_stands(
        **_inputs(tmp_path), output_dir=tmp_path / "out_s2"
    )

    assert X.shape == (36, 1, len(BANDS))  # the all-cloudy date is dropped as before
    assert pd.read_csv(tmp_path / "out_s2" / "bands.csv")["band"].tolist() == list(BANDS)


def test_load_pixel_tiles_rejects_tiles_with_different_bands(tmp_path):
    extract = _extract_module()
    inputs = _inputs(tmp_path)
    extract.get_pilot_pixel_matrix_with_stands(**inputs, output_dir=tmp_path / "a")
    extract.get_pilot_pixel_matrix_with_stands(
        **inputs, output_dir=tmp_path / "b", s1_dir=tmp_path / "s1"
    )

    with pytest.raises(ValueError, match="different bands"):
        load_pixel_tiles(tmp_path, tiles=["a", "b"])


def test_encode_pixels_masks_each_band_separately():
    X = np.array([[[np.nan, np.nan, -12.0], [1.0, 2.0, -14.0]]], dtype=np.float32)
    scaler = BandScaler(mean=np.zeros(3, np.float32), std=np.ones(3, np.float32))

    encoded = encode_pixels(X, DATES, scaler)

    np.testing.assert_array_equal(encoded[0, :, :, 1], [[0, 0, 1], [1, 1, 1]])
    np.testing.assert_array_equal(encoded[0, 0, :, 0], [0, 0, -12])
