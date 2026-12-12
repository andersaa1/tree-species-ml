"""The coarse Sentinel-1 requests of scripts/download_sentinel1_tiles.py are written back exactly
on the Sentinel-2 grid."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

REPO_ROOT = Path(__file__).resolve().parents[1]
DATE = "2025-06-10"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def s1():
    # The script imports download_sentinel2_tiles from its own folder
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    try:
        return _load(
            "download_sentinel1_tiles", REPO_ROOT / "scripts" / "download_sentinel1_tiles.py"
        )
    finally:
        sys.path.remove(str(REPO_ROOT / "scripts"))


def _write_s2(folder: Path, width: int, height: int, pixel: float) -> dict:
    folder.mkdir(parents=True)
    grid = {
        "crs": rasterio.crs.CRS.from_epsg(3301),
        "transform": from_origin(500_000, 6_500_000, pixel, pixel),
        "width": width,
        "height": height,
    }
    with rasterio.open(
        folder / f"pixel_stack_{DATE}.tif", "w", driver="GTiff", dtype="float32", count=1, **grid
    ) as dst:
        dst.write(np.zeros((1, height, width), np.float32))
    return grid


@pytest.mark.parametrize("width,height", [(10, 8), (7, 5)])
def test_coarse_grid_covers_the_s2_grid_with_whole_pixels(s1, width, height):
    pixel = 9.9976  # t50 and t64 have a pixel size that is not a round number
    grid = {
        "transform": from_origin(500_000, 6_500_000, pixel, pixel),
        "width": width,
        "height": height,
    }
    (left, bottom, right, top), w, h = s1.coarse_grid(grid, 2)
    assert (w, h) == (-(-width // 2), -(-height // 2))
    assert (left, top) == (500_000, 6_500_000)
    assert right == pytest.approx(500_000 + 2 * w * pixel)
    assert bottom == pytest.approx(6_500_000 - 2 * h * pixel)
    # factor 1 is the Sentinel-2 grid itself
    assert s1.coarse_grid(grid, 1)[1:] == (width, height)


def test_to_s2_grid_decodes_repeats_and_crops(s1):
    raw = np.array(
        [[[-1234, s1.INT_NODATA], [-500, 0]], [[-2000, -2100], [s1.INT_NODATA, -1]]], np.int16
    )
    out = s1.to_s2_grid(raw, width=3, height=3, factor=2)
    assert out.shape == (2, 3, 3) and out.dtype == np.float32
    np.testing.assert_allclose(out[0, :2, :2], -12.34)
    np.testing.assert_array_equal(out[0, :2, 2], s1.NODATA)
    np.testing.assert_allclose(out[0, 2], [-5.0, -5.0, 0.0])
    np.testing.assert_allclose(out[1, 2], [s1.NODATA, s1.NODATA, -0.01])


def test_saved_file_is_on_the_s2_grid_and_passes_the_extraction_check(s1, tmp_path):
    grid = _write_s2(tmp_path / "s2" / "tile", width=7, height=5, pixel=9.9976)
    bbox, w, h = s1.coarse_grid(grid, 2)
    raw = np.arange(2 * h * w, dtype=np.int16).reshape(2, h, w) * -10
    raw[1, 0, 0] = s1.INT_NODATA
    raw_tif = tmp_path / "s1" / "tile" / f"s1_raw_{DATE}.tif"
    raw_tif.parent.mkdir(parents=True)
    s1.write_band_order(raw_tif.parent)
    with rasterio.open(
        raw_tif,
        "w",
        driver="GTiff",
        dtype="int16",
        count=2,
        width=w,
        height=h,
        crs=grid["crs"],
        transform=rasterio.transform.from_bounds(*bbox, w, h),
    ) as dst:
        dst.write(raw)

    out_tif = raw_tif.with_name(f"s1_stack_{DATE}.tif")
    s1.save_on_s2_grid(raw_tif, out_tif, grid, 2)

    assert not raw_tif.exists()
    with rasterio.open(out_tif) as r:
        assert (r.width, r.height, r.count, r.nodata) == (7, 5, 2, s1.NODATA)
        assert r.transform.almost_equals(grid["transform"], precision=1e-9)
        assert r.descriptions == ("VV", "VH")
        data = r.read()
    np.testing.assert_allclose(data[0, 3, 5], raw[0, 1, 2] / 100)
    assert data[1, 1, 1] == s1.NODATA and data[1, 0, 2] != s1.NODATA

    extract = _load(
        "filter_and_annotate_pixels",
        REPO_ROOT / "src" / "preproccessing" / "filter_and_annotate_pixels.py",
    )
    s2_file = str(tmp_path / "s2" / "tile" / f"pixel_stack_{DATE}.tif")
    files, bands = extract.sentinel1_files(out_tif.parent, [DATE], s2_file)
    assert files == [str(out_tif)] and list(bands) == ["VV", "VH"]


def test_payload_requests_int16_on_the_coarse_grid(s1):
    import json

    payload = json.loads(s1.make_payload((0, 0, 20, 20), 1250, 828, DATE))
    assert (payload["output"]["width"], payload["output"]["height"]) == (1250, 828)
    assert 'sampleType: "INT16"' in payload["evalscript"]
