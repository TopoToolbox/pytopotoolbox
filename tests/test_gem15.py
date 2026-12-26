"""Tests for Google GEM-15 elevation data loading (load_gem15)."""
from __future__ import annotations

import os
import warnings

import numpy as np
import pytest
import rasterio
from rasterio.coords import BoundingBox
from rasterio.crs import CRS
from rasterio.transform import from_origin

from topotoolbox.gem15 import (
    _gem15_extent,
    _gem15_tiles,
    load_gem15,
)
from topotoolbox.grid_object import GridObject


def _write_mock_tile(
    base_dir,
    rel_path: str,
    data: np.ndarray,
    crs: CRS,
    transform,
    descriptions: tuple[str, ...] | None = None,
):
    """Write a synthetic single- or multi-band GeoTIFF at base_dir/rel_path."""
    full_path = os.path.join(base_dir, rel_path)
    os.makedirs(os.path.dirname(full_path), exist_ok=True)
    if data.ndim == 2:
        data = data[np.newaxis, :, :]
    count, height, width = data.shape
    with rasterio.open(
        full_path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=count,
        dtype=data.dtype,
        crs=crs,
        transform=transform,
        nodata=np.nan,
    ) as dst:
        dst.write(data)
        if descriptions:
            dst.descriptions = descriptions
    return full_path


def test_gem15_tiles_naming_and_ordering():
    # Positive coordinates: 10.5..10.7, 51.7..51.9 -> p50_p10/w10s51
    tiles = _gem15_tiles(10.5, 10.7, 51.7, 51.9, "dtm")
    assert tiles == ["p50_p10/w10s51/dtm/zall/mosaic.tif"]

    # Negative coordinates: -90.8..-90.2, -0.8..-0.2 -> m10_m100/wm91sm1
    tiles_neg = _gem15_tiles(-90.8, -90.2, -0.8, -0.2, "dsm_percentile_50")
    assert tiles_neg == ["m10_m100/wm91sm1/dsm/zall/mosaic.tif"]

    # Multi-tile: center tile must come first
    tiles_multi = _gem15_tiles(9.9, 10.6, 51.1, 51.4, "dtm")
    assert len(tiles_multi) == 2
    assert tiles_multi[0] == "p50_p10/w10s51/dtm/zall/mosaic.tif"
    assert tiles_multi[1] == "p50_p0/w9s51/dtm/zall/mosaic.tif"


def test_gem15_validation_errors():
    with pytest.raises(ValueError, match="layer"):
        load_gem15(xmin=10.5, xmax=10.6, ymin=51.7, ymax=51.8, layer="invalid")

    with pytest.raises(ValueError, match="buffer"):
        _gem15_extent(None, (10.5, 10.6, 51.7, 51.8), buffer=-0.1)

    with pytest.raises(ValueError, match="xmin"):
        _gem15_extent(None, (10.6, 10.5, 51.7, 51.8), buffer=0.0)

    with pytest.raises(ValueError, match="not both"):
        _gem15_extent(
            BoundingBox(10.5, 51.7, 10.6, 51.8),
            (10.5, 10.6, 51.7, 51.8),
            buffer=0.0,
        )

    with pytest.raises(TypeError, match="spatial object"):
        _gem15_extent(10.5, (None, None, None, None), buffer=0.0)

    with pytest.raises(ValueError, match="longitude and latitude"):
        _gem15_extent(None, (-200.0, 10.0, 50.0, 51.0), buffer=0.0)


def test_load_gem15_local_single_tile_and_layers(tmp_path):
    # Create a mock 15 m UTM 32N tile covering lon ~10.5..10.7, lat ~51.7..51.9
    crs = CRS.from_epsg(32632)
    # In EPSG:32632, (10.5, 51.9) is roughly (603000, 5751000)
    transform = from_origin(600000.0, 5755000.0, 15.0, 15.0)
    h, w = 2000, 2000

    dtm = np.full((h, w), 420.5, dtype=np.float32)
    _write_mock_tile(
        tmp_path,
        "p50_p10/w10s51/dtm/zall/mosaic.tif",
        dtm,
        crs,
        transform,
        descriptions=("dtm",),
    )

    dsm_stack = np.stack(
        [
            np.full((h, w), 430.0, dtype=np.float32),
            np.full((h, w), 425.0, dtype=np.float32),
            np.full((h, w), 428.0, dtype=np.float32),
            np.full((h, w), 435.0, dtype=np.float32),
            np.full((h, w), 2.5, dtype=np.float32),
        ],
        axis=0,
    )
    _write_mock_tile(
        tmp_path,
        "p50_p10/w10s51/dsm/zall/mosaic.tif",
        dsm_stack,
        crs,
        transform,
        descriptions=(
            "dsm",
            "dsm_percentile_5",
            "dsm_percentile_50",
            "dsm_percentile_95",
            "dsm_std",
        ),
    )

    out_tif = tmp_path / "out_dtm.tif"
    grid = load_gem15(
        xmin=10.55,
        xmax=10.60,
        ymin=51.75,
        ymax=51.80,
        layer="dtm",
        filename=out_tif,
        url=str(tmp_path),
    )
    assert isinstance(grid, GridObject)
    assert grid.cellsize == pytest.approx(15.0)
    assert grid.georef == crs
    assert grid.name == "dtm"
    assert out_tif.exists()
    valid = grid.z[np.isfinite(grid.z)]
    assert valid.size > 0
    assert np.allclose(valid, 420.5)

    # Test DSM std band selection
    grid_std = load_gem15(
        extent=BoundingBox(10.55, 51.75, 10.60, 51.80),
        layer="dsm_std",
        url=str(tmp_path),
    )
    valid_std = grid_std.z[np.isfinite(grid_std.z)]
    assert valid_std.size > 0
    assert np.allclose(valid_std, 2.5)

    # Test deriving extent from a GridObject
    grid_from_grid = load_gem15(extent=grid, url=str(tmp_path))
    assert grid_from_grid.georef == crs
    assert np.isfinite(grid_from_grid.z).any()


def test_load_gem15_missing_tiles_error(tmp_path):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(RuntimeError, match="No GEM-15 data found"):
            load_gem15(
                xmin=10.5,
                xmax=10.6,
                ymin=51.7,
                ymax=51.8,
                url=str(tmp_path),
            )
    assert len(caught) == 1
    assert "cannot be read" in str(caught[0].message)
