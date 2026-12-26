"""Download Google GEM-15 (Global Elevation Model, 15 m) data.

This module provides :func:`load_gem15`, which downloads elevation data from
Google's GEM-15 Cloud-Optimized GeoTIFF (COG) archive without requiring an
account or API key. It mirrors the behavior of ``get_gem15`` in
``topotoolboxr`` and ``readgem15`` in MATLAB's TopoToolbox.
"""
from __future__ import annotations

import math
import os
import warnings
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.coords import BoundingBox
from rasterio.enums import Resampling
from rasterio.errors import RasterioIOError
from rasterio.features import geometry_mask
from rasterio.transform import Affine, array_bounds
from rasterio.warp import reproject, transform_geom
from rasterio.windows import Window, from_bounds, transform as window_transform
from shapely.geometry import box as shapely_box, mapping, shape
from shapely.geometry.base import BaseGeometry

from .grid_object import GridObject
from .utils import write_tif

__all__ = ["load_gem15"]

DEFAULT_GEM15_URL = (
    "https://storage.googleapis.com/climate-and-sustainability/gem-15_v1.1.0"
)

_GEM15_LAYERS = {
    "dtm": 1,
    "dsm": 1,
    "dsm_percentile_5": 2,
    "dsm_percentile_50": 3,
    "dsm_percentile_95": 4,
    "dsm_std": 5,
}


def load_gem15(
    extent: (
        GridObject
        | gpd.GeoDataFrame
        | gpd.GeoSeries
        | BoundingBox
        | None
    ) = None,
    xmin: float | None = None,
    xmax: float | None = None,
    ymin: float | None = None,
    ymax: float | None = None,
    buffer: float = 0.0,
    layer: str = "dtm",
    filename: str | os.PathLike[str] | None = None,
    url: str = DEFAULT_GEM15_URL,
) -> GridObject:
    """Download Google GEM-15 elevation data as a :class:`GridObject`.

    ``load_gem15`` downloads elevation data from GEM-15, Google's near-global
    elevation models with a cell size of 15 m. The extent is given either by
    limits in longitude and latitude (WGS 84) or derived from a spatial object.
    No account or API key is required.

    GEM-15 is stored in 1 by 1 degree Cloud-Optimized GeoTIFF (COG) tiles, each
    in its local UTM zone. Only the required window of each tile is read. The
    returned :class:`GridObject` uses the coordinate reference system of the
    tile closest to the center of the extent; tiles from other UTM zones are
    reprojected to it with bilinear interpolation.

    Google labels the dataset as experimental. It is licensed under CC BY 4.0
    and requires the attribution "This dataset is produced by Google".

    Parameters
    ----------
    extent : GridObject | GeoDataFrame | GeoSeries | BoundingBox | None, optional
        Spatial object from which the extent is derived:

        - ``GridObject``: the extent of the grid (must have ``georef`` and
          ``bounds``),
        - ``geopandas.GeoDataFrame`` or ``geopandas.GeoSeries``: the bounding
          box of all geometries (must have a CRS),
        - ``rasterio.coords.BoundingBox``: interpreted directly in WGS 84
          longitude and latitude.

        If ``extent`` is given, ``xmin``, ``xmax``, ``ymin``, and ``ymax`` must
        not be used.
    xmin, xmax : float | None, optional
        Western and eastern limits of the extent (longitude in decimal degrees,
        WGS 84). Required, together with ``ymin`` and ``ymax``, if ``extent``
        is not given.
    ymin, ymax : float | None, optional
        Southern and northern limits of the extent (latitude in decimal
        degrees, WGS 84).
    buffer : float, optional
        Distance in decimal degrees by which the extent is enlarged on all
        sides. Defaults to ``0.0``.
    layer : str, optional
        The layer to download. One of:

        - ``"dtm"`` (default): digital terrain model (bare earth),
        - ``"dsm"``: digital surface model (includes buildings and vegetation),
        - ``"dsm_percentile_5"``, ``"dsm_percentile_50"``,
          ``"dsm_percentile_95"``: percentiles of surface elevations within
          each cell,
        - ``"dsm_std"``: standard deviation of surface elevations within each
          cell.
    filename : str | os.PathLike | None, optional
        Path to a GeoTIFF file (e.g., ``"dem.tif"``) to which the downloaded
        grid is written. An existing file is overwritten.
    url : str, optional
        Base URL or local directory containing the GEM-15 tile hierarchy.
        Defaults to version 1.1.0 on Google Cloud Storage.

    Returns
    -------
    GridObject
        A single-layer grid with a 15 m cell size in meters above the EGM2008
        geoid. Cells outside the requested extent or without data are ``NaN``.

    Raises
    ------
    ValueError
        If ``layer``, ``buffer``, ``extent``, or coordinate limits are invalid.
    RuntimeError
        If no GEM-15 tiles can be read for the requested extent.

    References
    ----------
    Batchu, V. V., Neumann, M., Li, T., Allen, B., Zhang, J., Van Arsdale, C.
    (2026): GEM-15: Global surface and terrain elevation models (15 meters)
    from sub-meter optical stereo imagery. EarthArXiv (preprint).
    https://doi.org/10.31223/X55N75

    Example
    -------
    >>> import topotoolbox
    >>> dem = topotoolbox.load_gem15(
    ...     xmin=10.5, xmax=10.7, ymin=51.7, ymax=51.9
    ... )  # doctest: +SKIP
    """
    if layer not in _GEM15_LAYERS:
        valid = ", ".join(repr(k) for k in _GEM15_LAYERS)
        raise ValueError(f"'layer' must be one of {valid}. Got {layer!r}.")

    xmin, xmax, ymin, ymax = _gem15_extent(
        extent, (xmin, xmax, ymin, ymax), buffer
    )

    is_remote = url.startswith(("http://", "https://"))
    base_url = url.rstrip("/")
    read_base = f"/vsicurl/{base_url}" if is_remote else base_url

    rel_paths = _gem15_tiles(xmin, xmax, ymin, ymax, layer)
    box_wgs84 = _densify_box(xmin, ymin, xmax, ymax)
    box_wgs84_geo = mapping(box_wgs84)

    env_opts = {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR"} if is_remote else {}

    dst_crs = None
    dst_transform: Affine | None = None
    dst_res: tuple[float, float] | None = None
    dst_height = 0
    dst_width = 0
    mosaic: np.ndarray | None = None
    tiles_read = 0

    with rasterio.Env(**env_opts):
        for rel in rel_paths:
            tile_path = f"{read_base}/{rel}"
            try:
                src = rasterio.open(tile_path)
            except RasterioIOError:
                warnings.warn(
                    f"Tile does not exist or cannot be read: {base_url}/{rel}",
                    stacklevel=2,
                )
                continue

            with src:
                band_idx = _gem15_band_index(src, layer)
                box_tile_geo = transform_geom(
                    "EPSG:4326", src.crs, box_wgs84_geo
                )
                box_tile = shape(box_tile_geo)
                b_left, b_bottom, b_right, b_top = box_tile.bounds

                if mosaic is None:
                    dst_crs = src.crs
                    dst_res = src.res
                    dst_transform, dst_width, dst_height = _align_template(
                        (b_left, b_bottom, b_right, b_top),
                        src.transform,
                    )
                    mosaic = np.full(
                        (dst_height, dst_width), np.nan, dtype=np.float32
                    )

                # Pad window by 4 cells for bilinear interpolation
                pad = 4.0 * src.res[0]
                raw_win = from_bounds(
                    b_left - pad,
                    b_bottom - pad,
                    b_right + pad,
                    b_top + pad,
                    transform=src.transform,
                )
                full_win = Window(0, 0, src.width, src.height)
                try:
                    win = raw_win.round_offsets().round_lengths().intersection(
                        full_win
                    )
                except rasterio.errors.WindowError:
                    continue

                if win.width <= 0 or win.height <= 0:
                    continue

                part = src.read(
                    band_idx,
                    window=win,
                    masked=True,
                    out_dtype=np.float32,
                ).filled(np.nan)
                part_transform = window_transform(win, src.transform)

                assert dst_transform is not None and dst_crs is not None
                if _is_same_grid(src.crs, part_transform, dst_crs, dst_transform):
                    _paste_aligned(mosaic, dst_transform, part, part_transform)
                else:
                    reproj = np.full(
                        (dst_height, dst_width), np.nan, dtype=np.float32
                    )
                    reproject(
                        source=part,
                        destination=reproj,
                        src_transform=part_transform,
                        src_crs=src.crs,
                        src_nodata=np.nan,
                        dst_transform=dst_transform,
                        dst_crs=dst_crs,
                        dst_nodata=np.nan,
                        resampling=Resampling.bilinear,
                    )
                    fill_mask = np.isnan(mosaic) & np.isfinite(reproj)
                    mosaic[fill_mask] = reproj[fill_mask]

                tiles_read += 1

    if tiles_read == 0 or mosaic is None or dst_transform is None or dst_res is None:
        raise RuntimeError(
            "No GEM-15 data found. Either there are no data for this extent, "
            "or the server cannot be reached."
        )

    # Mask cells outside the requested lon/lat extent
    box_dst_geo = transform_geom("EPSG:4326", dst_crs, box_wgs84_geo)
    outside = geometry_mask(
        [box_dst_geo],
        out_shape=(dst_height, dst_width),
        transform=dst_transform,
        invert=False,
        all_touched=False,
    )
    mosaic[outside] = np.nan

    grid = GridObject()
    grid.z = mosaic
    grid.cellsize = float(dst_res[0])
    grid.transform = dst_transform
    grid.georef = dst_crs
    grid.bounds = BoundingBox(
        *array_bounds(dst_height, dst_width, dst_transform)
    )
    grid.name = layer

    if filename is not None:
        out_path = os.fspath(filename)
        write_tif(grid, out_path)
        grid.path = out_path

    return grid


def _is_finite_number(val: Any) -> bool:
    return (
        isinstance(val, (int, float, np.number))
        and not isinstance(val, bool)
        and math.isfinite(float(val))
    )


def _gem15_extent(
    extent: Any,
    limits: tuple[float | None, float | None, float | None, float | None],
    buffer: float,
) -> tuple[float, float, float, float]:
    if not _is_finite_number(buffer) or float(buffer) < 0:
        raise ValueError("'buffer' must be a single non-negative number.")
    buf = float(buffer)

    if extent is None:
        if not all(_is_finite_number(v) for v in limits):
            raise ValueError(
                "'xmin', 'xmax', 'ymin', and 'ymax' must be finite numbers "
                "when 'extent' is not provided."
            )
        xmin, xmax, ymin, ymax = (float(v) for v in limits)  # type: ignore[arg-type]
        if xmin >= xmax or ymin >= ymax:
            raise ValueError(
                "'xmin' must be less than 'xmax', and 'ymin' less than 'ymax'."
            )
    else:
        if _is_finite_number(extent):
            raise TypeError(
                "'extent' must be a spatial object (GridObject, GeoDataFrame, "
                "GeoSeries, or BoundingBox). Pass coordinate limits as "
                "keyword arguments: load_gem15(xmin=..., xmax=..., ymin=..., ymax=...)."
            )
        if any(v is not None for v in limits):
            raise ValueError(
                "Use either 'extent' or 'xmin', 'xmax', 'ymin', and 'ymax', "
                "not both."
            )
        xmin, xmax, ymin, ymax = _lonlat_extent(extent)

    if xmin < -180.0 or xmax > 180.0 or ymin < -90.0 or ymax > 90.0:
        raise ValueError(
            "The extent must be given in degrees longitude and latitude."
        )

    xmin -= buf
    xmax += buf
    ymin -= buf
    ymax += buf

    if xmin >= xmax or ymin >= ymax:
        raise ValueError(
            "The extent has no area. Use 'buffer' to enlarge it."
        )

    return (
        max(xmin, -180.0),
        min(xmax, 180.0),
        max(ymin, -90.0),
        min(ymax, 90.0),
    )


def _lonlat_extent(obj: Any) -> tuple[float, float, float, float]:
    if isinstance(obj, BoundingBox):
        return (float(obj.left), float(obj.right), float(obj.bottom), float(obj.top))

    if isinstance(obj, GridObject):
        if obj.georef is None or obj.bounds is None:
            raise ValueError(
                "GridObject must have valid 'georef' (CRS) and 'bounds'."
            )
        poly = _densify_box(
            obj.bounds.left, obj.bounds.bottom, obj.bounds.right, obj.bounds.top
        )
        geo = transform_geom(obj.georef, "EPSG:4326", mapping(poly))
        b = shape(geo).bounds
        return (float(b[0]), float(b[2]), float(b[1]), float(b[3]))

    if isinstance(obj, (gpd.GeoDataFrame, gpd.GeoSeries)):
        if len(obj) == 0:
            raise ValueError("'extent' has no geometries.")
        if obj.crs is None:
            raise ValueError("'extent' has no coordinate reference system.")
        proj = obj.to_crs("EPSG:4326")
        b = proj.total_bounds
        if not np.all(np.isfinite(b)):
            raise ValueError(
                "The extent cannot be converted to longitude and latitude."
            )
        return (float(b[0]), float(b[2]), float(b[1]), float(b[3]))

    if isinstance(obj, BaseGeometry):
        raise TypeError(
            "Bare shapely geometries have no CRS. Wrap them in a "
            "geopandas.GeoSeries(..., crs=...) or pass xmin/xmax/ymin/ymax."
        )

    raise TypeError(
        "'extent' must be a GridObject, GeoDataFrame, GeoSeries, or "
        f"BoundingBox. Got {type(obj).__name__!r}."
    )


def _densify_box(
    xmin: float, ymin: float, xmax: float, ymax: float, steps: int = 100
) -> BaseGeometry:
    poly = shapely_box(xmin, ymin, xmax, ymax)
    max_len = max(xmax - xmin, ymax - ymin) / steps
    if max_len > 0:
        try:
            from shapely import segmentize  # shapely >= 2.0

            return segmentize(poly, max_segment_length=max_len)
        except ImportError:
            pass
    return poly


def _label(val: int, plus: str = "") -> str:
    return f"m{abs(val)}" if val < 0 else f"{plus}{abs(val)}"


def _ten(val: int) -> str:
    return _label(math.floor(val / 10) * 10, plus="p")


def _gem15_tiles(
    xmin: float, xmax: float, ymin: float, ymax: float, layer: str
) -> list[str]:
    """Return relative tile paths covering the extent, center tile first."""
    lon_center = (xmin + xmax) / 2.0
    lat_center = (ymin + ymax) / 2.0
    subdir = "dtm" if layer == "dtm" else "dsm"

    cells: list[tuple[float, int, int]] = []
    for lon in range(math.floor(xmin), math.ceil(xmax)):
        for lat in range(math.floor(ymin), math.ceil(ymax)):
            dist2 = (lon + 0.5 - lon_center) ** 2 + (lat + 0.5 - lat_center) ** 2
            cells.append((dist2, lon, lat))

    cells.sort(key=lambda item: item[0])
    return [
        f"{_ten(lat)}_{_ten(lon)}/w{_label(lon)}s{_label(lat)}/{subdir}/zall/mosaic.tif"
        for _, lon, lat in cells
    ]


def _gem15_band_index(src: rasterio.DatasetReader, layer: str) -> int:
    if src.descriptions and layer in src.descriptions:
        return src.descriptions.index(layer) + 1
    return _GEM15_LAYERS[layer]


def _align_template(
    bounds: tuple[float, float, float, float],
    src_transform: Affine,
) -> tuple[Affine, int, int]:
    """Snap bounds outward to the pixel grid of ``src_transform``."""
    left, bottom, right, top = bounds
    inv = ~src_transform
    col_min_f, row_min_f = inv * (left, top)
    col_max_f, row_max_f = inv * (right, bottom)

    col_start = math.floor(min(col_min_f, col_max_f))
    col_end = math.ceil(max(col_min_f, col_max_f))
    row_start = math.floor(min(row_min_f, row_max_f))
    row_end = math.ceil(max(row_min_f, row_max_f))

    width = max(1, col_end - col_start)
    height = max(1, row_end - row_start)
    x0, y0 = src_transform * (col_start, row_start)
    dst_transform = Affine(
        src_transform.a,
        src_transform.b,
        x0,
        src_transform.d,
        src_transform.e,
        y0,
    )
    return dst_transform, width, height


def _is_same_grid(
    src_crs: Any,
    src_transform: Affine,
    dst_crs: Any,
    dst_transform: Affine,
) -> bool:
    if src_crs != dst_crs:
        return False
    if not (
        math.isclose(src_transform.a, dst_transform.a, rel_tol=1e-6)
        and math.isclose(src_transform.e, dst_transform.e, rel_tol=1e-6)
        and src_transform.b == 0.0
        and src_transform.d == 0.0
        and dst_transform.b == 0.0
        and dst_transform.d == 0.0
    ):
        return False
    dx = (src_transform.c - dst_transform.c) / dst_transform.a
    dy = (src_transform.f - dst_transform.f) / dst_transform.e
    return math.isclose(dx, round(dx), abs_tol=1e-4) and math.isclose(
        dy, round(dy), abs_tol=1e-4
    )


def _paste_aligned(
    dst: np.ndarray,
    dst_transform: Affine,
    src: np.ndarray,
    src_transform: Affine,
) -> None:
    col_off = round((src_transform.c - dst_transform.c) / dst_transform.a)
    row_off = round((src_transform.f - dst_transform.f) / dst_transform.e)

    dst_r0 = max(0, row_off)
    dst_c0 = max(0, col_off)
    dst_r1 = min(dst.shape[0], row_off + src.shape[0])
    dst_c1 = min(dst.shape[1], col_off + src.shape[1])

    if dst_r0 >= dst_r1 or dst_c0 >= dst_c1:
        return

    src_r0 = dst_r0 - row_off
    src_c0 = dst_c0 - col_off
    src_r1 = src_r0 + (dst_r1 - dst_r0)
    src_c1 = src_c0 + (dst_c1 - dst_c0)

    dst_view = dst[dst_r0:dst_r1, dst_c0:dst_c1]
    src_view = src[src_r0:src_r1, src_c0:src_c1]
    fill = np.isnan(dst_view) & np.isfinite(src_view)
    dst_view[fill] = src_view[fill]
