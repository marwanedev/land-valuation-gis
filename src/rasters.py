"""Local feature stack: every spatial feature is stored as a raster band in the
backend (data/layers/feature_stack.tif) so features can be computed for ANY
location without Google Earth Engine or any external service."""
from __future__ import annotations

import base64
import io
import json
import warnings
from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.warp import Resampling, calculate_default_transform, reproject
from scipy import ndimage

from .config import CFG, Paths
from .meta import GEE_BANDS, OSM_LAYERS, SPATIAL_FEATURES, STACK_BANDS

CRS = CFG["study_area"]["crs_projected"]
RES = float(CFG["features"]["grid_res_m"])


@dataclass
class Stack:
    arr: np.ndarray          # (bands, rows, cols) float32
    transform: Affine
    crs: str
    names: list

    def band(self, name):
        return self.arr[self.names.index(name)]

    @property
    def mask(self):
        return self.band("study_mask") > 0.5

    @property
    def shape(self):
        return self.arr.shape[1:]


def to_xy(lon, lat):
    t = Transformer.from_crs(4326, CRS, always_xy=True)
    return t.transform(np.asarray(lon, float), np.asarray(lat, float))


def to_lonlat(x, y):
    t = Transformer.from_crs(CRS, 4326, always_xy=True)
    return t.transform(np.asarray(x, float), np.asarray(y, float))


# ----------------------------------------------------------------------------- helpers
def disk_kernel(radius_px: float) -> np.ndarray:
    r = max(int(np.ceil(radius_px)), 1)
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    k = (xx ** 2 + yy ** 2 <= max(radius_px, 1) ** 2).astype("float32")
    return k / k.sum()


def focal_mean(band: np.ndarray, radius_px: float) -> np.ndarray:
    """Mean within a circular buffer, ignoring NaN."""
    valid = np.isfinite(band)
    k = disk_kernel(radius_px)
    num = ndimage.convolve(np.where(valid, band, 0).astype("float32"), k, mode="nearest")
    den = ndimage.convolve(valid.astype("float32"), k, mode="nearest")
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(den > 1e-6, num / den, np.nan)
    return out.astype("float32")


def distance_band(geoms, shape, transform) -> np.ndarray:
    """Euclidean distance (m) from every cell to the nearest geometry."""
    geoms = [g for g in geoms if g is not None and not g.is_empty]
    rows, cols = shape
    if not geoms:
        warnings.warn("Empty layer: distance set to the grid diagonal")
        return np.full(shape, np.hypot(rows, cols) * abs(transform.a), "float32")
    m = rasterize([(g, 1) for g in geoms], out_shape=shape, transform=transform,
                  all_touched=True, fill=0, dtype="uint8")
    if m.sum() == 0:      # all geometries outside the grid → exact vector distance
        import shapely
        xs, ys = cell_centres(shape, transform)
        u = shapely.union_all(geoms)
        return shapely.distance(shapely.points(xs.ravel(), ys.ravel()), u).reshape(shape).astype("float32")
    return ndimage.distance_transform_edt(m == 0, sampling=(abs(transform.e), abs(transform.a))).astype("float32")


def cell_centres(shape, transform):
    rows, cols = np.indices(shape)
    xs = transform.c + (cols + 0.5) * transform.a
    ys = transform.f + (rows + 0.5) * transform.e
    return xs, ys


# ----------------------------------------------------------------------------- layers
def load_layer(paths: Paths, name: str, extra: gpd.GeoDataFrame | None = None) -> gpd.GeoSeries:
    parts = []
    for p in (paths.osm_layer(name), paths.upload_layer(name)):
        if p.exists():
            g = gpd.read_file(p)
            if len(g):
                g = g.set_crs(4326) if g.crs is None else g
                parts.append(g.to_crs(CRS).geometry)
    if extra is not None and len(extra):
        parts.append(extra.to_crs(CRS).geometry)
    if not parts:
        return gpd.GeoSeries([], crs=CRS)
    return gpd.GeoSeries(pd.concat(parts, ignore_index=True), crs=CRS)


def read_gee(paths: Paths):
    """Read the GEE export; reproject to the project grid if needed."""
    with rasterio.open(paths.gee_features) as src:
        if src.count != len(GEE_BANDS):
            raise ValueError(f"{paths.gee_features} has {src.count} bands, expected {len(GEE_BANDS)}: {GEE_BANDS}")
        if str(src.crs) == CRS and abs(src.res[0] - RES) < 1e-6:
            arr = src.read().astype("float32")
            if src.nodata is not None:
                arr[arr == src.nodata] = np.nan
            return arr, src.transform
        tr, w, h = calculate_default_transform(src.crs, CRS, src.width, src.height, *src.bounds, resolution=RES)
        arr = np.full((src.count, h, w), np.nan, "float32")
        for b in range(src.count):
            reproject(rasterio.band(src, b + 1), arr[b], src_transform=src.transform, src_crs=src.crs,
                      dst_transform=tr, dst_crs=CRS, src_nodata=src.nodata, dst_nodata=np.nan,
                      resampling=Resampling.bilinear)
        return arr, tr


def study_mask(paths: Paths, shape, transform) -> np.ndarray:
    from .parsing import load_study_area
    geom = gpd.GeoSeries([load_study_area(paths)], crs=4326).to_crs(CRS).iloc[0]
    return rasterize([(geom, 1)], out_shape=shape, transform=transform, fill=0, dtype="uint8").astype("float32")


def build_feature_stack(paths: Paths, write: bool = True) -> Stack:
    """GEE rasters (focal mean within buffer) + OSM distance rasters + study mask."""
    gee, tr = read_gee(paths)
    shape = gee.shape[1:]
    radius = CFG["features"]["buffer_m"] / RES
    bands = {}
    for i, n in enumerate(GEE_BANDS):
        bands[n] = focal_mean(gee[i], radius)
    xs, ys = cell_centres(shape, tr)
    cx, cy = to_xy(*CFG["study_area"]["city_centre"])
    bands["dist_centre"] = np.hypot(xs - cx, ys - cy).astype("float32")
    for name in OSM_LAYERS:
        bands[f"dist_{name}"] = distance_band(load_layer(paths, name).values, shape, tr)
    mask = study_mask(paths, shape, tr)
    water = gee[GEE_BANDS.index("mndwi")] > 0.1          # open water (e.g. Sapanca lake): no land value
    mask[water] = 0
    bands["study_mask"] = mask
    arr = np.stack([bands[n] for n in STACK_BANDS]).astype("float32")
    st = Stack(arr, tr, CRS, list(STACK_BANDS))
    if write:
        write_stack(paths, st)
    return st


def write_stack(paths: Paths, st: Stack):
    prof = dict(driver="GTiff", dtype="float32", count=st.arr.shape[0], height=st.shape[0],
                width=st.shape[1], crs=st.crs, transform=st.transform, nodata=np.nan,
                compress="deflate", predictor=3, tiled=True)
    with rasterio.open(paths.feature_stack, "w", **prof) as dst:
        dst.write(st.arr)
        dst.descriptions = tuple(st.names)
        dst.update_tags(bands=json.dumps(st.names))


def read_stack(paths: Paths) -> Stack:
    with rasterio.open(paths.feature_stack) as src:
        names = json.loads(src.tags().get("bands", "null")) or list(src.descriptions)
        return Stack(src.read().astype("float32"), src.transform, str(src.crs), names)


def sample_stack(st: Stack, x, y) -> pd.DataFrame:
    """Spatial features at projected coordinates (NaN outside the grid)."""
    x, y = np.atleast_1d(x).astype(float), np.atleast_1d(y).astype(float)
    col, row = ~st.transform * (x, y)
    col, row = np.floor(col).astype(int), np.floor(row).astype(int)
    ok = (row >= 0) & (row < st.shape[0]) & (col >= 0) & (col < st.shape[1])
    out = np.full((len(x), len(SPATIAL_FEATURES)), np.nan, "float32")
    idx = [st.names.index(n) for n in SPATIAL_FEATURES]
    out[ok] = st.arr[idx][:, row[ok], col[ok]].T
    return pd.DataFrame(out, columns=SPATIAL_FEATURES)


# ----------------------------------------------------------------------------- display
def overlay_png(arr: np.ndarray, transform: Affine, crs: str, cmap="RdYlGn_r",
                vmin=None, vmax=None, categorical=False):
    """Colourise a raster, reproject to Web-Mercator and return (data-URL, [[s,w],[n,e]])."""
    import matplotlib
    from matplotlib import colormaps
    h, w = arr.shape
    left, top = transform.c, transform.f
    right, bottom = left + w * transform.a, top + h * transform.e
    dtr, dw, dh = calculate_default_transform(crs, "EPSG:3857", w, h, left, bottom, right, top)
    dst = np.full((dh, dw), np.nan, "float32")
    reproject(arr.astype("float32"), dst, src_transform=transform, src_crs=crs, dst_transform=dtr,
              dst_crs="EPSG:3857", src_nodata=np.nan, dst_nodata=np.nan, resampling=Resampling.nearest)
    finite = dst[np.isfinite(dst)]
    if vmin is None:
        vmin = float(np.nanpercentile(finite, 2)) if finite.size else 0
    if vmax is None:
        vmax = float(np.nanpercentile(finite, 98)) if finite.size else 1
    cm = colormaps[cmap] if isinstance(cmap, str) else cmap
    norm = matplotlib.colors.Normalize(vmin=vmin, vmax=vmax)
    rgba = cm(norm(np.nan_to_num(dst, nan=vmin)))
    rgba[..., 3] = np.where(np.isfinite(dst), 0.75, 0)
    buf = io.BytesIO()
    import matplotlib.pyplot as plt
    plt.imsave(buf, rgba, format="png")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    t = Transformer.from_crs("EPSG:3857", 4326, always_xy=True)
    w_, s_ = t.transform(dtr.c, dtr.f + dh * dtr.e)
    e_, n_ = t.transform(dtr.c + dw * dtr.a, dtr.f)
    return url, [[s_, w_], [n_, e_]], (vmin, vmax)
