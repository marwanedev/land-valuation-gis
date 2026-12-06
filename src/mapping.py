"""Land value mapping on the regular grid, price index (median = 100),
mahalle summary and listing-level fair-price classes."""
from __future__ import annotations

import json

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from affine import Affine

from .config import CFG, Paths
from .meta import SPATIAL_FEATURES
from .model import load_registry, predict_unit, save_registry, value_class
from .rasters import CRS, Stack, cell_centres, distance_band, load_layer, to_lonlat


def predict_grid(stack: Stack, bundle: dict, overrides: dict | None = None, step: int = 1,
                 arr_override: dict | None = None, chunk: int = 250_000):
    """Predict TL/m² for every grid cell inside the study area.

    overrides    : ad attributes of the reference parcel (imar_cat, emsal, gabari, area_m2, tapu_cat)
    arr_override : {band_name: 2-D array} replacing stack bands (scenarios)
    step         : use every `step`-th cell (faster preview)
    Returns (pred 2-D array with NaN outside, transform)."""
    ref = dict(bundle["reference"])
    ref.update(overrides or {})
    sl = (slice(None, None, step), slice(None, None, step))
    mask = stack.mask[sl]
    rr, cc = np.nonzero(mask)
    pred = np.full(mask.shape, np.nan, "float32")
    cols = {}
    for n in SPATIAL_FEATURES:
        b = (arr_override or {}).get(n, stack.band(n))
        cols[n] = b[sl][rr, cc]
    feats = pd.DataFrame(cols)
    for k, v in ref.items():
        feats[k] = v
    out = np.empty(len(feats), "float32")
    for i in range(0, len(feats), chunk):
        out[i:i + chunk] = predict_unit(bundle, feats.iloc[i:i + chunk])
    pred[rr, cc] = out
    tr = stack.transform * Affine.scale(step)
    return pred, tr


def price_index(pred: np.ndarray, median: float | None = None):
    med = float(np.nanmedian(pred)) if median is None else median
    return pred / med * 100.0, med


def write_raster(path, arr, transform, nodata=np.nan):
    prof = dict(driver="GTiff", dtype="float32", count=1, height=arr.shape[0], width=arr.shape[1],
                crs=CRS, transform=transform, nodata=nodata, compress="deflate", predictor=3)
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(arr.astype("float32"), 1)


def grid_table(pred, idx, transform) -> pd.DataFrame:
    xs, ys = cell_centres(pred.shape, transform)
    ok = np.isfinite(pred)
    lon, lat = to_lonlat(xs[ok], ys[ok])
    return pd.DataFrame({"x": xs[ok].round(1), "y": ys[ok].round(1), "longitude": np.round(lon, 6),
                         "latitude": np.round(lat, 6), "pred_tl_m2": pred[ok].round(0),
                         "price_index": idx[ok].round(1)})


def mahalle_summary(paths: Paths, pred, transform, median):
    """Median predicted TL/m² and index per mahalle (if a boundary layer is available)."""
    if not paths.mahalle.exists():
        return None
    from rasterio.features import rasterize
    m = gpd.read_file(paths.mahalle).to_crs(CRS).reset_index(drop=True)
    name_col = next((c for c in ("name", "NAME", "mahalle", "ad") if c in m), None)
    lab = rasterize([(g, i + 1) for i, g in enumerate(m.geometry)], out_shape=pred.shape,
                    transform=transform, fill=0, dtype="int32")
    rows = []
    for i in range(len(m)):
        v = pred[(lab == i + 1) & np.isfinite(pred)]
        rows.append({"mahalle": m.loc[i, name_col] if name_col else f"M{i + 1}", "cells": int(v.size),
                     "median_tl_m2": float(np.median(v)) if v.size else np.nan})
    s = pd.DataFrame(rows)
    s["price_index"] = s.median_tl_m2 / median * 100
    m["mahalle"] = s.mahalle; m["median_tl_m2"] = s.median_tl_m2; m["price_index"] = s.price_index
    return m.to_crs(4326)


def make_value_maps(paths: Paths, stack: Stack, bundle: dict, log=print):
    """Full-resolution prediction over the study area + figures for the report."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    v = bundle["version"]
    pred, tr = predict_grid(stack, bundle)
    idx, med = price_index(pred)
    write_raster(paths.outputs / f"pred_unit_tl_m2_{v}.tif", pred, tr)
    write_raster(paths.outputs / f"price_index_{v}.tif", idx, tr)
    ms = mahalle_summary(paths, pred, tr, med)
    if ms is not None:
        ms.to_file(paths.outputs / f"mahalle_index_{v}.geojson", driver="GeoJSON")
        ms.drop(columns="geometry").to_csv(paths.outputs / f"mahalle_index_{v}.csv", index=False)
    ref = bundle["reference"]
    ext = [tr.c, tr.c + pred.shape[1] * tr.a, tr.f + pred.shape[0] * tr.e, tr.f]
    for arr, name, lab, cmap in ((pred, "value_map", "Predicted unit price (TL/m²)", "RdYlGn_r"),
                                 (idx, "index_map", "Land price index (study-area median = 100)", "RdYlBu_r")):
        fig, ax = plt.subplots(figsize=(8, 7))
        lo, hi = np.nanpercentile(arr, [2, 98])
        im = ax.imshow(arr, extent=ext, cmap=cmap, vmin=lo, vmax=hi)
        fig.colorbar(im, ax=ax, shrink=.7, label=lab)
        ax.set_title(f"{lab}\n{CFG['study_area']['name']} · {CFG['features']['grid_res_m']} m grid · model {v} "
                     f"({bundle['model_name']})\nReference parcel: {ref['imar_cat']}, {ref['area_m2']:.0f} m², "
                     f"emsal {ref['emsal']:.2f}", fontsize=9)
        ax.set_xlabel(f"Easting (m, {CRS})"); ax.set_ylabel("Northing (m)")
        fig.tight_layout(); fig.savefig(paths.outputs / f"{name}_{v}.png", dpi=150); plt.close(fig)
    reg = load_registry(paths)
    for e in reg["versions"]:
        if e["version"] == v:
            e["grid_median_tl_m2"] = med
            e["grid_cells"] = int(np.isfinite(pred).sum())
    save_registry(paths, reg)
    log(f"Value map {v}: {np.isfinite(pred).sum():,} cells, median {med:,.0f} TL/m²")
    return pred, idx, tr, med


def listing_classes(df: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """Out-of-fold prediction for training listings (honest), model prediction for others."""
    out = df[["point_id"]].copy()
    oof = bundle["oof"].drop_duplicates("point_id").set_index("point_id")["pred_oof_tl_m2"]
    p = out.point_id.map(oof)
    need = p.isna()
    if need.any():
        p[need] = predict_unit(bundle, df[need])
    out["pred_oof_tl_m2"] = p.values.round(1)
    out["price_ratio"] = (df.unit_tl_m2.values / out.pred_oof_tl_m2).round(3)
    out["value_class"] = value_class(out.price_ratio)
    return out


def scenario_distance(paths: Paths, stack: Stack, layer: str, new_points: gpd.GeoDataFrame):
    """Recompute one distance band after adding new facilities (e.g. metro station, park)."""
    geoms = load_layer(paths, layer, extra=new_points).values
    return distance_band(geoms, stack.shape, stack.transform)


def registry_entry(paths, version):
    return next((e for e in load_registry(paths)["versions"] if e["version"] == version), {})


def dump_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
