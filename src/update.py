"""Data upload and model update workflow used by the web application."""
from __future__ import annotations

from datetime import datetime

import geopandas as gpd
import numpy as np
import pandas as pd

from .config import Paths
from .dataset import PUBLIC_COLS, add_spatial, build_dataset, write_value_points
from .mapping import listing_classes, make_value_maps
from .meta import OSM_LAYERS, SPATIAL_FEATURES
from .model import load_bundle, metrics, predict_unit, train
from .parsing import load_study_area, parse_number, read_table, validate_listings
from .rasters import build_feature_stack, read_stack

LAYER_TEMPLATE_COLS = ["layer", "name", "latitude", "longitude"]


def ingest_listings(paths: Paths, file, filename: str):
    """Validate an uploaded listing table and append it to uploads/listings_uploaded.csv.
    Returns (added_df, errors_df, warnings)."""
    try:
        raw = read_table(file, filename)
    except Exception as e:
        return pd.DataFrame(), pd.DataFrame([{"row": "-", "column": "-", "error": f"Cannot read file: {e}"}]), []
    clean, errors, warns = validate_listings(raw, load_study_area(paths), mode="upload")
    if clean.empty:
        return clean, errors, warns
    stamp = datetime.now().strftime("%Y%m%d%H%M%S%f")   # microseconds: unique per upload
    clean["point_id"] = [f"UP{stamp}-{i:03d}" for i in range(1, len(clean) + 1)]
    clean["source"] = "upload"
    stack = read_stack(paths)
    full = add_spatial(clean, stack)
    outside = full[SPATIAL_FEATURES].isna().any(axis=1)
    if outside.any():
        warns.append(f"{outside.sum()} rows outside the feature grid were skipped")
        full = full[~outside]
    full["ilan_tarihi"] = pd.to_datetime(full.ilan_tarihi, format="mixed").dt.strftime("%Y-%m-%d")
    keep = [c for c in PUBLIC_COLS if c not in ("x", "y")]
    prev = pd.read_csv(paths.uploaded_listings) if paths.uploaded_listings.exists() else pd.DataFrame()
    pd.concat([prev, full[keep]], ignore_index=True).to_csv(paths.uploaded_listings, index=False)
    reg = pd.read_csv(paths.regression_csv)
    pd.concat([reg, full[PUBLIC_COLS + SPATIAL_FEATURES]], ignore_index=True).to_csv(paths.regression_csv, index=False)
    return full, errors, warns


def ingest_layer(paths: Paths, file, filename: str, layer: str | None = None):
    """Add facility features (points/lines/polygons) to one OSM-based layer and rebuild the stack.
    CSV template: layer,name,latitude,longitude. GeoJSON: any geometry (+ optional 'layer' property)."""
    errs = []
    try:
        if filename.lower().endswith((".geojson", ".json")):
            import io
            g = gpd.read_file(io.BytesIO(file.read() if hasattr(file, "read") else file))
            g = g.set_crs(4326) if g.crs is None else g.to_crs(4326)
        else:
            df = read_table(file, filename)
            df.columns = [c.strip().lower() for c in df.columns]
            miss = [c for c in ("latitude", "longitude") if c not in df]
            if miss:
                return None, [f"Missing columns {miss}. Template: {', '.join(LAYER_TEMPLATE_COLS)}"]
            df["latitude"] = df.latitude.map(lambda v: parse_number(v, False))
            df["longitude"] = df.longitude.map(lambda v: parse_number(v, False))
            bad = df[~(np.isfinite(df.latitude) & np.isfinite(df.longitude))]
            errs += [f"Row {i + 2}: invalid coordinate" for i in bad.index]
            df = df.drop(index=bad.index)
            g = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.longitude, df.latitude), crs=4326)
    except Exception as e:
        return None, [f"Cannot read file: {e}"]
    if layer is None:
        if "layer" not in g:
            return None, ["Choose a target layer or add a 'layer' column"]
    else:
        g["layer"] = layer
    unknown = set(g["layer"]) - set(OSM_LAYERS)
    if unknown:
        errs.append(f"Unknown layer names {sorted(unknown)}; allowed: {list(OSM_LAYERS)}")
        g = g[g.layer.isin(OSM_LAYERS)]
    area = load_study_area(paths).buffer(0.1)
    out = ~g.geometry.intersects(area)
    if out.any():
        errs.append(f"{out.sum()} features are far outside the study area and were skipped")
        g = g[~out]
    if g.empty:
        return None, errs or ["No valid features"]
    for name, part in g.groupby("layer"):
        p = paths.upload_layer(name)
        keep = part[["layer", "geometry"] + (["name"] if "name" in part else [])]
        if p.exists():
            keep = pd.concat([gpd.read_file(p), keep], ignore_index=True)
        gpd.GeoDataFrame(keep, crs=4326).to_file(p, driver="GPKG")
    build_feature_stack(paths)
    build_dataset(paths, log=lambda *a: None)     # re-sample features at all listing points
    return g, errs


def retrain_and_map(paths: Paths, retune: bool = False, note: str = "", log=print) -> dict:
    """Retrain on the current dataset, re-run the prediction and report before/after."""
    old = load_bundle(paths)
    df = pd.read_csv(paths.regression_csv, parse_dates=["ilan_tarihi"])
    new_rows = df[~df.point_id.isin(old["train_ids"])] if old else df.iloc[:0]
    holdout = None
    if old is not None and len(new_rows):
        holdout = metrics(new_rows.unit_tl_m2, predict_unit(old, new_rows))
        holdout["n"] = int(len(new_rows))
    only = None if (retune or old is None) else (old["model_name"], old["params"])
    new = train(paths, df, tune=True, only=only, note=note, log=log)
    stack = read_stack(paths)
    make_value_maps(paths, stack, new, log=log)
    cls = listing_classes(df, new)
    write_value_points(paths, df, extra=cls)
    return {"old": old, "new": new, "holdout_old_model_on_new_listings": holdout, "n_new": int(len(new_rows))}
