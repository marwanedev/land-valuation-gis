"""Shared helpers for the Streamlit decision-support application."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import folium  # noqa: E402
import geopandas as gpd  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rasterio  # noqa: E402
import streamlit as st  # noqa: E402
from branca.colormap import LinearColormap  # noqa: E402

from src.config import CFG, Paths  # noqa: E402
from src.meta import IMAR_CATS, TAPU_CATS  # noqa: E402
from src.model import load_bundle, load_registry, predict_unit, value_class  # noqa: E402
from src.parsing import load_study_area  # noqa: E402
from src.rasters import overlay_png, read_stack, sample_stack, to_xy  # noqa: E402

P = Paths()
PROJ = CFG["project"]
CLASS_COLORS = {"Underpriced": "#1a9641", "Fair": "#f0c419", "Overpriced": "#d7191c"}
# optional background tiles (the system works without them): light grey canvas
BASEMAP = ("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/"
           "MapServer/tile/{z}/{y}/{x}")
BASEMAP_ATTR = "Esri, HERE, Garmin, © OpenStreetMap contributors"
FIT_STUDY_AREA = True          # open every map zoomed to the whole study area


def _mtime(p: Path) -> float:
    return p.stat().st_mtime if p.exists() else 0.0


# ----------------------------------------------------------------------------- cached data
@st.cache_resource(show_spinner="Loading feature stack…")
def _stack(_m):
    return read_stack(P)


def stack():
    return _stack(_mtime(P.feature_stack))


@st.cache_resource(show_spinner="Loading model…")
def _bundle(version, _m):
    return load_bundle(P, version)


def registry():
    return load_registry(P)


def bundle(version=None):
    reg = registry()
    v = version or reg["active"]
    if v is None:
        return None
    return _bundle(v, _mtime(P.registry))


def require_model():
    b = bundle()
    if b is None or not P.feature_stack.exists():
        st.warning("No trained model yet. Run `python -m src.pipeline all` first (see README).")
        st.stop()
    return b


@st.cache_data
def _listings(_m):
    p = P.value_points_csv if P.value_points_csv.exists() else P.regression_csv
    df = pd.read_csv(p)
    return df


def listings():
    df = _listings(_mtime(P.value_points_csv) + _mtime(P.regression_csv)).copy()
    if "value_class" not in df:
        df["value_class"] = "n/a"
    return df


@st.cache_data
def _pred_raster(path_str, _m):
    with rasterio.open(path_str) as src:
        a = src.read(1).astype("float32")
        return a, src.transform, str(src.crs)


def pred_raster(kind="pred_unit_tl_m2", version=None):
    v = version or registry()["active"]
    p = P.outputs / f"{kind}_{v}.tif"
    if not p.exists():
        return None
    return _pred_raster(str(p), _mtime(p))


@st.cache_data(show_spinner=False)
def _overlay(key, arr, _transform, crs, cmap, vmin, vmax):
    return overlay_png(arr, _transform, crs, cmap, vmin, vmax)


def study_area_wgs():
    return load_study_area(P)


# ----------------------------------------------------------------------------- map helpers
def base_map(height_key="basemap"):
    pref = st.session_state.setdefault("basemap_pref", CFG["app"]["basemap_default"])
    use = st.checkbox("Background map", value=pref, key=height_key,
                      help="Optional. The system works fully offline without it.")
    st.session_state.basemap_pref = use
    a = study_area_wgs()
    c = a.centroid
    m = folium.Map(location=[c.y, c.x], zoom_start=13, tiles=None, control_scale=True)
    if use:
        attr = BASEMAP_ATTR or ("© OpenStreetMap contributors" if str(BASEMAP).startswith("http") else None)
        folium.TileLayer(BASEMAP, attr=attr, name="Basemap (optional)").add_to(m)
    folium.GeoJson(a.__geo_interface__, name="Study area",
                   style_function=lambda _: {"color": "#222", "weight": 2, "fill": False}).add_to(m)
    if FIT_STUDY_AREA:
        w, s_, e, n = a.bounds
        m.fit_bounds([[s_, w], [n, e]])
    return m


def add_raster(m, arr, transform, crs, name, cmap="RdYlGn_r", vmin=None, vmax=None, caption="", key=""):
    url, bounds, (lo, hi) = _overlay(f"{key}{name}{vmin}{vmax}{cmap}", arr, transform, crs, cmap, vmin, vmax)
    folium.raster_layers.ImageOverlay(url, bounds=bounds, name=name, opacity=0.8, interactive=False).add_to(m)
    from matplotlib import colormaps
    cm = colormaps[cmap]
    LinearColormap([cm(i / 6)[:3] for i in range(7)], vmin=lo, vmax=hi, caption=caption or name).add_to(m)
    return lo, hi


def add_listings(m, df, color_by="value_class", name="Listings", radius=5):
    fg = folium.FeatureGroup(name=name)
    for r in df.itertuples():
        col = CLASS_COLORS.get(getattr(r, "value_class", ""), "#3b6ea8") if color_by == "value_class" else color_by
        pred = getattr(r, "pred_oof_tl_m2", np.nan)
        html = (f"<b>{r.point_id}</b><br>İmar: {r.imar_durumu}<br>Area: {r.area_m2:,.0f} m²<br>"
                f"Asking: {r.fiyat_tl:,.0f} TL<br>Unit: {r.unit_tl_m2:,.0f} TL/m²<br>"
                f"Predicted: {pred:,.0f} TL/m²<br>Class: {getattr(r, 'value_class', '')}<br>Date: {r.ilan_tarihi}")
        folium.CircleMarker([r.latitude, r.longitude], radius=radius, color="#222", weight=1, fill=True,
                            fill_color=col, fill_opacity=.9, popup=folium.Popup(html, max_width=260),
                            tooltip=f"{r.point_id} · {r.unit_tl_m2:,.0f} TL/m²").add_to(fg)
    fg.add_to(m)


def nearest_listing(df, lat, lon, max_m=40):
    if df.empty:
        return None
    x, y = to_xy(lon, lat)
    d = np.hypot(df.x - x, df.y - y)
    i = int(np.argmin(d))
    return df.iloc[i] if d.iloc[i] <= max_m else None


# ----------------------------------------------------------------------------- prediction helpers
def parcel_inputs(prefix: str, ref: dict, with_price=False, container=st):
    c1, c2, c3 = container.columns(3)
    imar = c1.selectbox("İmar durumu", IMAR_CATS, index=IMAR_CATS.index(ref["imar_cat"]), key=prefix + "imar")
    area = c2.number_input("Area (m²)", 10.0, 1e6, float(round(ref["area_m2"])), step=50.0, key=prefix + "area")
    tapu = c3.selectbox("Tapu durumu", TAPU_CATS, index=TAPU_CATS.index(ref["tapu_cat"]), key=prefix + "tapu")
    c4, c5, c6 = container.columns(3)
    emsal = c4.number_input("Emsal (KAKS)", 0.0, 5.0, float(round(ref["emsal"], 2)), step=0.05, key=prefix + "emsal")
    gabari = c5.number_input("Gabari (m)", 0.0, 100.0, float(round(ref["gabari"], 1)), step=0.5, key=prefix + "gab")
    price = c6.number_input("Asking price (TL)", 0.0, 1e11, 0.0, step=10000.0, key=prefix + "price") if with_price else None
    d = {"imar_cat": imar, "area_m2": area, "tapu_cat": tapu, "emsal": emsal, "gabari": gabari}
    return (d, price) if with_price else d


def predict_at(b, lat, lon, parcel: dict):
    x, y = to_xy(lon, lat)
    feats = sample_stack(stack(), x, y)
    if feats.isna().any(axis=1).iloc[0]:
        return None, feats
    df = feats.copy()
    for k, v in parcel.items():
        df[k] = v
    return float(predict_unit(b, df)[0]), feats


def grid_median(version=None):
    v = version or registry()["active"]
    e = next((e for e in registry()["versions"] if e["version"] == v), {})
    return e.get("grid_median_tl_m2")


def classify(asking_unit, pred_unit, band):
    return str(value_class([asking_unit / pred_unit], band)[0])


def inside(lat, lon):
    from shapely.geometry import Point
    return study_area_wgs().covers(Point(lon, lat))


# ----------------------------------------------------------------------------- tables
_INT_COLS = ("area_m2", "fiyat_tl", "unit_tl_m2", "pred_oof_tl_m2", "before_tl_m2", "after_tl_m2",
             "median_tl_m2", "pred_tl_m2")
_RATIO_COLS = ("price_ratio", "value_score")


def show_table(df, **kw):
    """Dataframe with readable numbers (thousand separators, rounded); the data itself is unchanged."""
    d = df.copy()
    cfg = {}
    for c in d.columns:
        if c in _INT_COLS:
            d[c] = pd.to_numeric(d[c], errors="coerce").round(0)
            cfg[c] = st.column_config.NumberColumn(c, format="localized")
        elif c in _RATIO_COLS:
            cfg[c] = st.column_config.NumberColumn(c, format="%.2f")
    st.dataframe(d, column_config=cfg, hide_index=True, width="stretch", **kw)
