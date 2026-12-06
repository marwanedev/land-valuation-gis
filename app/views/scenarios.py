import folium
import geopandas as gpd
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from common import CFG, P, show_table, add_raster, base_map, listings, parcel_inputs, require_model, stack
from src.mapping import predict_grid, scenario_distance
from src.meta import OSM_LABELS
from src.model import predict_unit
from src.rasters import sample_stack

b = require_model()
st.header("Scenarios")
with st.expander("Settings"):
    step = st.number_input("Grid step (1 = full 30 m resolution, higher = faster)", 1, 6, CFG["app"]["scenario_step"])
S = stack()


@st.cache_data(show_spinner="Predicting baseline grid…")
def baseline(version, step):
    return predict_grid(S, b, step=step)


base, tr = baseline(b["version"], step)

tab1, tab2 = st.tabs(["Change parcel rules (emsal, imar, area)", "Add a new facility (metro station, park, …)"])

with tab1:
    st.write("Baseline = reference parcel used for the value map. Change its attributes and see the effect "
             "on every grid cell.")
    ref = b["reference"]
    st.caption(f"Reference: {ref['imar_cat']}, {ref['area_m2']:.0f} m², emsal {ref['emsal']:.2f}, "
               f"gabari {ref['gabari']:.1f} m, {ref['tapu_cat']}")
    new = parcel_inputs("sc_", ref)
    if st.button("Run scenario", key="run1", type="primary"):
        pred, _ = predict_grid(S, b, overrides=new, step=step)
        st.session_state.sc1 = pred
    if "sc1" in st.session_state and st.session_state.sc1.shape == base.shape:
        pred = st.session_state.sc1
        chg = (pred / base - 1) * 100
        c = st.columns(3)
        c[0].metric("Median baseline", f"{np.nanmedian(base):,.0f} TL/m²")
        c[1].metric("Median scenario", f"{np.nanmedian(pred):,.0f} TL/m²",
                    f"{(np.nanmedian(pred) / np.nanmedian(base) - 1) * 100:+.1f}%")
        c[2].metric("Cells with >5% increase", f"{np.nanmean(chg > 5) * 100:.0f}%")
        m = base_map("sc1_basemap")
        v = float(np.nanpercentile(np.abs(chg), 98)) or 1
        add_raster(m, chg, tr, S.crs, "Change (%)", "RdBu_r", -v, v, "Change in predicted value (%)", key="sc1")
        st_folium(m, height=480, use_container_width=True, key="sc1map", returned_objects=[])

with tab2:
    layer = st.selectbox("Facility type", list(OSM_LABELS), format_func=lambda k: OSM_LABELS[k],
                         index=list(OSM_LABELS).index("transit"))
    st.write("Click on the map to place new facilities (e.g. a new metro station = 'Public transport stop'), "
             "then press **Run**.")
    pts = st.session_state.setdefault("new_pts", [])
    m = base_map("sc2_basemap")
    for p in pts:
        folium.Marker(p, icon=folium.Icon(color="purple", icon="star")).add_to(m)
    if "sc2" in st.session_state and st.session_state.sc2[0].shape == base.shape:
        chg = st.session_state.sc2[1]
        v = float(np.nanpercentile(np.abs(chg[chg != 0]), 98)) if np.any(chg != 0) else 1.0
        add_raster(m, chg, tr, S.crs, "Change (%)", "RdBu_r", -v, v, "Change in predicted value (%)", key="sc2")
    out = st_folium(m, height=480, use_container_width=True, key="sc2map", returned_objects=["last_clicked"])
    if out and out.get("last_clicked"):
        p = [out["last_clicked"]["lat"], out["last_clicked"]["lng"]]
        if not pts or pts[-1] != p:
            pts.append(p)
            st.rerun()
    c1, c2 = st.columns(2)
    if c1.button("Clear points"):
        st.session_state.new_pts = []
        st.session_state.pop("sc2", None)
        st.rerun()
    if c2.button("Run scenario", key="run2", type="primary", disabled=not pts):
        g = gpd.GeoDataFrame(geometry=gpd.points_from_xy([p[1] for p in pts], [p[0] for p in pts]), crs=4326)
        band = scenario_distance(P, S, layer, g)
        pred, _ = predict_grid(S, b, step=step, arr_override={f"dist_{layer}": band})
        st.session_state.sc2 = (pred, (pred / base - 1) * 100, band)
        st.rerun()
    if "sc2" in st.session_state and st.session_state.sc2[0].shape == base.shape:
        pred, chg, band = st.session_state.sc2
        c = st.columns(3)
        c[0].metric("Median change (all cells)", f"{np.nanmedian(chg):+.2f}%")
        c[1].metric("Max increase", f"{np.nanmax(chg):+.1f}%")
        c[2].metric("Cells affected (>1%)", f"{np.nanmean(np.abs(chg) > 1) * 100:.1f}%")
        df = listings()
        before = df.copy()
        after = df.copy()
        from src.rasters import to_xy
        col, row = ~S.transform * (df.x.values, df.y.values)
        after[f"dist_{layer}"] = band[row.astype(int), col.astype(int)]
        before["pred"] = predict_unit(b, before)
        after["pred"] = predict_unit(b, after)
        t = pd.DataFrame({"point_id": df.point_id, "before_tl_m2": before.pred.round(0),
                          "after_tl_m2": after.pred.round(0)})
        t["change_%"] = ((t.after_tl_m2 / t.before_tl_m2 - 1) * 100).round(2)
        st.markdown("**Effect on the listings (largest changes)**")
        show_table(t.sort_values("change_%", ascending=False).head(25))
st.caption("Scenarios change model inputs only; they show the model's sensitivity, not a guaranteed market reaction.")
