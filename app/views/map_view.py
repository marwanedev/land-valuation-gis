import folium
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from common import (CFG, CLASS_COLORS, show_table, IMAR_CATS, add_listings, add_raster, base_map, grid_median, listings,
                    nearest_listing, parcel_inputs, pred_raster, predict_at, require_model, inside)

b = require_model()
st.header("Valuation map")
st.write("Click any location on the map, or a listing point, to see its predicted value.")

df = listings()
f1, f2, f3 = st.columns([1, 2, 2])
layer = f1.selectbox("Layer", ["Predicted TL/m²", "Price index", "None"], index=0)
imar_f = f2.multiselect("Zoning (imar)", IMAR_CATS, default=[c for c in IMAR_CATS if c in set(df.imar_cat)])
cls_f = f3.multiselect("Value class", ["Underpriced", "Fair", "Overpriced"],
                       default=["Underpriced", "Fair", "Overpriced"])
sel = df[df.imar_cat.isin(imar_f) & df.value_class.isin(cls_f)]
st.caption(f"{len(sel)} of {len(df)} listings shown")

m = base_map()
if layer != "None":
    kind = "pred_unit_tl_m2" if layer.startswith("Pred") else "price_index"
    r = pred_raster(kind)
    if r is not None:
        a, tr, crs = r
        add_raster(m, a, tr, crs, layer, "RdYlGn_r" if kind.startswith("pred") else "RdYlBu_r",
                   caption=("Predicted unit price (TL/m²)" if kind.startswith("pred")
                            else "Price index (median = 100)"), key=b["version"])
add_listings(m, sel)
folium.LayerControl(collapsed=True).add_to(m)

c1, c2 = st.columns([3, 2])
with c1:
    out = st_folium(m, height=560, use_container_width=True, key="mainmap",
                    returned_objects=["last_clicked", "last_object_clicked"])
    st.caption(f"Point colours: green = underpriced, yellow = fair, red = overpriced "
               f"(out-of-fold prediction, fair = within {CFG['model']['fair_band']:.0%}).")

with c2:
    click = (out or {}).get("last_object_clicked") or (out or {}).get("last_clicked")
    if not click:
        st.write("Click on the map to value any location, or click a listing point to see its details.")
    else:
        lat, lon = click["lat"], click["lng"]
        hit = nearest_listing(df, lat, lon)
        if hit is not None:
            st.markdown(f"### Listing {hit.point_id}")
            pred = hit.get("pred_oof_tl_m2", np.nan)
            c = st.columns(3)
            c[0].metric("Asking unit price", f"{hit.unit_tl_m2:,.0f} TL/m²")
            c[1].metric("Predicted (out-of-fold)", f"{pred:,.0f} TL/m²",
                        f"{(hit.unit_tl_m2 / pred - 1) * 100:+.1f}% vs model", delta_color="inverse")
            c[2].metric("Class", hit.get("value_class", "-"))
            show = ["ilan_tarihi", "imar_durumu", "area_m2", "fiyat_tl", "emsal", "gabari", "tapu_durumu",
                    "latitude", "longitude", "source"]
            st.table(pd.DataFrame({"value": [hit[c] for c in show]}, index=show).astype(str))
        st.markdown(f"#### Predicted value at {lat:.5f}, {lon:.5f}")
        if not inside(lat, lon):
            st.warning("This point is outside the study area. The model is not valid there.")
        else:
            with st.expander("Parcel attributes used for the prediction", expanded=hit is None):
                parcel = parcel_inputs("mv_", b["reference"])
            unit, feats = predict_at(b, lat, lon, parcel)
            if unit is None:
                st.error("No feature data at this location.")
            else:
                med = grid_median() or np.nan
                c = st.columns(3)
                c[0].metric("Predicted unit value", f"{unit:,.0f} TL/m²")
                c[1].metric("Price index", f"{unit / med * 100:.0f}", help="study-area median = 100")
                c[2].metric("Parcel value", f"{unit * parcel['area_m2']:,.0f} TL")
                st.caption(f"Model {b['version']} ({b['model_name']}), trained {b['created']}")
                with st.expander("Location features (computed locally from the stored layers)"):
                    st.dataframe(feats.T.rename(columns={0: "value"}).round(3), width="stretch")

st.markdown("##### Listings (filtered)")
show_table(sel[["point_id", "ilan_tarihi", "imar_cat", "area_m2", "fiyat_tl", "unit_tl_m2"]
               + [c for c in ("pred_oof_tl_m2", "price_ratio", "value_class") if c in sel]])
