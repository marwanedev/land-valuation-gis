import folium
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from common import (CFG, CLASS_COLORS, base_map, classify, inside, listings, parcel_inputs, predict_at,
                    require_model)
from src.meta import IMAR_CATS, TAPU_CATS
from src.model import predict_unit

b = require_model()
st.header("Fair-price check")
st.write("Is the asking price fair? Compare it with the model's predicted value.")
band = st.slider("Fair band (±%)", 5, 30, int(CFG["model"]["fair_band"] * 100)) / 100

mode = st.radio("Listing", ["Enter a new listing", "Select an existing listing"], horizontal=True)
df = listings()

if mode == "Select an existing listing":
    pid = st.selectbox("Listing (point_id)", df.point_id)
    r = df[df.point_id == pid].iloc[0]
    lat, lon = r.latitude, r.longitude
    area, asking = float(r.area_m2), float(r.fiyat_tl)
    parcel = {"imar_cat": r.imar_cat, "area_m2": area, "tapu_cat": r.tapu_cat,
              "emsal": r.emsal if np.isfinite(r.emsal) else np.nan,
              "gabari": r.gabari if np.isfinite(r.gabari) else np.nan}
    in_train = pid in set(b["train_ids"])
    if in_train and np.isfinite(r.get("pred_oof_tl_m2", np.nan)):
        unit = float(r.pred_oof_tl_m2)
        st.caption("This listing was used for training, so its out-of-fold prediction (model trained without "
                   "its spatial block) is used.")
    else:
        unit = float(predict_unit(b, df[df.point_id == pid])[0])
else:
    st.markdown("**1. Location:** click on the map or type the coordinates")
    m = base_map("fp_basemap")
    if "fp_pt" in st.session_state:
        folium.Marker(st.session_state.fp_pt, icon=folium.Icon(color="red")).add_to(m)
    out = st_folium(m, height=380, use_container_width=True, key="fpmap", returned_objects=["last_clicked"])
    if out and out.get("last_clicked"):
        st.session_state.fp_pt = [out["last_clicked"]["lat"], out["last_clicked"]["lng"]]
    c = b["reference"]
    d0 = st.session_state.get("fp_pt", [None, None])
    c1, c2 = st.columns(2)
    lat = c1.number_input("Latitude", value=float(d0[0] or df.latitude.median()), format="%.6f")
    lon = c2.number_input("Longitude", value=float(d0[1] or df.longitude.median()), format="%.6f")
    st.markdown("**2. Parcel details and asking price**")
    parcel, asking = parcel_inputs("fp_", c, with_price=True)
    area = parcel["area_m2"]
    if not inside(lat, lon):
        st.error("The location is outside the study area.")
        st.stop()
    if not asking:
        st.info("Enter the asking price (TL).")
        st.stop()
    unit, _ = predict_at(b, lat, lon, parcel)

asking_unit = asking / area
pred_total = unit * area
ratio = asking_unit / unit
cls = classify(asking_unit, unit, band)
st.divider()
c = st.columns(4)
c[0].metric("Asking", f"{asking:,.0f} TL", f"{asking_unit:,.0f} TL/m²", delta_color="off")
c[1].metric("Predicted value", f"{pred_total:,.0f} TL", f"{unit:,.0f} TL/m²", delta_color="off")
c[2].metric("Difference", f"{(ratio - 1) * 100:+.1f} %")
c[3].metric("Result", cls)
lo, hi = unit * (1 - band) * area, unit * (1 + band) * area
st.write(f"Fair range (±{band:.0%}): **{lo:,.0f} – {hi:,.0f} TL** "
         f"({unit * (1 - band):,.0f} – {unit * (1 + band):,.0f} TL/m²).")
rm = b["metrics"]
st.caption(f"Model {b['version']} {b['model_name']} · spatial-CV R² {rm['R2']:.2f}, RMSE {rm['RMSE']:,.0f} TL/m², "
           f"MAPE {rm['MAPE_%']:.0f}%. Small differences are within the model error.")
res = pd.DataFrame([{"latitude": lat, "longitude": lon, **parcel, "asking_tl": asking,
                     "asking_tl_m2": asking_unit, "pred_tl_m2": unit, "pred_total_tl": pred_total,
                     "diff_pct": (ratio - 1) * 100, "class": cls, "band": band, "model_version": b["version"]}])
st.download_button("Download this check (CSV)", res.to_csv(index=False).encode("utf-8"), "fair_price_check.csv")
