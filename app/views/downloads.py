import io
import zipfile

import streamlit as st

from common import P, ROOT, listings, pred_raster, require_model
from src.dataset import to_gdf
from src.mapping import grid_table

b = require_model()
v = b["version"]
st.header("Downloads")
st.caption(f"Active model {v} ({b['model_name']}, {b['created']}). All files are produced by this backend.")

df = listings()
c1, c2 = st.columns(2)
with c1:
    st.markdown("**Listings with predictions & value class**")
    st.download_button("value_points.csv", df.to_csv(index=False).encode("utf-8"), f"value_points_{v}.csv")
    st.download_button("value_points.geojson", to_gdf(df).to_json().encode("utf-8"), f"value_points_{v}.geojson")
    st.markdown("**Prediction grid**")
    for kind, lab in (("pred_unit_tl_m2", "Predicted TL/m² GeoTIFF"), ("price_index", "Price index GeoTIFF")):
        p = P.outputs / f"{kind}_{v}.tif"
        if p.exists():
            st.download_button(lab, p.read_bytes(), p.name)
    if st.button("Prepare grid CSV (cell centres, TL/m², index)"):
        a, tr, _ = pred_raster("pred_unit_tl_m2")
        i, _, _ = pred_raster("price_index")
        st.download_button("grid CSV", grid_table(a, i, tr).to_csv(index=False).encode("utf-8"), f"grid_{v}.csv")
with c2:
    st.markdown("**Model and reports**")
    files = [P.outputs / f"model_comparison_{v}.csv", P.outputs / f"tuning_results_{v}.csv",
             P.outputs / f"shap_importance_{v}.csv", P.outputs / "morans_i.json", P.data_dictionary,
             P.outputs / f"mahalle_index_{v}.csv"]
    for p in files:
        if p.exists():
            st.download_button(p.name, p.read_bytes(), p.name, key=str(p))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in list(P.outputs.glob(f"*_{v}.*")) + [P.outputs / "lisa_map.png", P.data_dictionary,
                                                      P.value_points_csv, P.regression_csv]:
            if p.exists():
                z.write(p, p.name)
    st.download_button("All results of this version (ZIP)", buf.getvalue(), f"valuation_results_{v}.zip",
                       type="primary")
    st.markdown("**Templates**")
    for p in sorted((ROOT / "templates").glob("upload_*")):
        st.download_button(p.name, p.read_bytes(), p.name, key="t" + p.name)
