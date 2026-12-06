import json

import pandas as pd
import streamlit as st

from common import CFG, P, PROJ, ROOT, require_model
from src.meta import META, SPATIAL_FEATURES

b = require_model()
v = b["version"]
st.header("Model and method")

c = CFG["collection"]
st.markdown(f"""
**Study area:** {CFG['study_area']['name']}, {CFG['study_area']['province']} · **Listings collected manually:**
{c['start']} … {c['end']} ({c['source']}). Seller names and phone numbers were not recorded; İlan No and URLs
are kept only in the private report appendix.

**Workflow:** manual listing collection → parcel centroid coordinates → unit price `unit_tl_m2 = Fiyat / m²` →
22 features (5 ad details + 10 Sentinel-2 / VIIRS / SRTM / WorldCover / GHSL features + 7 OpenStreetMap
distances) → spatial regression dataset → Global Moran's I & LISA → Random Forest, XGBoost, LightGBM tuned with
spatial block cross-validation ({CFG['model']['cv_block_m']} m blocks) → SHAP → {CFG['features']['grid_res_m']} m
value map and price index → this decision-support system.

**Standalone backend:** the trained model, the data and all processing (upload, retraining, prediction, map
generation) run on this server. All feature layers are stored locally in `feature_stack.tif`; no Google Earth Engine,
Google Maps or other external API is called while the app runs. The OpenStreetMap basemap is optional.

[GitHub]({PROJ['github_url']}) · DOI [{PROJ['zenodo_doi']}](https://doi.org/{PROJ['zenodo_doi']})
""")

st.subheader(f"Model comparison, spatial block CV ({v})")
st.dataframe(pd.DataFrame(b["comparison"]).round(3), hide_index=True, width="stretch")
r = b["metrics_random_cv"]
st.caption(f"Best model: {b['model_name']} {b['params']}. Random 5-fold CV of the same model (optimistic, ignores "
           f"spatial autocorrelation): R² {r['R2']:.3f}, RMSE {r['RMSE']:,.0f} TL/m².")
p = P.outputs / f"tuning_results_{v}.csv"
if p.exists():
    with st.expander("All hyper-parameter tuning runs"):
        st.dataframe(pd.read_csv(p).round(3), hide_index=True, width="stretch")

st.markdown("### SHAP explanation of the best model")
c1, c2 = st.columns(2)
for col, n in ((c1, f"shap_beeswarm_{v}.png"), (c2, f"shap_bar_{v}.png")):
    if (P.outputs / n).exists():
        col.image(str(P.outputs / n))

st.markdown("### Spatial autocorrelation of land value")
mi = P.outputs / "morans_i.json"
if mi.exists():
    d = json.loads(mi.read_text())
    st.write(f"Global Moran's I = **{d['morans_I']:.3f}** (expected {d['expected_I']:.3f}, z = {d['z']:.2f}, "
             f"pseudo p = {d['p_sim']:.3f}, {d['weights']}, n = {d['n']}). LISA clusters: {d['lisa_counts']}")
if (P.outputs / "lisa_map.png").exists():
    st.image(str(P.outputs / "lisa_map.png"), width=650)

s2 = ROOT / "docs" / "figures" / "sentinel2_rgb.png"
if s2.exists():
    st.markdown("### Sentinel-2 RGB image of the study area")
    st.image(str(s2), width=650, caption=f"Sentinel-2 L2A true colour (B4/B3/B2), image date "
             f"{CFG['features']['gee'].get('s2_rgb_figure_date', 'see report')} (Copernicus, Google Earth Engine)")

st.markdown("### Features: source, date and resolution")
st.dataframe(pd.DataFrame([{"feature": k, "unit": META[k][0], "source": META[k][1], "date": META[k][2],
                            "resolution": META[k][3]} for k in
                           ["imar_cat", "emsal", "gabari", "area_m2", "tapu_cat"] + SPATIAL_FEATURES]),
             hide_index=True, width="stretch")
