import folium
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from streamlit_folium import st_folium

from common import CFG, P, show_table, add_raster, base_map, grid_median, pred_raster, registry, require_model

b = require_model()
v = b["version"]
st.header("Land price index")
r = pred_raster("price_index")
if r is None:
    st.warning("Run the mapping step first.")
    st.stop()
idx, tr, crs = r
med = grid_median()
st.write(f"Each {CFG['features']['grid_res_m']} m grid cell shows its predicted TL/m² as an index: "
         f"**100 = study-area median ({med:,.0f} TL/m²)**, 150 = 50 % above the median. "
         f"Model {v} ({b['model_name']}), {b['created']}.")

view = st.radio("Unit", ["Grid cells", "Mahalle (if boundaries available)"], horizontal=True)
m = base_map("idx_basemap")
mp = P.outputs / f"mahalle_index_{v}.geojson"
if view.startswith("Mahalle") and mp.exists():
    g = gpd.read_file(mp).dropna(subset=["price_index"])
    folium.Choropleth(g.__geo_interface__, data=g, columns=["mahalle", "price_index"],
                      key_on="feature.properties.mahalle", fill_color="RdYlBu_r", fill_opacity=.75,
                      legend_name="Price index (median = 100)", bins=[0, 60, 80, 90, 110, 125, 150, 1000]).add_to(m)
    folium.GeoJson(g, style_function=lambda _: {"fillOpacity": 0, "weight": .5, "color": "#333"},
                   tooltip=folium.GeoJsonTooltip(["mahalle", "median_tl_m2", "price_index"])).add_to(m)
    st_folium(m, height=560, use_container_width=True, key="idxmap_m", returned_objects=[])
    show_table(g.drop(columns="geometry").sort_values("price_index", ascending=False).round({"price_index": 1}))
else:
    if view.startswith("Mahalle"):
        st.info("No mahalle boundary layer (data/layers/mahalle.geojson); showing grid cells.")
    add_raster(m, idx, tr, crs, "Price index", "RdYlBu_r", 50, 200, "Land price index (median = 100)", key=v)
    st_folium(m, height=560, use_container_width=True, key="idxmap", returned_objects=[])

c1, c2 = st.columns(2)
vals = idx[np.isfinite(idx)]
classes = [(0, 60, "Very low"), (60, 85, "Low"), (85, 115, "Average"), (115, 150, "High"), (150, 1e9, "Very high")]
c1.markdown("**Index classes (share of study area)**")
c1.table({"Class": [c[2] for c in classes], "Index range": [f"{c[0]}–{c[1] if c[1] < 1e9 else '∞'}" for c in classes],
          "Share %": [round(float(np.mean((vals >= a) & (vals < bb)) * 100), 1) for a, bb, _ in classes]})
fig, ax = plt.subplots(figsize=(5, 3))
ax.hist(np.clip(vals, 0, 300), bins=60, color="#3b6ea8")
ax.axvline(100, color="k", ls="--")
ax.set_xlabel("Price index"); ax.set_ylabel("cells")
c2.pyplot(fig)
