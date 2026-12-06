import folium
import streamlit as st
from streamlit_folium import st_folium

from common import IMAR_CATS, show_table, add_listings, base_map, listings, require_model

b = require_model()
st.header("Search listings")
st.write("Filter by budget, area and zoning. Results are sorted by best value first.")
df = listings()
c1, c2, c3 = st.columns(3)
budget = c1.number_input("Maximum budget (TL)", 0.0, 1e11, float(df.fiyat_tl.quantile(.6).round(-4)), step=50000.0)
amin, amax = c2.slider("Area (m²)", 0, int(df.area_m2.max()) + 1,
                       (0, int(df.area_m2.quantile(.95))), step=50)
imar = c3.multiselect("İmar durumu", IMAR_CATS, default=[c for c in IMAR_CATS if c in set(df.imar_cat)])
top = st.slider("Highlight the best N", 1, 30, 10)

res = df[(df.fiyat_tl <= budget) & df.area_m2.between(amin, amax) & df.imar_cat.isin(imar)].copy()
if "price_ratio" not in res:
    st.warning("Run the mapping step first so listings have predicted values.")
    st.stop()
res["value_score"] = (1 / res.price_ratio).round(3)       # >1 = cheaper than predicted
res = res.sort_values("value_score", ascending=False)
st.write(f"**{len(res)}** listings match. Value score = predicted / asking unit price (higher = better value).")

m = base_map("search_basemap")
add_listings(m, res.iloc[top:], name="Other matches", radius=4)
best = res.head(top)
for i, r in enumerate(best.itertuples(), 1):
    folium.Marker([r.latitude, r.longitude], tooltip=f"#{i} {r.point_id}, score {r.value_score}").add_to(m)
st_folium(m, height=520, use_container_width=True, key="searchmap", returned_objects=[])
cols = ["point_id", "imar_cat", "area_m2", "fiyat_tl", "unit_tl_m2", "pred_oof_tl_m2", "value_score", "value_class",
        "ilan_tarihi", "latitude", "longitude"]
show_table(res[cols])
st.download_button("Download results (CSV)", res[cols].to_csv(index=False).encode("utf-8"), "search_results.csv")
