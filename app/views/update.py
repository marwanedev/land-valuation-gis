import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from common import P, ROOT, show_table, add_raster, base_map, pred_raster, registry
from src.meta import OSM_LABELS
from src.model import load_registry, save_registry
from src.update import ingest_layer, ingest_listings, retrain_and_map

st.header("Upload and update")

t1, t2, t3, t4 = st.tabs(["1 · Upload listings (labels)", "2 · Upload feature data", "3 · Retrain & compare",
                          "Model versions"])

with t1:
    st.write("Upload new **Satılık Arsa** listings as CSV or GeoJSON following the template. Columns are "
             "checked (names, numbers, dates) and every coordinate must lie inside the study area.")
    tpl = (ROOT / "templates" / "upload_listings_template.csv").read_bytes()
    st.download_button("Download CSV template", tpl, "upload_listings_template.csv")
    st.download_button("Download GeoJSON template",
                       (ROOT / "templates" / "upload_listings_template.geojson").read_bytes(),
                       "upload_listings_template.geojson")
    f = st.file_uploader("Listings file", type=["csv", "geojson", "json"], key="up_list")
    if f is not None and st.button("Validate and add", type="primary"):
        added, errors, warns = ingest_listings(P, f, f.name)
        for w in warns:
            st.warning(w)
        if len(errors):
            st.error(f"{len(errors)} problem(s) found. These rows were not added:")
            st.dataframe(errors, hide_index=True, width="stretch")
        if len(added):
            st.success(f"{len(added)} listings added (features computed locally). Go to tab 3 to retrain.")
            show_table(added[["point_id", "ilan_tarihi", "imar_cat", "area_m2", "fiyat_tl", "unit_tl_m2"]])
            st.cache_data.clear()

with t2:
    st.write("Add facilities that influence land value (e.g. a new school or a newly opened metro station). "
             "CSV template: `layer,name,latitude,longitude` or a GeoJSON of points/lines/polygons. "
             "The distance rasters are rebuilt locally and the features of all listings are recomputed.")
    st.download_button("Download feature CSV template",
                       (ROOT / "templates" / "upload_features_template.csv").read_bytes(),
                       "upload_features_template.csv")
    layer = st.selectbox("Target layer (if the file has no 'layer' column)", ["(from file)"] + list(OSM_LABELS),
                         format_func=lambda k: OSM_LABELS.get(k, k))
    f2 = st.file_uploader("Feature file", type=["csv", "geojson", "json"], key="up_feat")
    if f2 is not None and st.button("Validate and add features", type="primary"):
        with st.spinner("Rebuilding the feature stack…"):
            g, errs = ingest_layer(P, f2, f2.name, None if layer == "(from file)" else layer)
        for e in errs:
            st.error(e)
        if g is not None:
            st.success(f"{len(g)} features added to {sorted(set(g.layer))}. Retrain in tab 3 to use them.")
            st.cache_resource.clear(); st.cache_data.clear()

with t3:
    reg = registry()
    act = next((e for e in reg["versions"] if e["version"] == reg["active"]), None)
    n_up = len(pd.read_csv(P.uploaded_listings)) if P.uploaded_listings.exists() else 0
    st.write(f"Active model: **{reg['active']}** ({act['model'] if act else '-'}, {act['created'] if act else '-'}). "
             f"Uploaded listings so far: {n_up}.")
    retune = st.checkbox("Re-tune hyper-parameters of all 3 models (slow, several minutes)", False)
    note = st.text_input("Version note", "update with uploaded data")
    if st.button("Retrain model and regenerate maps", type="primary"):
        logbox = st.empty()
        lines = []
        def log(*a):
            lines.append(" ".join(str(x) for x in a))
            logbox.code("\n".join(lines[-12:]))
        with st.spinner("Training…"):
            res = retrain_and_map(P, retune=retune, note=note, log=log)
        st.session_state.update_res = {"old": res["old"]["version"] if res["old"] else None,
                                       "new": res["new"]["version"], "hold": res["holdout_old_model_on_new_listings"],
                                       "n_new": res["n_new"]}
        st.cache_resource.clear(); st.cache_data.clear()
        st.rerun()
    r = st.session_state.get("update_res")
    if r:
        reg = registry()
        rows = [e for e in reg["versions"] if e["version"] in (r["old"], r["new"])]
        st.success(f"New model {r['new']} is active.")
        st.markdown("**Accuracy before and after the update** (spatial block CV, TL/m²)")
        st.dataframe(pd.DataFrame(rows)[["version", "created", "model", "n_train", "R2", "RMSE", "MAE",
                                         "grid_median_tl_m2", "note"]].round(3), hide_index=True)
        if r["hold"]:
            h = r["hold"]
            st.info(f"Old model {r['old']} tested on the {h['n']} newly added listings: R² {h['R2']:.2f}, "
                    f"RMSE {h['RMSE']:,.0f} TL/m², MAPE {h['MAPE_%']:.0f}%")
        if r["old"]:
            c1, c2 = st.columns(2)
            for col, ver in ((c1, r["old"]), (c2, r["new"])):
                rr = pred_raster("price_index", ver)
                if rr is None:
                    continue
                with col:
                    e = next(e for e in reg["versions"] if e["version"] == ver)
                    st.markdown(f"**Price index {ver}** ({e['created']})")
                    m = base_map(f"upd_bm_{ver}")
                    add_raster(m, rr[0], rr[1], rr[2], f"Index {ver}", "RdYlBu_r", 50, 200,
                               f"Price index {ver}", key=ver)
                    st_folium(m, height=380, use_container_width=True, key=f"updmap{ver}", returned_objects=[])
            a = pred_raster("pred_unit_tl_m2", r["old"]); bb = pred_raster("pred_unit_tl_m2", r["new"])
            if a is not None and bb is not None and a[0].shape == bb[0].shape:
                d = (bb[0] / a[0] - 1) * 100
                st.write(f"Median change of predicted TL/m² between versions: **{np.nanmedian(d):+.1f}%**")

with t4:
    reg = registry()
    st.dataframe(pd.DataFrame(reg["versions"]).drop(columns=["params"], errors="ignore").round(3),
                 hide_index=True, width="stretch")
    vs = [e["version"] for e in reg["versions"]]
    if vs:
        pick = st.selectbox("Activate version (rollback)", vs, index=vs.index(reg["active"]))
        if st.button("Set active") and pick != reg["active"]:
            r2 = load_registry(P); r2["active"] = pick; save_registry(P, r2)
            st.cache_resource.clear(); st.cache_data.clear()
            st.success(f"{pick} is now active."); st.rerun()
