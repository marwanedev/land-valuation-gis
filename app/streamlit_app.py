"""Entry point:  streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="Land Parcel Valuation - Serdivan", layout="wide", initial_sidebar_state="collapsed")

import layout  # noqa: E402

V = Path(__file__).resolve().parent / "views"
pg = st.navigation([
    st.Page(V / "map_view.py", title="Map", default=True),
    st.Page(V / "price_index.py", title="Price index"),
    st.Page(V / "fair_price.py", title="Fair price"),
    st.Page(V / "search.py", title="Search"),
    st.Page(V / "scenarios.py", title="Scenarios"),
    st.Page(V / "update.py", title="Data"),
    st.Page(V / "downloads.py", title="Downloads"),
    st.Page(V / "about.py", title="About"),
], position="top")

layout.header()          # title, members and supervisor on every page
pg.run()
layout.footer()
