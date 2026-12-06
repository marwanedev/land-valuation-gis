"""Page frame: header, footer and a small stylesheet (black, white and grey only)."""
import streamlit as st

from common import CFG, P, PROJ

CSS = """
<style>
.block-container { max-width: 1180px; padding-top: 4rem; }
.stApp h1, .stApp h2, .stApp h3, .site-title { font-family: Georgia, "Times New Roman", serif !important; color: #111; font-weight: 600 !important; }
.stApp h2 { font-size: 1.45rem !important; }
.stApp h3 { font-size: 1.15rem !important; }
.site-head { border-bottom: 1px solid #ccc; padding-bottom: .7rem; margin-bottom: 1.4rem; }
.site-course { font-size: .72rem; letter-spacing: .08em; text-transform: uppercase; color: #777; }
.site-title { font-size: 1.55rem; line-height: 1.25; margin: .25rem 0 .4rem; }
.site-people { font-size: .9rem; color: #333; line-height: 1.6; }
.site-note { border-left: 3px solid #888; padding: .35rem .8rem; margin: -.4rem 0 1.4rem; font-size: .85rem; color: #333; }
.site-foot { border-top: 1px solid #ccc; margin-top: 2.5rem; padding-top: .7rem; font-size: .8rem; color: #666; line-height: 1.6; }
</style>
"""


def header():
    st.markdown(CSS, unsafe_allow_html=True)
    sa = CFG["study_area"]
    members = " &nbsp;/&nbsp; ".join(f"{m['name']} ({m['number']})" for m in PROJ["members"])
    st.markdown(f"""<div class="site-head">
<div class="site-course">{PROJ['course']} &nbsp;|&nbsp; {sa['name']}, {sa['province']}</div>
<div class="site-title">{PROJ['title']}</div>
<div class="site-people">{members}<br>Supervisor: {PROJ['supervisor']}</div>
</div>
<div class="site-note"><b>Note:</b> All values are model estimates for guidance only. They are not an official
appraisal by a licensed valuation expert (SPK lisanslı değerleme uzmanı).</div>""", unsafe_allow_html=True)
    if P.is_demo():
        st.error("Demo mode: synthetic data, not real listings.")


def footer():
    names = ", ".join(m["name"] for m in PROJ["members"])
    st.markdown(f"""<div class="site-foot">
{PROJ['title']}. {names}. Supervisor: {PROJ['supervisor']}.<br>
The values are model estimates for guidance only. They are not an official appraisal by a licensed valuation expert.
</div>""", unsafe_allow_html=True)
