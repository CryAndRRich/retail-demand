"""Author: Tran Nam Hai"""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.views import monitoring, overview, policy, store
from app.views.common import api_url

st.set_page_config(page_title="Retail demand forecast", page_icon=":material/storefront:",
                   layout="wide")
pages = [
    st.Page(overview.page, title="Overview", icon=":material/home:", url_path="overview",
            default=True),
    st.Page(store.page, title="Store forecast", icon=":material/storefront:", url_path="store"),
    st.Page(policy.page, title="Ordering policy", icon=":material/inventory_2:",
            url_path="policy"),
    st.Page(monitoring.page, title="Monitoring", icon=":material/monitoring:",
            url_path="monitoring"),
]
current = st.navigation(pages)
with st.sidebar:
    st.caption("Forecast source: " + ("API on Render" if api_url() else "local model"))
    st.caption("Light or dark mode: open the menu at the top right, then Settings.")
current.run()
