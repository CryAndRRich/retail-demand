# Owners: Hai, Duc
import os
import sys
import time
from pathlib import Path

import altair as alt
import pandas as pd
import requests
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import forecast as fc  # noqa: E402

DATA = fc.DATA
CATEGORIES = list(fc.LEAD_TIME)


def api_url() -> str:
    try:
        url = st.secrets.get("API_URL", "")
    except Exception:
        url = ""
    return (url or os.environ.get("API_URL", "")).rstrip("/")


def call_api(path: str, params: dict):
    url = api_url()
    if not url:
        return None
    for attempt in range(3):
        try:
            r = requests.get(f"{url}{path}", params=params, timeout=40)
            if r.status_code == 200:
                return r.json()
            return None
        except requests.RequestException:
            if attempt < 2:
                time.sleep(5)
    return None


def get_forecast(store: int, category: str) -> tuple:
    js = call_api("/forecast", {"store": store, "category": category, "days": 14})
    if js is None:
        f = fc.forecast(store, category, 14).rename(columns={"lo": "lower_p05", "hi": "upper_p95"})
        return f, "local model"
    f = pd.DataFrame(js["days"])
    f["date"] = pd.to_datetime(f["date"])
    return f, "API"


def get_reorder(store: int, category: str, stock: float, on_order: float, level: float) -> dict:
    params = {"store": store, "category": category, "stock_on_hand": stock,
              "on_order": on_order, "service_level": level}
    js = call_api("/reorder", params)
    return js if js is not None else fc.reorder(store, category, stock, on_order, level)


def forecast_page() -> None:
    st.header("Store forecast and weekly order")
    c1, c2 = st.columns(2)
    store = c1.selectbox("Store", fc.stores())
    category = c2.selectbox("Category", CATEGORIES)

    f, source = get_forecast(store, category)
    h = fc.history(store, category)
    hist = h[h["open"] == 1].melt("date", ["units_demand", "units_sold"], "series", "units")
    hist["series"] = hist["series"].map({"units_demand": "demand", "units_sold": "sold"})
    fo = f[f["open"] == 1]

    base = alt.Chart(hist).mark_line(strokeWidth=1).encode(
        x=alt.X("date:T", title=None), y=alt.Y("units:Q", title="units per day"),
        color=alt.Color("series:N", scale=alt.Scale(domain=["demand", "sold", "forecast"],
                                                     range=["#8d99ae", "#6a994e", "#2a6f97"])))
    band = alt.Chart(fo).mark_area(opacity=0.25, color="#2a6f97").encode(
        x="date:T", y="lower_p05:Q", y2="upper_p95:Q")
    line = alt.Chart(fo.assign(series="forecast")).mark_line(point=True).encode(
        x="date:T", y="forecast:Q", color="series:N")
    st.altair_chart((base + band + line).properties(height=320), use_container_width=True)
    st.caption(f"Forecast source: {source}. Band = P5-P95 from backtest errors. "
               "Closed days are not drawn (forecast 0).")

    st.subheader("Suggested order today")
    c1, c2, c3 = st.columns(3)
    stock = c1.number_input("Stock on hand (units)", min_value=0.0,
                            value=float(fc.stock_on_hand(store, category)), step=1.0)
    on_order = c2.number_input("Units already on order", min_value=0.0, value=0.0, step=1.0)
    level = c3.selectbox("Service level", [0.90, 0.95, 0.99], index=1)
    r = get_reorder(store, category, stock, on_order, level)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Order quantity", f"{r['order_quantity']} units")
    m2.metric("Expected demand", f"{r['expected_demand']:.0f}",
              help=f"over lead time + 7 days = {r['protection_days']} days")
    m3.metric("Safety stock", f"{r['safety_stock']:.0f}")
    m4.metric("Order-up-to level", f"{r['order_up_to']:.0f}")

    with st.expander("Daily forecast table"):
        show = f[["date", "open", "promo", "forecast", "lower_p05", "upper_p95"]].copy()
        show["date"] = pd.to_datetime(show["date"]).dt.date
        st.dataframe(show.round(1), hide_index=True, width="stretch")


def read(name: str):
    path = DATA / name
    return pd.read_csv(path) if path.exists() else None


def policy_page() -> None:
    st.header("Forecast policy vs current rule (June-July 2015 replay)")
    kpis = read("policy_kpis.csv")
    if kpis is not None:
        st.dataframe(kpis, hide_index=True, width="stretch")
    bt = read("backtest_overall.csv")
    if bt is not None:
        st.subheader("Backtest accuracy (8 folds, 14 days ahead)")
        st.dataframe(bt, hide_index=True, width="stretch")

    st.header("Monitoring")
    wk = read("weekly_by_category.csv")
    if wk is not None:
        chart = alt.Chart(wk).mark_line(point=True).encode(
            x=alt.X("week:O", title="production week"), y=alt.Y("wape:Q", title="WAPE (%)"),
            color="category_id:N")
        st.altair_chart(chart.properties(height=280), use_container_width=True)
    for name, title in [("triggers.csv", "Retraining triggers, real stream"),
                        ("triggers_shock.csv", "Retraining triggers, food_drinks -25% shock"),
                        ("shock_retrain_effect.csv", "Shock: WAPE with and without retraining")]:
        t = read(name)
        if t is not None:
            st.subheader(title)
            st.dataframe(t, hide_index=True, width="stretch")


st.set_page_config(page_title="Retail demand forecast", layout="wide")
page = st.sidebar.radio("Page", ["Store forecast", "Policy and monitoring"])
st.sidebar.caption("API: " + (api_url() or "not set, using the local model"))
forecast_page() if page == "Store forecast" else policy_page()
