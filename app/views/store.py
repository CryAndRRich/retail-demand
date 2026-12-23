"""Author: Tran Nam Hai"""

import altair as alt
import pandas as pd
import streamlit as st

from app import forecast as fc
from app.views.common import CATEGORY_NAMES, chart, colors, get_forecast, get_reorder


def demand_chart(history: pd.DataFrame, forecast: pd.DataFrame) -> alt.LayerChart:
    palette = colors()
    past = history[history["open"] == 1].melt("date", ["units_demand", "units_sold"],
                                              "series", "units")
    past["series"] = past["series"].map({"units_demand": "Demand", "units_sold": "Sold"})
    future = forecast[forecast["open"] == 1].assign(series="Forecast")
    scale = alt.Scale(domain=["Demand", "Sold", "Forecast"],
                      range=[palette["neutral"], palette["series"][2], palette["series"][0]])
    color = alt.Color("series:N", scale=scale, title=None, legend=alt.Legend(orient="top"))
    lines = alt.Chart(past).mark_line(strokeWidth=1.5).encode(
        x=alt.X("date:T", title=None), y=alt.Y("units:Q", title="Units per day"), color=color,
        tooltip=[alt.Tooltip("date:T"), "series:N", alt.Tooltip("units:Q", format=",.0f")])
    band = alt.Chart(future).mark_area(opacity=0.2, color=palette["series"][0]).encode(
        x="date:T", y="lower_p05:Q", y2="upper_p95:Q")
    line = alt.Chart(future).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=40)).encode(
        x="date:T", y="forecast:Q", color=color,
        tooltip=[alt.Tooltip("date:T"), alt.Tooltip("forecast:Q", format=",.0f"),
                 alt.Tooltip("lower_p05:Q", title="low (P5)", format=",.0f"),
                 alt.Tooltip("upper_p95:Q", title="high (P95)", format=",.0f"),
                 alt.Tooltip("promo:Q", title="promo day")])
    today = alt.Chart(pd.DataFrame({"date": [fc.assets()["origin"]]})).mark_rule(
        strokeDash=[4, 4], color=palette["neutral"]).encode(x="date:T")
    return lines + band + line + today


def order_chart(order: dict) -> alt.LayerChart:
    palette = colors()
    expected, target = order["expected_demand"], order["order_up_to"]
    after_stock = target - order["stock_on_hand"]
    after_order = after_stock - order["on_order"]
    steps = pd.DataFrame([
        ("Expected demand", 0, expected, "add"),
        ("Safety stock", expected, target, "add"),
        ("Stock on hand", target, after_stock, "subtract"),
        ("Already on order", after_stock, after_order, "subtract"),
        ("Order quantity", 0, order["order_quantity"], "result"),
    ], columns=["step", "start", "end", "kind"])
    steps["value"] = (steps["end"] - steps["start"]).abs()
    scale = alt.Scale(domain=["add", "subtract", "result"],
                      range=[palette["series"][0], palette["series"][1], palette["total"]])
    x_axis = alt.X("step:N", sort=None, title=None, axis=alt.Axis(labelAngle=0))
    bars = alt.Chart(steps).mark_bar(size=48, cornerRadius=4).encode(
        x=x_axis, y=alt.Y("start:Q", title="Units"), y2="end:Q",
        color=alt.Color("kind:N", scale=scale, legend=None),
        tooltip=["step:N", alt.Tooltip("value:Q", title="units", format=",.0f")])
    labels = alt.Chart(steps).transform_calculate(top="max(datum.start, datum.end)").mark_text(
        dy=-8, color=palette["text"]).encode(x=x_axis, y="top:Q",
                                             text=alt.Text("value:Q", format=",.0f"))
    return bars + labels


def page() -> None:
    st.title("Store forecast and weekly order")
    st.caption("Pick a store and a category. The model forecasts the next 14 days and "
               "suggests how many units to order today.")
    left, middle, right = st.columns(3)
    store = left.selectbox("Store", fc.stores())
    category = middle.selectbox("Category", list(CATEGORY_NAMES),
                                format_func=CATEGORY_NAMES.get)
    level = right.radio("Service level", [0.90, 0.95, 0.99], index=1, horizontal=True,
                        format_func=lambda value: f"{value:.0%}",
                        help="Chance that the stock covers demand until the next order "
                             "arrives.")

    forecast, source = get_forecast(store, category)
    history = fc.history(store, category)
    with st.container(border=True):
        st.markdown("**Demand: last 120 days and the next 14 days**")
        chart(demand_chart(history, forecast), height=320)
        st.caption(f"Forecast source: {source}. The shaded band holds 90% of the outcomes "
                   "(P5 to P95). Days the store is closed are not drawn. Demand above sold "
                   "means the shelf was empty that day.")

    stock_default = float(fc.stock_on_hand(store, category))
    inputs, results = st.columns([1, 2])
    with inputs.container(border=True):
        st.markdown("**Order inputs**")
        stock = st.number_input("Stock on hand (units)", min_value=0.0, value=stock_default,
                                step=1.0, help="Default: stock at the end of the last day.")
        on_order = st.number_input("Units already on order", min_value=0.0, value=0.0,
                                   step=1.0)
    order = get_reorder(store, category, stock, on_order, level)
    week = forecast["forecast"].head(7).sum()
    daily = forecast["forecast"].mean()
    with results.container(border=True):
        st.markdown("**Suggested order today**")
        tiles = st.columns(4)
        tiles[0].metric("Order quantity", f"{order['order_quantity']:,} units")
        tiles[1].metric("Forecast, next 7 days", f"{week:,.0f}")
        tiles[2].metric("Days of cover", f"{stock / daily:.1f}" if daily else "n/a",
                        help="Stock on hand divided by the average forecast per day.")
        tiles[3].metric("Lead time", f"{order['lead_time_days']} days")

    with st.container(border=True):
        st.markdown("**How the order quantity is built**")
        chart(order_chart(order), height=280)
        st.caption(f"The order must cover demand until the next order arrives: lead time "
                   f"{order['lead_time_days']} days plus 7 days to the next weekly order "
                   f"({order['protection_days']} days). Safety stock covers forecast error at "
                   f"the chosen service level. The result is rounded up and never below 0.")

    with st.expander("Daily forecast table"):
        table = forecast[["date", "open", "promo", "forecast", "lower_p05", "upper_p95"]].copy()
        table["date"] = pd.to_datetime(table["date"]).dt.date
        st.dataframe(table.round(1), hide_index=True, width="stretch")
