"""Author: Ngo Nguyen Ngoc"""

import altair as alt
import pandas as pd
import streamlit as st

from app.views.common import CATEGORY_NAMES, MODEL_NAMES, POLICY_NAMES, chart, colors, read

METRICS = {
    "Stockout rate (%)": "stockout_rate",
    "Total cost (EUR)": "total_cost_eur",
    "Days of cover": "days_of_cover",
    "Fill rate (%)": "fill_rate",
}


def policy_scale() -> alt.Scale:
    palette = colors()
    return alt.Scale(domain=list(POLICY_NAMES.values()),
                     range=[palette["neutral"]] + palette["ramp"])


def policy_charts(kpis: pd.DataFrame, column: str, label: str) -> None:
    kpis = kpis.assign(policy=kpis["policy"].map(POLICY_NAMES))
    color = alt.Color("policy:N", scale=policy_scale(), title=None,
                      legend=alt.Legend(orient="top"))
    number = ",.0f" if column == "total_cost_eur" else ",.2f"
    tooltip = ["policy:N", alt.Tooltip(f"{column}:Q", title=label, format=number)]
    total = kpis[kpis["category_id"] == "all"]
    left, right = st.columns([1, 2])
    with left.container(border=True):
        st.markdown("**All categories**")
        bars = alt.Chart(total).mark_bar(cornerRadiusEnd=4).encode(
            y=alt.Y("policy:N", sort=None, title=None), x=alt.X(f"{column}:Q", title=label),
            color=alt.Color("policy:N", scale=policy_scale(), legend=None), tooltip=tooltip)
        text = bars.mark_text(align="left", dx=4, color=colors()["text"]).encode(
            text=alt.Text(f"{column}:Q", format=number))
        chart(bars + text, height=260)
    by_category = kpis[kpis["category_id"] != "all"].assign(
        category=lambda frame: frame["category_id"].map(CATEGORY_NAMES))
    with right.container(border=True):
        st.markdown("**By category**")
        chart(alt.Chart(by_category).mark_bar(cornerRadiusEnd=4).encode(
            x=alt.X("category:N", title=None, axis=alt.Axis(labelAngle=0, labelLimit=90)),
            xOffset=alt.XOffset("policy:N", sort=list(POLICY_NAMES.values())),
            y=alt.Y(f"{column}:Q", title=label), color=color,
            tooltip=["category:N"] + tooltip), height=260)


def cost_chart(kpis: pd.DataFrame) -> alt.Chart:
    palette = colors()
    total = kpis[kpis["category_id"] == "all"].assign(
        policy=lambda frame: frame["policy"].map(POLICY_NAMES))
    parts = total.melt("policy", ["holding_cost_eur", "lost_sales_eur"], "part", "eur")
    parts["part"] = parts["part"].map({"holding_cost_eur": "Holding cost",
                                       "lost_sales_eur": "Lost sales"})
    scale = alt.Scale(domain=["Holding cost", "Lost sales"],
                      range=[palette["series"][2], palette["series"][1]])
    return alt.Chart(parts).mark_bar(cornerRadiusEnd=4).encode(
        y=alt.Y("policy:N", sort=None, title=None),
        x=alt.X("eur:Q", title="EUR, June to July 2015", stack="zero"),
        color=alt.Color("part:N", scale=scale, title=None, legend=alt.Legend(orient="top")),
        tooltip=["policy:N", "part:N", alt.Tooltip("eur:Q", format=",.0f")])


def accuracy_chart(backtest: pd.DataFrame) -> alt.LayerChart:
    palette = colors()
    backtest = backtest.assign(name=backtest["model"].map(MODEL_NAMES),
                               ours=backtest["model"] == "lgbm")
    bars = alt.Chart(backtest).mark_bar(cornerRadiusEnd=4).encode(
        y=alt.Y("name:N", sort="x", title=None),
        x=alt.X("wape:Q", title="WAPE (%), lower is better"),
        color=alt.Color("ours:N", scale=alt.Scale(domain=[True, False],
                                                  range=[palette["series"][0], palette["neutral"]]),
                        legend=None),
        tooltip=["name:N", alt.Tooltip("wape:Q", title="WAPE (%)", format=".1f"),
                 alt.Tooltip("mae:Q", title="MAE (units)", format=".1f"),
                 alt.Tooltip("bias:Q", title="bias (%)", format=".1f")])
    text = bars.mark_text(align="left", dx=4, color=palette["text"]).encode(
        text=alt.Text("wape:Q", format=".1f"))
    return bars + text


def page() -> None:
    st.title("Ordering policy")
    st.caption("June to July 2015 replayed day by day for every store and category. Each "
               "policy places a weekly order; stock, stockouts and costs are counted.")
    kpis = read("policy_kpis.csv")
    total = kpis[kpis["category_id"] == "all"].set_index("policy")
    cheapest = total["total_cost_eur"].idxmin()
    saving = 1 - total.loc[cheapest, "total_cost_eur"] / total.loc["current_rule", "total_cost_eur"]
    st.info(f"**{POLICY_NAMES[cheapest]}** has the lowest total cost, "
            f"{saving:.0%} below the current rule, with a stockout rate of "
            f"{total.loc[cheapest, 'stockout_rate']:.2f}% instead of "
            f"{total.loc['current_rule', 'stockout_rate']:.2f}%.")

    label = st.radio("Measure", list(METRICS), horizontal=True)
    policy_charts(kpis, METRICS[label], label)

    left, right = st.columns(2)
    with left.container(border=True):
        st.markdown("**Where the cost comes from**")
        chart(cost_chart(kpis), height=240)
        st.caption("Lost sales are the value of the demand that found an empty shelf. Holding "
                   "cost is 25% a year of the stock value. A higher service level holds more "
                   "stock but loses fewer sales.")
    with right.container(border=True):
        st.markdown("**Forecast accuracy, 8 backtest folds**")
        chart(accuracy_chart(read("backtest_overall.csv")), height=240)
        st.caption("WAPE is the total absolute error divided by total demand, 14 days ahead. "
                   "The current rule is the 28-day mean the stores use today.")
