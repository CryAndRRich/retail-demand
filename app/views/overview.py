"""Author: Pham Trung Hieu"""

import streamlit as st

from app import forecast as fc
from app.views.common import read

STEPS = [
    ("1. Data", "Rossmann sales of 1,115 stores, split into 6 product categories, with weather, "
                "lead times and stock levels."),
    ("2. Forecast", "One LightGBM model predicts daily demand for each store and category, "
                    "14 days ahead, with a P5 to P95 band."),
    ("3. Order", "The forecast sets an order-up-to level for the weekly order. The app turns "
                 "it into an order quantity."),
    ("4. Monitor", "Each week the error, bias and input drift are checked. Clear rules say "
                   "when to retrain the model."),
]


def page() -> None:
    st.title("Retail demand forecast")
    st.markdown("This app helps a store manager decide **how many units to order** for each "
                "product category. It forecasts demand for the next 14 days and turns the "
                "forecast into a suggested order.")

    backtest = read("backtest_overall.csv").set_index("model")["wape"]
    kpis = read("policy_kpis.csv")
    total = kpis[kpis["category_id"] == "all"].set_index("policy")
    new, old = total.loc["forecast_95"], total.loc["current_rule"]

    st.subheader("Main results")
    tiles = st.columns(4)
    tiles[0].metric("Forecast error (WAPE)", f"{backtest['lgbm']:.1f}%",
                    f"{backtest['lgbm'] - backtest['rule_28d']:.1f} points vs current rule",
                    delta_color="inverse", border=True,
                    help="Average absolute error as a share of demand, 8 backtest folds.")
    tiles[1].metric("Stockout rate", f"{new['stockout_rate']:.2f}%",
                    f"{new['stockout_rate'] - old['stockout_rate']:.2f} points",
                    delta_color="inverse", border=True,
                    help="Share of store days with an empty shelf, June to July 2015 replay, "
                         "95% service level.")
    change = (new["total_cost_eur"] / old["total_cost_eur"] - 1) * 100
    tiles[2].metric("Total cost", f"{new['total_cost_eur'] / 1e6:.2f} M EUR", f"{change:.1f}%",
                    delta_color="inverse", border=True,
                    help="Holding cost plus lost sales, compared with the current rule.")
    tiles[3].metric("Stores covered", f"{len(fc.stores())}",
                    f"{len(fc.LEAD_TIME)} categories each", delta_color="off", border=True,
                    help="Stores that are open in the 14 forecast days.")

    st.subheader("How it works")
    for column, (title, text) in zip(st.columns(4), STEPS):
        with column.container(border=True, height="stretch"):
            st.markdown(f"**{title}**")
            st.caption(text)

    st.subheader("Pages")
    st.markdown(
        "- **Store forecast:** pick a store and a category, see the forecast and get the "
        "order quantity for today.\n"
        "- **Ordering policy:** compare the forecast-based policy with the current rule, "
        "and the accuracy of each model.\n"
        "- **Monitoring:** weekly error, retraining alerts and a demand shock test.")
