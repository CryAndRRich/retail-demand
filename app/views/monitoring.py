"""Author: Tran Mai Duong"""

import altair as alt
import pandas as pd
import streamlit as st

from app.views.common import CATEGORY_NAMES, STATUS, chart, colors, read
from retail_demand.config import WAPE_FACTOR

TRIGGERS = {"T1_accuracy": "T1", "T2_bias": "T2", "T3_drift": "T3", "T4_schedule": "T4"}
STATES = {"Retrain": STATUS["critical"], "Drift warning": STATUS["warning"],
          "Scheduled": "#9c9c9c", "OK": STATUS["good"]}
RESPONSES = {"not retrained": "No action", "retrained": "Retrained",
             "retrained + level correction": "Retrained with level correction"}


def state(row: pd.Series) -> str:
    if row["retrain"] or row["T1_accuracy"] or row["T2_bias"]:
        return "Retrain"
    if row["T3_drift"]:
        return "Drift warning"
    return "Scheduled" if row["T4_schedule"] else "OK"


def fired_weeks(triggers: pd.DataFrame, column: str) -> str:
    weeks = sorted(triggers.loc[triggers[column], "week"].unique())
    if not weeks:
        return "does not fire"
    if len(weeks) == 1:
        return f"fires in week {weeks[0]}"
    if weeks[-1] - weeks[0] == len(weeks) - 1:
        return f"fires in weeks {weeks[0]} to {weeks[-1]}"
    return f"fires in weeks {', '.join(map(str, weeks))}"


def trigger_grid(triggers: pd.DataFrame) -> alt.LayerChart:
    grid = triggers.assign(category=triggers["category_id"].map(CATEGORY_NAMES))
    grid["state"] = grid.apply(state, axis=1)
    grid["fired"] = grid.apply(lambda row: " ".join(name for column, name in TRIGGERS.items()
                                                    if row[column]) or "OK", axis=1)
    base = alt.Chart(grid).encode(x=alt.X("week:O", title="Production week",
                                          axis=alt.Axis(labelAngle=0)),
                                  y=alt.Y("category:N", title=None))
    cells = base.mark_rect(cornerRadius=4, stroke=None).encode(
        color=alt.Color("state:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=list(STATES), range=list(STATES.values()))),
        tooltip=["category:N", "week:O", "state:N", "fired:N",
                 alt.Tooltip("wape_2w:Q", title="WAPE last 2 weeks (%)", format=".1f"),
                 alt.Tooltip("limit:Q", title="T1 limit (%)", format=".1f"),
                 alt.Tooltip("bias:Q", title="bias (%)", format=".1f"),
                 alt.Tooltip("drift_share:Q", title="inputs with drift", format=".0%")])
    labels = base.mark_text(color="#191919", fontSize=12).encode(text="fired:N")
    return cells + labels


def error_chart(weekly: pd.DataFrame, backtest: float) -> alt.LayerChart:
    palette = colors()
    line = alt.Chart(weekly).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=60),
                                       color=palette["series"][0]).encode(
        x=alt.X("week:O", title="Production week", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("wape:Q", title="WAPE (%)", scale=alt.Scale(domain=[0, 15])),
        tooltip=["week:O", alt.Tooltip("wape:Q", title="WAPE (%)", format=".1f"),
                 alt.Tooltip("bias:Q", title="bias (%)", format=".1f")])
    marks = pd.DataFrame({"value": [backtest, backtest * WAPE_FACTOR],
                          "name": ["Backtest WAPE", "Retrain limit (T1)"]})
    rules = alt.Chart(marks).mark_rule(strokeDash=[4, 4], color=palette["neutral"]).encode(
        y="value:Q")
    names = alt.Chart(marks).mark_text(align="left", x=4, dy=-8, color=palette["text"]).encode(
        y="value:Q", text=alt.Text("name:N"))
    return line + rules + names


def shock_chart(effect: pd.DataFrame) -> alt.LayerChart:
    palette = colors()
    effect = effect.assign(response=effect["model"].map(RESPONSES))
    scale = alt.Scale(domain=list(RESPONSES.values()),
                      range=[palette["neutral"], palette["series"][1], palette["series"][0]])
    lines = alt.Chart(effect).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=60)).encode(
        x=alt.X("week:O", title="Production week", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("wape:Q", title="WAPE food and drinks (%)"),
        color=alt.Color("response:N", scale=scale, title=None, legend=alt.Legend(orient="top")),
        tooltip=["response:N", "week:O", alt.Tooltip("wape:Q", title="WAPE (%)", format=".1f"),
                 alt.Tooltip("bias:Q", title="bias (%)", format=".1f")])
    start = alt.Chart(pd.DataFrame({"week": [3], "name": ["Shock starts"]}))
    rule = start.mark_rule(strokeDash=[4, 4], color=palette["neutral"]).encode(x="week:O")
    name = start.mark_text(align="left", dx=4, y=8, color=palette["text"]).encode(
        x="week:O", text="name:N")
    return lines + rule + name


def page() -> None:
    st.title("Monitoring")
    st.caption("June to July 2015 is treated as production. Each week the real demand "
               "arrives and is compared with the forecast of the model trained up to May.")
    view = st.radio("Stream", ["Real data", "Shock test"], horizontal=True)
    with st.expander("Retraining rules"):
        st.markdown("| Trigger | Rule | Action |\n|:---|:---|:---|\n"
                    f"| T1 accuracy | WAPE of the last 2 weeks above {WAPE_FACTOR} times the backtest "
                    "WAPE | retrain |\n"
                    "| T2 bias | bias above 10% in each of the last 2 weeks | retrain |\n"
                    "| T3 drift | Evidently finds drift in more than half of 8 key inputs | "
                    "warning, look at it |\n"
                    "| T4 schedule | every 4 weeks | planned retrain |")

    if view == "Real data":
        backtest = read("backtest_overall.csv").set_index("model").loc["lgbm", "wape"]
        weekly = read("weekly_metrics.csv")
        triggers = read("triggers.csv")
        needed = triggers["retrain"].any()
        show, verdict = (st.warning, "Retrain needed.") if needed else (st.success, "No retrain needed.")
        show(f"**{verdict}** Weekly WAPE stays between {weekly['wape'].min():.1f}% and "
             f"{weekly['wape'].max():.1f}% (backtest {backtest:.1f}%). T3 "
             f"{fired_weeks(triggers, 'T3_drift')}. It is only a warning: a planned change, such as "
             "a new promo calendar, also triggers it.")
        with st.container(border=True):
            st.markdown("**Weekly forecast error, all stores**")
            chart(error_chart(weekly, backtest), height=280)
    else:
        triggers = read("triggers_shock.csv")
        st.warning("**Test:** food and drinks demand drops 25% in every store from week 3. "
                   f"T1 {fired_weeks(triggers, 'T1_accuracy')}. T2 {fired_weeks(triggers, 'T2_bias')}. "
                   "Retraining alone does not help fast, a level correction does.")
        with st.container(border=True):
            st.markdown("**Food and drinks error after the shock, by response**")
            chart(shock_chart(read("shock_retrain_effect.csv")), height=280)
            st.caption("Level correction: the forecast is multiplied by actual divided by "
                       "forecast of the week before. Every demand feature is at least 14 days "
                       "old, so the retrained model still sees the old level.")

    with st.container(border=True):
        st.markdown("**Retraining alerts by category and week**")
        chart(trigger_grid(triggers), height=260)
        st.caption("Each cell names the triggers that fired. Hover a cell for the numbers.")
