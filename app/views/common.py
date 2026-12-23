"""Author: Ngo Nguyen Ngoc"""

import os

import altair as alt
import pandas as pd
import requests
import streamlit as st

from app import forecast as fc

CATEGORY_NAMES = {
    "baby_care": "Baby care",
    "food_drinks": "Food and drinks",
    "hair_body_care": "Hair and body care",
    "health_vitamins": "Health and vitamins",
    "household_cleaning": "Household cleaning",
    "skin_care_cosmetics": "Skin care and cosmetics",
}
MODEL_NAMES = {
    "lgbm": "LightGBM (our model)",
    "last_year": "Same day last year",
    "rule_28d": "Current rule: 28-day mean",
    "seasonal_naive": "Same weekday last week",
}
POLICY_NAMES = {
    "current_rule": "Current rule",
    "forecast_90": "Forecast, 90% service",
    "forecast_95": "Forecast, 95% service",
    "forecast_99": "Forecast, 99% service",
}
PALETTE = {
    "light": {
        "series": ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"],
        "ramp": ["#6aabf1", "#257de0", "#1757ac"],
        "neutral": "#8c8c8c",
        "total": "#6a4ce2",
        "text": "#191919",
    },
    "dark": {
        "series": ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23"],
        "ramp": ["#84b9f3", "#338ced", "#1b64be"],
        "neutral": "#9c9c9c",
        "total": "#9887ef",
        "text": "#efefef",
    },
}
STATUS = {"good": "#0aac23", "warning": "#fbb315", "serious": "#f18a59", "critical": "#dc3c3d"}


def colors() -> dict:
    return PALETTE["dark" if st.context.theme.type == "dark" else "light"]


def chart(spec: alt.Chart, height: int = 300) -> None:
    st.altair_chart(spec.properties(height=height), use_container_width=True)


@st.cache_data
def read(name: str) -> pd.DataFrame:
    return pd.read_csv(fc.DATA / name)


def api_url() -> str:
    try:
        url = st.secrets.get("API_URL", "")
    except Exception:
        url = ""
    return (url or os.environ.get("API_URL", "")).rstrip("/")


@st.cache_data(ttl=60, show_spinner="Checking the forecast API...")
def api_ready(url: str) -> bool:
    try:
        return requests.get(f"{url}/health", timeout=5).ok
    except requests.RequestException:
        return False


@st.cache_data(ttl=60, show_spinner="Asking the forecast API...")
def call_api(path: str, params: dict):
    url = api_url()
    if not url or not api_ready(url):
        return None
    try:
        response = requests.get(f"{url}{path}", params=params, timeout=10)
        return response.json() if response.ok else None
    except requests.RequestException:
        return None


def get_forecast(store: int, category: str) -> tuple:
    payload = call_api("/forecast", {"store": store, "category": category, "days": 14})
    if payload is None:
        frame = fc.forecast(store, category, 14)
        return frame.rename(columns={"lo": "lower_p05", "hi": "upper_p95"}), "local model"
    frame = pd.DataFrame(payload["days"])
    frame["date"] = pd.to_datetime(frame["date"])
    return frame, "API"


def get_reorder(store: int, category: str, stock: float, on_order: float, level: float) -> dict:
    params = {"store": store, "category": category, "stock_on_hand": stock,
              "on_order": on_order, "service_level": level}
    payload = call_api("/reorder", params)
    return payload if payload is not None else fc.reorder(store, category, stock, on_order, level)
