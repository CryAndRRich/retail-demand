"""Author: Tran Nam Hai"""

from typing import List, Optional

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from app import forecast as fc

app = FastAPI(title="Retail demand forecast API",
              description="14-day demand forecast per store and category, and a suggested "
                          "order quantity for the weekly order.")


class DayForecast(BaseModel):
    date: str
    open: int
    promo: int
    forecast: float
    lower_p05: float
    upper_p95: float


class ForecastResponse(BaseModel):
    store: int
    category: str
    unit: str = "units"
    days: List[DayForecast]


class ReorderResponse(BaseModel):
    store: int
    category: str
    order_date: str
    lead_time_days: int
    protection_days: int
    expected_demand: float
    service_level: float
    safety_stock: float
    order_up_to: float
    stock_on_hand: float
    on_order: float
    order_quantity: int


def check(store: int, category: str) -> None:
    if category not in fc.LEAD_TIME:
        raise HTTPException(422, f"unknown category, use one of {sorted(fc.LEAD_TIME)}")
    if store not in fc.stores():
        raise HTTPException(404, "store not in the forecast period (856 stores have a plan)")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "stores": len(fc.stores()),
            "forecast_start": str(fc.assets()["origin"].date())}


@app.get("/forecast", response_model=ForecastResponse)
def get_forecast(store: int = Query(..., ge=1, le=1115),
                 category: str = Query(...),
                 days: int = Query(14, ge=1, le=14)) -> ForecastResponse:
    check(store, category)
    frame = fc.forecast(store, category, days)
    return ForecastResponse(store=store, category=category, days=[
        DayForecast(date=str(row.date.date()), open=int(row.open), promo=int(row.promo),
                    forecast=round(row.forecast, 1), lower_p05=round(row.lo, 1),
                    upper_p95=round(row.hi, 1)) for row in frame.itertuples()])


@app.get("/reorder", response_model=ReorderResponse)
def get_reorder(store: int = Query(..., ge=1, le=1115),
                category: str = Query(...),
                stock_on_hand: Optional[float] = Query(None, ge=0),
                on_order: float = Query(0, ge=0),
                service_level: float = Query(0.95)) -> ReorderResponse:
    check(store, category)
    if service_level not in fc.SERVICE_LEVELS:
        raise HTTPException(422, "service_level must be 0.90, 0.95 or 0.99")
    return ReorderResponse(**fc.reorder(store, category, stock_on_hand, on_order, service_level))
