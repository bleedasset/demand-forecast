import json
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent.parent
SUMMARY_PATH = BASE_DIR / "results" / "summary.json"
WEB_DIR = Path(__file__).resolve().parent
INDEX_PATH = WEB_DIR / "index.html"
ASSETS_DIR = WEB_DIR / "assets"

app = FastAPI(title="Demand Forecast System", version="1.1.0")

if ASSETS_DIR.exists():
    app.mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets")


class WhatIfRequest(BaseModel):
    base_lag7: float
    price: float
    discount: float
    inventory_known: float
    is_weekend: int


@app.get("/")
def serve_home():
    if not INDEX_PATH.exists():
        raise HTTPException(status_code=404, detail="index.html not found")
    return FileResponse(INDEX_PATH)


@app.get("/api/summary")
def get_summary():
    if not SUMMARY_PATH.exists():
        raise HTTPException(status_code=404, detail="Run run_pipeline.py first")
    data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    return JSONResponse(content=data)


@app.post("/api/what-if")
def simulate_what_if(req: WhatIfRequest):
    weekend_mult = 1.24 if req.is_weekend else 0.96
    promo_mult = 1.0 + 1.55 * max(0.0, min(req.discount, 0.5))
    raw_forecast = req.base_lag7 * weekend_mult * promo_mult
    capped_forecast = min(raw_forecast, max(0.0, req.inventory_known))
    stock_risk = raw_forecast > req.inventory_known
    return {
        "unconstrained_demand": round(raw_forecast, 1),
        "expected_sales": round(capped_forecast, 1),
        "stockout_risk": stock_risk,
    }
