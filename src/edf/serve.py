"""Prediction API. Runs locally with uvicorn and as a Vertex AI custom container.

Vertex AI sends {"instances": [...]} to AIP_PREDICT_ROUTE and checks AIP_HEALTH_ROUTE; it expects
{"predictions": [...]} back. The same app serves /predict and /health locally.
"""
from __future__ import annotations

import os
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from edf.models import BASELINES

ARTIFACT = Path(os.environ.get("MODEL_PATH", Path(__file__).resolve().parents[2] / "artifacts" / "model.joblib"))
HEALTH = os.environ.get("AIP_HEALTH_ROUTE", "/health")
PREDICT = os.environ.get("AIP_PREDICT_ROUTE", "/predict")

app = FastAPI(title="E-commerce demand forecast", version="1.0.0")
_state: dict = {}


class Instance(BaseModel):
    stock_code: str


class Request(BaseModel):
    instances: list[Instance]


def load(path: Path = ARTIFACT) -> dict:
    if "bundle" not in _state:
        if not path.exists():
            raise FileNotFoundError(f"No model at {path}. Run `python -m edf.run` first.")
        _state["bundle"] = joblib.load(path)
    return _state["bundle"]


@app.get(HEALTH)
def health():
    try:
        b = load()
        return {"status": "ok", "champion": b.get("champion", "xgboost"), "trained_until": str(b["trained_until"]), "products": len(b["next_week_features"])}
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))


@app.post(PREDICT)
def predict(req: Request):
    b = load()
    nxt: pd.DataFrame = b["next_week_features"]
    out = []
    for inst in req.instances:
        row = nxt[nxt["stock_code"] == inst.stock_code.upper()]
        if row.empty:
            out.append({"stock_code": inst.stock_code, "error": "unknown product"})
            continue
        p = b["model"].predict(row).iloc[0]
        champ = b.get("champion", "xgboost")
        if champ in BASELINES:
            point = float(BASELINES[champ](row).iat[0])
        elif champ == "ensemble":
            point = 0.5 * float(p["forecast"]) + 0.5 * float(BASELINES["moving_average_4w"](row).iat[0])
        else:
            point = float(p["forecast"])
        out.append({"stock_code": inst.stock_code.upper(), "week": str(row["week"].iat[0].date()),
                    "method": champ, "forecast_units": round(point, 1),
                    "p10": round(float(p["p10"]), 1), "p90": round(float(p["p90"]), 1),
                    # cost-optimal stock level (p87.5 of demand), used for ordering rather than as a forecast
                    "order_quantity": round(float(p["order_qty"]), 1)})
    return {"predictions": out}


def main():  # pragma: no cover
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("AIP_HTTP_PORT", 8080)))


if __name__ == "__main__":  # pragma: no cover
    main()
