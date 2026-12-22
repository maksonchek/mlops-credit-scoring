"""HTTP-интерфейс скоринга. Модель загружается один раз при старте."""
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Literal
from uuid import UUID

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict, Field

from scoring import storage
from scoring.features import calculate_features
from scoring.model import load_model, score
from scoring.monitor import REPORT_PATH, build_report

VERSION = os.getenv("MODEL_VERSION", "original")
REQUESTS = Counter("scoring_requests", "Запросы к /predict", ["status"])
LATENCY = Histogram("scoring_seconds", "Время обработки /predict", buckets=(.005, .01, .025, .05, .1, .25, .5, 1, 2, 5))
DRIFT = Gauge("scoring_drift_features", "Число признаков с дрейфом", ["version", "source"])
AUC = Gauge("scoring_roc_auc", "ROC-AUC по заявкам с известным исходом", ["version", "source"])
report_lock = Lock()


class Transaction(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    transaction_number: int = Field(ge=0)
    amnt: float | None
    hour_diff: int
    days_before: int = Field(ge=0)
    hour: int = Field(ge=0, le=23)
    mcc: int
    operation_type: int
    currency: int
    day_of_week: int


class Application(BaseModel):
    model_config = ConfigDict(extra="forbid")
    app_id: int = Field(ge=0)
    product: int
    transactions: list[Transaction] = Field(min_length=1, max_length=10000)


class Feedback(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prediction_id: UUID
    defaulted: Literal[0, 1]


@asynccontextmanager
async def startup(app):
    app.state.model, app.state.context = load_model(f"models/{VERSION}")
    for status in ("2xx", "4xx", "5xx"):
        REQUESTS.labels(status)
    yield


app = FastAPI(title="Кредитный скоринг", version="2.0", lifespan=startup)
app.mount("/static", StaticFiles(directory="scoring/static"), name="static")


@app.middleware("http")
async def measure_prediction_time(request: Request, call_next):
    if request.url.path != "/predict":
        return await call_next(request)
    start = perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        REQUESTS.labels(f"{status // 100}xx").inc()
        LATENCY.observe(perf_counter() - start)


@app.get("/", include_in_schema=False)
def homepage():
    return FileResponse("scoring/index.html")


@app.get("/example")
def example():
    return json.loads(Path("examples/request.json").read_text())


@app.get("/ready")
def readiness():
    with storage.connect() as db:
        db.execute("SELECT prediction_id FROM predictions LIMIT 0")
    return {"model_version": VERSION, "features": len(app.state.context["features"]), "ready": True}


def calculate_risk(application: Application):
    transactions = pd.DataFrame([row.model_dump() for row in application.transactions])
    transactions["app_id"] = application.app_id
    transactions["amnt"] = transactions.amnt.astype(float)
    context = app.state.context
    features = calculate_features(transactions, context)
    probability = float(score(app.state.model, features)[0])
    threshold = context["threshold"]
    result = {
        "app_id": application.app_id, "model_version": VERSION,
        "default_probability": probability, "threshold": threshold, "risk_class": int(probability >= threshold)
    }
    return result, features


@app.get("/example/preview")
def preview_example():
    """Показать расчёт на учебном примере без записи в журнал прогнозов."""
    application = Application.model_validate(example())
    result, _ = calculate_risk(application)
    return {"application": application.model_dump(), "prediction": result}


@app.post("/predict")
def predict(application: Application):
    result, features = calculate_risk(application)
    records = storage.feature_records(features)
    prediction_id = storage.save_predictions(records, [result["default_probability"]], result["threshold"], VERSION)[0]
    return {"prediction_id": prediction_id, **result}


@app.post("/feedback")
def feedback(outcome: Feedback):
    if not storage.record_outcome(outcome.prediction_id, outcome.defaulted):
        raise HTTPException(409, "Прогноз не найден или исход уже записан")
    return {"prediction_id": outcome.prediction_id, "saved": True}


@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(generate_latest(), headers={"Content-Type": CONTENT_TYPE_LATEST})


@app.post("/monitor")
def monitor(batch_id: UUID | None = None):
    with report_lock:
        rows = storage.read_history(VERSION, batch_id)
        if len(rows) < 100:
            raise HTTPException(409, "Для проверки нужно хотя бы 100 прогнозов одной версии")
        result = build_report(rows, VERSION)
        source = "replay" if batch_id else "online"
        DRIFT.labels(VERSION, source).set(len(result["drift"]))
        if "roc_auc" in result:
            AUC.labels(VERSION, source).set(result["roc_auc"])
        return result


@app.get("/report")
def last_report():
    if not REPORT_PATH.exists():
        raise HTTPException(404, "Сначала выполните POST /monitor")
    return FileResponse(REPORT_PATH, media_type="text/html", headers={"Cache-Control": "no-store"})
