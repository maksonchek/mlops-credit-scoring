"""Отправить заявку и проверить скоринг на отложенных данных."""
import argparse
import json
import os
from pathlib import Path
from uuid import uuid4

import pandas as pd
import requests

from scoring import storage
from scoring.model import load_model, score

API = "http://127.0.0.1:8000"


def post(path, payload=None):
    response = requests.post(API + path, json=payload, timeout=120)
    response.raise_for_status()
    return response.json()


def run_example():
    application = json.loads(Path("examples/request.json").read_text())
    result = post("/predict", application)
    print("POST /predict", json.dumps(result, indent=2))
    outcome = {"prediction_id": result["prediction_id"], "defaulted": 0}
    print("POST /feedback", post("/feedback", outcome))
    invalid = requests.post(API + "/predict", json={**application, "transactions": []}, timeout=10)
    print("Пустая история операций, HTTP", invalid.status_code)
    assert invalid.status_code == 422


def replay(shift):
    version = os.environ["MODEL_VERSION"]
    model, context = load_model(f"models/{version}")
    data = pd.read_parquet("examples/replay.parquet")
    labels = data.pop("defaulted")
    if shift:
        data["night_share"] = (data.night_share + 0.4).clip(upper=1)
        print("Искусственное смещение доли ночных операций на 0,4")
    probabilities = score(model, data)
    batch_id = uuid4()
    records = storage.feature_records(data)
    ids = storage.save_predictions(records, probabilities, context["threshold"], version, batch_id)
    print("Сохранено прогнозов", len(ids), "Пакет", batch_id)

    with storage.connect() as db, db.cursor() as cursor:
        with cursor.copy("COPY outcomes (prediction_id, defaulted) FROM STDIN") as stream:
            for prediction_id, label in zip(ids, labels, strict=True):
                stream.write_row((prediction_id, label))
    report = post(f"/monitor?batch_id={batch_id}")
    print("Признаки с дрейфом", len(report["drift"]), "из", len(report["feature_labels"]))
    for key in report["drift"]:
        print(f'{report["feature_labels"][key]} ({key})')
    print(json.dumps({key: value for key, value in report.items() if key not in {"drift", "feature_labels"}}, indent=2))
    print("Распределения и примеры расчёта на http://127.0.0.1:8000/report")
    if shift:
        assert "night_share" in report["drift"]
    else:
        assert abs(report["roc_auc"] - report["reference_auc"]) < 1e-6


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shift", action="store_true", help="Изменить долю ночных операций")
    parser.add_argument("--example", action="store_true", help="Только запрос и обратная связь")
    args = parser.parse_args()
    run_example()
    if not args.example:
        replay(args.shift)
