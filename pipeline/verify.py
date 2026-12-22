"""Проверка расчёта 15 признаков на сырых операциях из контрольных примеров ДЗ №1."""
import pandas as pd
import pyarrow.parquet as pq
import requests

from scoring.features import TRANSACTION_FIELDS


def verify_service():
    applications = pd.read_csv("data/applications.csv", index_col="app_id")
    examples = {987314: 0.048611, 987317: 0.030742, 987319: 0.016807}
    filename = applications.loc[987314, "part"]
    table = pq.read_table(f"data/raw/{filename}", columns=["app_id", *TRANSACTION_FIELDS], filters=[("app_id", "in", list(examples))])
    operations = table.to_pandas()
    for app_id, expected in examples.items():
        rows = operations.loc[operations.app_id == app_id, TRANSACTION_FIELDS]
        payload = {"app_id": app_id, "product": int(applications.loc[app_id, "product"]), "transactions": rows.to_dict("records")}
        response = requests.post("http://api:8000/predict", json=payload, timeout=30)
        response.raise_for_status()
        result = response.json()
        assert result["model_version"] == "original", "Для сверки с ДЗ №1 нужна исходная модель"
        print(app_id, "ДЗ №1", expected, "API", round(result["default_probability"], 6), "Класс", result["risk_class"])
        assert abs(result["default_probability"] - expected) < 1e-6


if __name__ == "__main__":
    verify_service()
