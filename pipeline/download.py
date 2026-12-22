"""Загрузка историй операций и исходов кредитных заявок Alfa-Battle."""
import gzip
import shutil
from pathlib import Path

import pyarrow.parquet as pq
import requests

from scoring.features import TRANSACTION_FIELDS
from scoring.model import read_context


def check_columns(path):
    if path.suffix == ".parquet":
        columns = pq.read_schema(path).names
        required = {"app_id", *TRANSACTION_FIELDS}
    else:
        with gzip.open(path, "rt", encoding="utf-8-sig") as file:
            columns = file.readline().strip().split(",")
        required = {"app_id", "flag"}
    missing = required.difference(columns)
    if missing:
        raise ValueError(f"В файле {path.name} нет столбцов {', '.join(sorted(missing))}")


def download_dataset():
    context = read_context("models/original")
    source = context["source"] + "/resolve/main"
    folder = Path("data/raw")
    folder.mkdir(exist_ok=True, parents=True)
    downloads = Path("data/downloads")
    downloads.mkdir(exist_ok=True)
    for filename in [*context["shards"], "train_target.csv.gz"]:
        path = folder / filename
        if path.exists():
            check_columns(path)
            continue
        remote = f"train_transactions/{filename}" if path.suffix == ".parquet" else filename
        temporary = downloads / filename
        print("Загрузка", filename)
        with requests.get(f"{source}/{remote}", stream=True, timeout=(15, 120)) as response:
            response.raise_for_status()
            with temporary.open("wb") as target:
                shutil.copyfileobj(response.raw, target)
        check_columns(temporary)
        temporary.replace(path)


if __name__ == "__main__":
    download_dataset()
