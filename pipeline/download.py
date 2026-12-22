"""Восстановление исходной версии данных без доступа к чужому диску."""
import hashlib
import shutil
from pathlib import Path

import requests

REVISION = "8f0437f5828491d4974bb13dcb4b987bb42c894a"
SOURCE = f"https://huggingface.co/datasets/pytorch-lifestream/alfa-scoring-trx/resolve/{REVISION}"


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download_dataset():
    folder = Path("data/raw")
    folder.mkdir(exist_ok=True, parents=True)
    for line in Path("sources.sha256").read_text().splitlines():
        expected, filename = line.split()
        path = folder / filename
        if path.exists() and checksum(path) == expected:
            print("Проверен", filename)
            continue
        remote = f"train_transactions/{filename}" if filename.endswith(".parquet") else filename
        temporary = path.with_suffix(".tmp")
        print("Загрузка", filename)
        with requests.get(f"{SOURCE}/{remote}", stream=True, timeout=(15, 120)) as response:
            response.raise_for_status()
            with temporary.open("wb") as target:
                shutil.copyfileobj(response.raw, target)
        if checksum(temporary) != expected:
            raise ValueError(f"Контрольная сумма {filename} не совпадает с исходной")
        temporary.replace(path)


if __name__ == "__main__":
    download_dataset()
