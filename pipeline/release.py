"""Подготовить артефакты после проверки результатов. Сам сервис не перезапускается."""
import json
import shutil
from pathlib import Path

import pandas as pd

from scoring.model import load_model


def prepare_release():
    results = json.loads(Path("output/metrics.json").read_text())
    selection = json.loads(Path("output/candidate/selection.json").read_text())
    candidate = selection["candidate"]
    folder = Path("models/updated")
    folder.mkdir(exist_ok=True)
    for filename in ("context.json", "model.cbm"):
        shutil.copyfile(Path("output/candidate") / filename, folder / filename)
    for version, name in [("original", "original"), ("updated", candidate)]:
        load_model(Path("models") / version)
        metrics = results["test"][name]
        Path(f"models/{version}/metrics.json").write_text(json.dumps(metrics, indent=2))

    applications = pd.read_csv("data/applications.csv", index_col="app_id")
    features = pd.read_parquet("data/features.parquet")
    shared_train = applications[(applications.split == "train") & applications.in_original]
    reference = features.loc[shared_train.sample(5000, random_state=2026).index]
    reference.reset_index(drop=True).to_parquet("examples/reference.parquet")
    test = applications[applications.split == "test"]
    replay = features.loc[test.index].assign(defaulted=test.flag)
    replay.reset_index(drop=True).to_parquet("examples/replay.parquet")
    Path("results").mkdir(exist_ok=True)
    shutil.copyfile("output/comparison.csv", "results/comparison.csv")
    print("Кандидат", candidate, "готов к проверке. Для переключения сервиса нужен отдельный запуск.")


if __name__ == "__main__":
    prepare_release()
