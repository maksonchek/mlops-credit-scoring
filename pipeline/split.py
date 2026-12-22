"""Сохраняем заявки ДЗ №1 в прежних группах. Метки при отборе не используются."""
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import yaml

from scoring.model import read_context


def split_applications():
    original = read_context("models/original")
    targets = pd.read_csv("data/raw/train_target.csv.gz")
    seed = yaml.safe_load(Path("params.yaml").read_text())["seed"]
    parts = []
    for number, filename in enumerate(original["shards"]):
        ids = pq.read_table(f"data/raw/{filename}", columns=["app_id"]).column(0).to_numpy()
        available = targets[targets.app_id.isin(ids)]
        previous = available.sample(n=5000, random_state=original["seed"] + number)
        remaining = available.drop(previous.index)
        extra = remaining.sample(n=12500 if number < 4 else 10000, random_state=seed + number)
        selected = pd.concat([previous, extra]).copy()
        selected["part"] = filename
        selected["in_original"] = selected.index.isin(previous.index)
        selected["split"] = "train"
        if number == 4:
            selected.loc[extra.index[-5000:], "split"] = "validation"
        if number == 5:
            selected.loc[previous.index, "split"] = "legacy"
            selected.loc[extra.index, "split"] = "test"
        parts.append(selected)

    result = pd.concat(parts).sort_values("app_id")
    assert result.app_id.is_unique
    assert result.split.value_counts().to_dict() == {"train": 80000, "validation": 5000, "test": 10000, "legacy": 5000}
    print(result.groupby("split").flag.agg(["size", "sum", "mean"]))
    Path("data").mkdir(exist_ok=True)
    result.to_csv("data/applications.csv", index=False)


if __name__ == "__main__":
    split_applications()
