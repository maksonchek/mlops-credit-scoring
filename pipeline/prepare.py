from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from scoring.features import TRANSACTION_FIELDS, calculate_features
from scoring.model import read_context


def prepare_features():
    context = read_context("models/original")
    applications = pd.read_csv("data/applications.csv")
    parts = []
    for filename, subset in applications.groupby("part"):
        path = Path("data/raw") / filename
        table = pq.read_table(path, columns=["app_id", *TRANSACTION_FIELDS], use_threads=False)
        rows = table.to_pandas()
        rows = rows[rows.app_id.isin(subset.app_id)]
        features = calculate_features(rows, context)
        print(filename, len(rows), "операций,", len(features), "заявок")
        parts.append(features)
        del rows, table
    matrix = pd.concat(parts).sort_index()
    assert matrix.index.equals(pd.Index(applications.app_id))
    matrix.to_parquet("data/features.parquet")
    print("Размер таблицы признаков", matrix.shape)


if __name__ == "__main__":
    prepare_features()
