"""Проверка выбранной модели на независимой выборке и сверка с ДЗ №1."""
import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from scoring.model import load_model, score
from scoring.quality import evaluate


def compare_models():
    selection = json.loads(Path("output/candidate/selection.json").read_text())
    applications = pd.read_csv("data/applications.csv", index_col="app_id")
    matrix = pd.read_parquet("data/features.parquet")
    results = {"validation": selection["validation"], "test": {}, "legacy": {}}

    for name, folder in [("original", "models/original"), (selection["candidate"], "output/candidate")]:
        model, context = load_model(folder)
        with mlflow.start_run(run_id=selection["runs"][name]):
            for group in ("test", "legacy"):
                labels = applications[applications.split == group].flag
                probabilities = score(model, matrix.loc[labels.index])
                metrics = evaluate(labels, probabilities, context["threshold"])
                results[group][name] = metrics
                mlflow.log_metrics({f"{group}_{key}": value for key, value in metrics.items()})
                if group == "legacy" and name == "original":
                    np.testing.assert_allclose(metrics["roc_auc"], context["test"]["ROC-AUC"], atol=1e-6)
                    sample = pd.Series(probabilities, index=labels.index).loc[[987314, 987317, 987319]]
                    np.testing.assert_allclose(sample, [0.048611, 0.030742, 0.016807], atol=1e-6)
                    print("Сверка с ДЗ №1", sample.to_dict())

    rows = [{"split": group, "model": name, **values} for group, models in results.items() for name, values in models.items()]
    comparison = pd.DataFrame(rows)
    print(comparison.round(5).to_string(index=False))
    comparison.to_csv("output/comparison.csv", index=False)
    Path("output/metrics.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    compare_models()
