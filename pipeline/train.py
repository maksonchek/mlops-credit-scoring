"""Сравнение с исходной моделью. Тестовые метки на этом этапе не нужны."""
import hashlib
import json
from pathlib import Path

import mlflow
import mlflow.catboost
import numpy as np
import pandas as pd
import yaml
from catboost import CatBoostClassifier
from sklearn.metrics import precision_recall_curve

from scoring.model import load_model, score
from scoring.quality import evaluate

CANDIDATE = Path("output/candidate")


def choose_threshold(labels, probabilities):
    precision, recall, thresholds = precision_recall_curve(labels, probabilities)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[f1[:-1].argmax()])


def log_experiment(name, model, context, metrics, parameters, example):
    with mlflow.start_run(run_name=name) as run:
        mlflow.log_params(parameters)
        mlflow.log_param("threshold", context["threshold"])
        mlflow.log_param("features", len(context["features"]))
        mlflow.log_metrics({f"validation_{key}": value for key, value in metrics.items()})
        mlflow.log_dict(context, "context.json")
        mlflow.log_artifact("sources.sha256")
        mlflow.log_artifact("requirements.lock")
        mlflow.log_artifact("data/raw.dvc")
        mlflow.log_artifact("params.yaml")
        mlflow.log_artifact("dvc.yaml")
        mlflow.log_artifacts("scoring", artifact_path="code/scoring")
        mlflow.log_artifacts("pipeline", artifact_path="code/pipeline")
        fingerprint = hashlib.sha256(Path("data/applications.csv").read_bytes()).hexdigest()
        mlflow.set_tag("split_sha256", fingerprint)
        packages = ["catboost==1.2.8", "numpy==1.26.4", "pandas==2.2.3"]
        mlflow.catboost.log_model(model, "model", input_example=example, pip_requirements=packages)
        print(name, "ROC-AUC", round(metrics["roc_auc"], 5), "AP", round(metrics["average_precision"], 5))
        return run.info.run_id


def train_models():
    mlflow.set_experiment("Alfa-Battle")
    config = yaml.safe_load(Path("params.yaml").read_text())
    applications = pd.read_csv("data/applications.csv", index_col="app_id")
    features = pd.read_parquet("data/features.parquet")
    train = applications[applications.split == "train"]
    validation = applications[applications.split == "validation"]
    valid_features = features.loc[validation.index]
    original, context = load_model("models/original")
    baseline = evaluate(validation.flag, score(original, valid_features), context["threshold"])
    old_params = context["params"] | {"train_rows": context["development_size"]}
    example = valid_features.head(3).reset_index(drop=True)
    original_id = log_experiment("original", original, context, baseline, old_params, example)

    results = {"original": baseline}
    run_ids = {"original": original_id}
    CANDIDATE.mkdir(parents=True, exist_ok=True)
    params = config["train"].copy()
    best_name = None
    for depth in params.pop("depths"):
        name = f"depth_{depth}"
        model = CatBoostClassifier(**params, depth=depth, random_seed=config["seed"], thread_count=4, allow_writing_files=False)
        model.fit(features.loc[train.index], train.flag, verbose=100)
        predictions = score(model, valid_features)
        threshold = choose_threshold(validation.flag, predictions)
        metrics = evaluate(validation.flag, predictions, threshold)
        settings = {key: context[key] for key in ["features", "clip_limits", "feature_labels"]}
        settings.update(threshold=threshold, params=model.get_params(), development_size=len(train))
        results[name] = metrics
        parameters = model.get_params() | {"train_rows": len(train)}
        run_ids[name] = log_experiment(name, model, settings, metrics, parameters, example)
        if best_name is None or metrics["roc_auc"] > results[best_name]["roc_auc"]:
            best_name = name
            model.save_model(str(CANDIDATE / "model.cbm"))
            (CANDIDATE / "context.json").write_text(json.dumps(settings, indent=2, ensure_ascii=False))

    for name in ("original", best_name):
        version = mlflow.register_model(f"runs:/{run_ids[name]}/model", "CreditRisk")
        print("CreditRisk", version.version, name)
    selection = {"candidate": best_name, "runs": run_ids, "validation": results}
    (CANDIDATE / "selection.json").write_text(json.dumps(selection, indent=2))


if __name__ == "__main__":
    train_models()
