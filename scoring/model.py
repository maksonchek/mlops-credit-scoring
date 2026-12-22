import json
from pathlib import Path

from catboost import CatBoostClassifier


def read_context(folder):
    return json.loads((Path(folder) / "context.json").read_text(encoding="utf-8"))


def load_model(folder):
    model = CatBoostClassifier()
    model.load_model(str(Path(folder) / "model.cbm"))
    context = read_context(folder)
    if model.feature_names_ != context["features"]:
        raise ValueError("Порядок признаков модели и конфигурации различается")
    return model, context


def score(model, features):
    return model.predict_proba(features, thread_count=2)[:, 1]
