"""Сравнение распределений и оценка качества по фактическим исходам."""
import json
from pathlib import Path

import pandas as pd
from evidently.metrics import DataDriftTable
from evidently.report import Report
from sklearn.metrics import average_precision_score, roc_auc_score

from scoring.drift_report import FEATURE_LABELS, save_report

REPORT_PATH = Path("/tmp/drift.html")
WINDOW = 5000
MAX_AUC_DROP = 0.03


def check_quality(history, reference_auc):
    labeled = history.dropna(subset=["defaulted"])
    result = {"labeled": len(labeled), "windows": [], "review_training": False}
    if labeled.defaulted.nunique() != 2:
        return result

    result["roc_auc"] = float(roc_auc_score(labeled.defaulted, labeled.probability))
    result["average_precision"] = float(average_precision_score(labeled.defaulted, labeled.probability))
    for start in (0, WINDOW):
        window = labeled.iloc[start:start + WINDOW]
        if len(window) == WINDOW and window.defaulted.nunique() == 2:
            result["windows"].append(float(roc_auc_score(window.defaulted, window.probability)))
    boundary = reference_auc - MAX_AUC_DROP
    result["review_training"] = len(result["windows"]) == 2 and max(result["windows"]) <= boundary
    return result


def build_report(rows, version):
    history = pd.DataFrame(rows, columns=["features", "probability", "defaulted"])
    current = pd.DataFrame(history.features.tolist())
    reference = pd.read_parquet("examples/reference.parquet")
    # При сравнении дробей важна точность исходной матрицы CatBoost.
    current = current.reindex(columns=reference.columns).astype(reference.dtypes)
    report = Report(metrics=[DataDriftTable(stattest="ks", stattest_threshold=0.01)])
    report.run(reference_data=reference, current_data=current)
    drift = report.as_dict()["metrics"][0]["result"]["drift_by_columns"]
    changed = [key for key, details in drift.items() if details["drift_detected"]]
    baseline = json.loads(Path(f"models/{version}/metrics.json").read_text())["roc_auc"]
    quality = check_quality(history, baseline)
    result = {"model_version": version, "rows": len(rows), "drift": changed, "reference_auc": baseline, **quality}
    save_report(reference, current, drift, result, REPORT_PATH)
    return {**result, "feature_labels": FEATURE_LABELS}
