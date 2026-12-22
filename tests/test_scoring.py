import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from scoring import storage
from scoring.api import app
from scoring.drift_report import FEATURE_LABELS
from scoring.features import calculate_features
from scoring.model import load_model, score
from scoring.monitor import build_report, check_quality

EXAMPLE = json.loads(Path("examples/request.json").read_text())


def test_aggregation_and_duplicate():
    _, context = load_model("models/original")
    history = EXAMPLE["transactions"]
    rows = pd.DataFrame(history + history[:1]).assign(app_id=101)
    features = calculate_features(rows, context)
    assert features.shape == (1, 15)
    assert features.columns.tolist() == context["features"]
    assert features.loc[101, "n_7"] == 2
    assert features.loc[101, "night_share"] == 0.25
    assert features.loc[101, "share_30"] == features.loc[101, "share_90"] == 1
    assert features.loc[101, "share_day_of_week_6"] == features.loc[101, "share_currency_2"] == 0.25
    assert features.loc[101, "gap_median"] == 22
    assert features.loc[101, "gap_mean"] == 21.25
    assert features.loc[101, "share_mcc_2"] == 0.5
    assert features.loc[101, "amount_median"] == pytest.approx(0.15)


def test_missing_amount_and_negative_interval():
    _, context = load_model("models/original")
    rows = pd.DataFrame(EXAMPLE["transactions"][:1]).assign(app_id=101, amnt=0, hour_diff=-1)
    features = calculate_features(rows, context)
    assert features[["gap_mean", "amount_median", "amount_std"]].isna().all().all()


def test_time_windows_include_boundary_and_use_all_operations():
    _, context = load_model("models/original")
    rows = pd.DataFrame(EXAMPLE["transactions"]).assign(app_id=101, days_before=[7, 30, 90, 91], hour=[0, 5, 6, 23])
    features = calculate_features(rows, context).loc[101]
    assert features["n_7"] == 1
    assert features["share_30"] == features["night_share"] == 0.5
    assert features["share_90"] == 0.75


def test_feature_records_preserve_precision_and_nulls():
    data = pd.DataFrame({"share_day_of_week_6": [1 / 7, np.nan]}, dtype="float32")
    records = json.loads(json.dumps(storage.feature_records(data), allow_nan=False))
    assert records[0]["share_day_of_week_6"] == float(data.iloc[0, 0])
    assert records[1]["share_day_of_week_6"] is None


def test_drift_report_matches_raw_features(tmp_path, monkeypatch):
    from scipy.stats import ks_2samp

    reference = pd.read_parquet("examples/reference.parquet")
    current = pd.read_parquet("examples/replay.parquet")[reference.columns]
    expected = {key for key in current if ks_2samp(reference[key].dropna(), current[key].dropna()).pvalue < 0.01}
    assert set(current) - expected == {"share_day_of_week_6", "share_currency_2"}
    destination = tmp_path / "drift.html"
    monkeypatch.setattr("scoring.monitor.REPORT_PATH", destination)
    records = storage.feature_records(current)
    report = build_report([(row, 0.1, None) for row in records], "original")
    assert set(report["drift"]) == expected
    assert set(report["feature_labels"]) == set(current)
    html = destination.read_text(encoding="utf-8")
    assert "Дрейф признаков" in html and "13 из 15" in html
    assert "Data Drift Summary" not in html and "0,01028" in html
    for key, title in FEATURE_LABELS.items():
        assert f'id="{key}"' in html and title in html


def test_quality_requires_two_complete_windows():
    history = pd.DataFrame({"defaulted": [0, 1] * 5000, "probability": [0.8, 0.1] * 5000})
    assert check_quality(history, 0.7)["review_training"]
    assert not check_quality(history.iloc[:9999], 0.7)["review_training"]
    history.loc[5000:, "probability"] = [0.1, 0.8] * 2500
    assert not check_quality(history, 0.7)["review_training"]
    assert "roc_auc" not in check_quality(history[history.defaulted == 0], 0.7)


@pytest.mark.parametrize("version", ["original", "updated"])
def test_reference_auc(version):
    from sklearn.metrics import roc_auc_score

    model, context = load_model(f"models/{version}")
    replay = pd.read_parquet("examples/replay.parquet")
    labels = replay.pop("defaulted")
    assert replay.columns.tolist() == context["features"]
    saved = json.loads(Path(f"models/{version}/metrics.json").read_text())
    assert roc_auc_score(labels, score(model, replay)) == pytest.approx(saved["roc_auc"])


def test_invalid_input():
    with TestClient(app) as client:
        for changes in ({"transactions": []}, {"flag": 1}, {"transactions": [{**EXAMPLE["transactions"][0], "hour": 25}]}):
            assert client.post("/predict", json=EXAMPLE | changes).status_code == 422


def test_example_preview_does_not_log_predictions(monkeypatch):
    def reject_write(*args):
        pytest.fail("Просмотр примера не должен создавать запись в базе")

    monkeypatch.setattr("scoring.storage.save_predictions", reject_write)
    with TestClient(app) as client:
        for path in ("/", "/static/scoring.js", "/static/scoring.css"):
            assert client.get(path).status_code == 200
        preview = client.get("/example/preview").json()
        assert preview["application"] == EXAMPLE
        assert "prediction_id" not in preview["prediction"]
        rows = pd.DataFrame(EXAMPLE["transactions"]).assign(app_id=101)
        expected = score(app.state.model, calculate_features(rows, app.state.context))[0]
        assert preview["prediction"]["default_probability"] == pytest.approx(expected)


def test_api_and_feedback():
    with TestClient(app) as client:
        assert client.get("/ready").json()["ready"]
        result = client.post("/predict", json=EXAMPLE).json()
        rows = pd.DataFrame(EXAMPLE["transactions"]).assign(app_id=101)
        expected = score(app.state.model, calculate_features(rows, app.state.context))[0]
        np.testing.assert_allclose(result["default_probability"], expected)
        assert result["risk_class"] == int(expected >= result["threshold"])
        feedback = {"prediction_id": result["prediction_id"], "defaulted": 0}
        assert client.post("/feedback", json=feedback).status_code == 200
        assert client.post("/feedback", json=feedback).status_code == 409
        assert "scoring_seconds_bucket" in client.get("/metrics").text
