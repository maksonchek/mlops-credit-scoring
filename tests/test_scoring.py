import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from scoring.api import app
from scoring.features import calculate_features
from scoring.model import load_model, score
from scoring.monitor import check_quality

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
    assert features.loc[101, "share_mcc_2"] == 0.5
    assert features.loc[101, "amount_median"] == pytest.approx(0.15)


def test_missing_amount_and_negative_interval():
    _, context = load_model("models/original")
    rows = pd.DataFrame(EXAMPLE["transactions"][:1]).assign(app_id=101, amnt=0, hour_diff=-1)
    features = calculate_features(rows, context)
    assert features[["gap_mean", "amount_median", "amount_std"]].isna().all().all()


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
