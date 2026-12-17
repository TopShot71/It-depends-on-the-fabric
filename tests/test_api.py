import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

import app.main as service


@pytest.fixture
def client():
    # Запускаем приложение с загрузкой модели перед каждым тестом.
    with TestClient(service.app) as client:
        yield client


@pytest.fixture(params=[("1.0.0", "releases/1.0.0"), ("1.1.0", "artifacts")])
def release(request, monkeypatch):
    # Загружаем выбранную версию до запуска сервиса и читаем её эталоны.
    version, folder = request.param
    directory = service.ARTIFACTS.parent / folder
    monkeypatch.setattr(service, "ARTIFACTS", directory)
    examples = json.loads((directory / "etalon.json").read_text(encoding="utf-8"))
    with TestClient(service.app) as client:
        yield version, client, examples


def test_health(client):
    # Проверяем, что сервис сообщает о готовности модели.
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["model_loaded"] is True


def test_model_info(client):
    # Проверяем обязательные сведения о данных и качестве сохранённой модели.
    response = client.get("/model-info")
    assert response.status_code == 200
    meta = response.json()
    assert meta["data"]["name"] == "Fashion-MNIST"
    assert meta["data"]["train_size"] == 54000
    assert meta["data"]["validation_size"] == 6000
    assert meta["data"]["test_size"] == 10000
    assert len(meta["class_names"]) == 10
    assert 0 <= meta["threshold"] <= 1
    assert meta["metrics"]["test"]["accuracy"] > 0.80


@pytest.mark.parametrize("pixels", [
    [], [0] * 10, [0] * 783, [0] * 785,
    [-1] + [0] * 783, [256] + [0] * 783,
    ["invalid"] + [0] * 783, ["NaN"] + [0] * 783,
    ["Infinity"] + [0] * 783,
])
def test_invalid_pixels(client, pixels):
    # Ожидаем ошибку проверки для каждого некорректного массива пикселей.
    assert client.post("/predict", json={"pixels": pixels}).status_code == 422


def test_missing_pixels(client):
    # Поле с пикселями обязательно для получения прогноза.
    assert client.post("/predict", json={}).status_code == 422


def test_etalon_predictions(release):
    # Проверяем, что сервис воспроизводит пять сохранённых прогнозов.
    version, client, examples = release
    assert client.get('/health').json()['model_version'] == version
    assert len(examples) == 5
    for example in examples:
        response = client.post("/predict", json={"pixels": example["pixels"]})
        assert response.status_code == 200
        data = response.json()
        assert data["predicted_class"] == example["expected_class"]
        assert data["probability"] == pytest.approx(example["probability"], abs=1e-5)
        assert data["all_probabilities"] == pytest.approx(example["all_probabilities"], abs=1e-5)
        assert sum(data["all_probabilities"]) == pytest.approx(1.0)
        assert 0 <= data["probability"] <= 1
        assert data["requires_review"] == example["requires_review"]
        meta = client.get("/model-info").json()
        assert data["class_name"] == meta["class_names"][data["predicted_class"]]
        assert data["model_version"] == meta["model_version"]


@pytest.mark.parametrize("confidence, expected", [(0.549, True), (0.55, False), (0.551, False)])
def test_review_threshold(client, confidence, expected):
    # Проверяем решения ниже порога, на его границе и выше.
    class FixedModel:
        classes_ = np.arange(10)

        def predict_proba(self, pixels):
            # Задаём известную уверенность, чтобы проверить порог независимо от обученной модели.
            return np.array([[confidence] + [(1 - confidence) / 9] * 9])

    service.app.state.artifacts = {
        "pipeline": FixedModel(),
        "meta": {"threshold": 0.55, "model_version": "test", "class_names": list("0123456789")},
    }
    response = client.post("/predict", json={"pixels": [0] * 784})
    assert response.status_code == 200
    assert response.json()["requires_review"] is expected


def test_missing_model(monkeypatch, tmp_path):
    # При отсутствии артефактов сервис должен сообщать о недоступности модели.
    monkeypatch.setattr(service, "ARTIFACTS", tmp_path)
    with TestClient(service.app) as client:
        assert client.get("/health").json()["model_loaded"] is False
        assert client.get("/health").json()["status"] == "degraded"
        assert client.get("/model-info").status_code == 503
        assert client.post("/predict", json={"pixels": [0] * 784}).status_code == 503


def test_mismatched_artifacts(monkeypatch, tmp_path):
    # Проверяем отказ от загрузки модели, не соответствующей метаданным.
    meta = json.loads((service.ARTIFACTS / "meta.json").read_text(encoding="utf-8"))
    (tmp_path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (tmp_path / "pipeline.pkl").write_bytes(b"partial or different model")
    monkeypatch.setattr(service, "ARTIFACTS", tmp_path)
    with TestClient(service.app) as client:
        assert client.get("/health").json()["status"] == "degraded"


def test_docs(client):
    # Проверяем доступность интерактивной документации.
    assert client.get("/docs").status_code == 200
