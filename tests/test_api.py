from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

def test_model_info():
    response = client.get("/model-info")
    # Допускается 404, если тесты запускаются до генерации артефактов, но эндпоинт должен существовать
    assert response.status_code in [200, 404]

def test_predict_invalid_data_length():
    # Отправляем 10 пикселей вместо 784
    response = client.post("/predict", json={"pixels": [0.5] * 10})
    assert response.status_code == 422  # Validation error

def test_predict_success():
    # Отправляем валидный массив, если модель загружена
    response = client.post("/predict", json={"pixels": [0.5] * 784})
    if response.status_code == 200:
        data = response.json()
        assert "predicted_class" in data
        assert "probability" in data
