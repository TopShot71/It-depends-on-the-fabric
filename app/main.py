import hashlib
import json
from io import BytesIO
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"
logger = logging.getLogger(__name__)


def load_artifacts():
    """Загружает модель и метаданные, проверяя их соответствие."""
    try:
        meta = json.loads((ARTIFACTS / "meta.json").read_text(encoding="utf-8"))
        model_bytes = (ARTIFACTS / "pipeline.pkl").read_bytes()
        if hashlib.sha256(model_bytes).hexdigest() != meta["model_sha256"]:
            raise ValueError("Контрольная сумма модели не соответствует метаданным")
        pipeline = joblib.load(BytesIO(model_bytes))
        if pipeline.n_features_in_ != 784 or list(pipeline.classes_) != list(range(10)):
            raise ValueError("Модель должна принимать 784 признака и возвращать десять классов")
        if not 0 <= meta["threshold"] <= 1 or len(meta["class_names"]) != 10:
            raise ValueError("Некорректный порог или названия классов")
        return {"pipeline": pipeline, "meta": meta}
    except (OSError, ValueError, KeyError, TypeError, EOFError):
        logger.exception("Не удалось загрузить модель и метаданные")
        return {"pipeline": None, "meta": None}


@asynccontextmanager
async def lifespan(app):
    # Загружаем артефакты один раз перед обработкой запросов.
    app.state.artifacts = load_artifacts()
    yield


app = FastAPI(
    title="Fashion-MNIST Classifier API",
    version="1.1.0",
    description="Классификация одежды по 784 яркостям изображения 28×28, диапазон 0–255.",
    lifespan=lifespan,
)

Pixel = Annotated[float, Field(ge=0, le=255, allow_inf_nan=False)]


class PredictRequest(BaseModel):
    pixels: list[Pixel] = Field(
        ..., min_length=784, max_length=784,
        description="Пиксели чёрно-белого изображения 28×28 построчно, яркости от 0 до 255",
    )


@app.get("/health")
def health():
    # Сообщаем, загрузилась ли модель и какая версия доступна.
    state = app.state.artifacts
    loaded = state["pipeline"] is not None
    return {
        "status": "ok" if loaded else "degraded",
        "model_loaded": loaded,
        "model_version": state["meta"]["model_version"] if loaded else "unknown",
    }


@app.get("/model-info")
def model_info():
    # Возвращаем паспорт загруженной модели.
    meta = app.state.artifacts["meta"]
    if meta is None:
        raise HTTPException(status_code=503, detail="Метаданные модели недоступны")
    return meta


@app.post("/predict")
def predict(req: PredictRequest):
    # Получаем вероятности классов и решаем, нужна ли ручная проверка.
    state = app.state.artifacts
    pipeline, meta = state["pipeline"], state["meta"]
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Модель не загружена. Выполните python train.py")
    pixels = np.asarray(req.pixels, dtype=np.float32).reshape(1, 784)
    probabilities = pipeline.predict_proba(pixels)[0]
    winner = int(probabilities.argmax())
    predicted = int(pipeline.classes_[winner])
    confidence = float(probabilities[winner])
    return {
        "predicted_class": predicted,
        "probability": confidence,
        "all_probabilities": probabilities.tolist(),
        "class_name": meta["class_names"][predicted],
        "threshold": meta["threshold"],
        "requires_review": confidence < meta["threshold"],
        "model_version": meta["model_version"],
    }
