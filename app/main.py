from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import json
import os
import numpy as np

app = FastAPI(title="Fashion-MNIST Classifier API", description="Сервис классификации одежды по фото (28x28)")

pipeline = None
meta = None

class PredictRequest(BaseModel):
    pixels: list[float] = Field(..., min_length=784, max_length=784, description="Массив из 784 пикселей (28x28)")

@app.on_event("startup")
def load_artifacts():
    global pipeline, meta
    if os.path.exists("artifacts/pipeline.pkl"):
        pipeline = joblib.load("artifacts/pipeline.pkl")
    if os.path.exists("artifacts/meta.json"):
        with open("artifacts/meta.json", "r") as f:
            meta = json.load(f)

@app.get("/health")
def health():
    return {"status": "ok", "model_version": meta.get("model_version", "unknown") if meta else "unknown"}

@app.get("/model-info")
def model_info():
    if meta:
        return meta
    raise HTTPException(status_code=404, detail="Метаданные модели не найдены (meta.json отсутствует)")

@app.post("/predict")
def predict(req: PredictRequest):
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Модель не загружена. Сначала запустите train.py")
    
    # Преобразуем входящий массив в нужную форму (1, 784)
    X = np.array(req.pixels).reshape(1, -1)
    
    pred_class = int(pipeline.predict(X)[0])
    probs = pipeline.predict_proba(X)[0]
    
    return {
        "predicted_class": pred_class,
        "probability": float(probs[pred_class]),
        "all_probabilities": probs.tolist()
    }
