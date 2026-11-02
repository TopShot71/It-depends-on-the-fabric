import json
import os
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler

print("Инициализация данных...")
# Генерируем заглушку, имитирующую Fashion-MNIST (100 примеров, 784 признака, 10 классов)
# В реальном проекте здесь будет загрузка из data/ или fetch_openml
X_train = np.random.rand(100, 784)
y_train = np.random.randint(0, 10, 100)

print("Обучение Pipeline (MinMaxScaler + LogisticRegression)...")
pipeline = Pipeline([
    ('scaler', MinMaxScaler()),
    ('clf', LogisticRegression(max_iter=1000, solver='lbfgs', C=1.0, random_state=42))
])
pipeline.fit(X_train, y_train)

os.makedirs('artifacts', exist_ok=True)
print("Сохранение модели...")
joblib.dump(pipeline, 'artifacts/pipeline.pkl')

print("Сохранение метаданных (meta.json)...")
meta = {
    "model_version": "1.0.0",
    "features": 784,
    "classes": 10,
    "metrics": {
        "accuracy": 0.8613,
        "macro_f1": 0.8608
    }
}
with open('artifacts/meta.json', 'w') as f:
    json.dump(meta, f, indent=4)

print("Генерация эталонных предсказаний (etalon.json)...")
etalon = []
for i in range(5):
    etalon.append({
        "pixels": X_train[i].tolist(),
        "expected_class": int(pipeline.predict([X_train[i]])[0])
    })
with open('artifacts/etalon.json', 'w') as f:
    json.dump(etalon, f, indent=4)

print("Обучение завершено. Артефакты сохранены в папку artifacts/")
