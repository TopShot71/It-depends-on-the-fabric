# Практика 4. Развёртывание модели

**Команда:** Смотря какой fabric (Группа 1)
**Тема:** Классификатор одежды по изображениям (Fashion-MNIST)

## Структура проекта
- `app/` — FastAPI сервис (эндпоинты `/health`, `/model-info`, `/predict`)
- `tests/` — тесты для API
- `train.py` — скрипт обучения модели и сохранения пайплайна, метрик (meta.json) и эталонов (etalon.json)
- `Dockerfile` — файл для сборки контейнера

## Как запускать

1. **Установка зависимостей:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Обучение модели:**
   ```bash
   python train.py
   ```
   *Это создаст папку `artifacts` с моделью и метаданными.*

3. **Запуск сервиса локально:**
   ```bash
   uvicorn app.main:app --reload
   ```

4. **Запуск тестов:**
   ```bash
   pytest tests/
   ```

5. **Сборка и запуск через Docker:**
   ```bash
   docker build -t fashion-mnist-service .
   docker run -p 8000:8000 fashion-mnist-service
   ```
