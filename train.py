import argparse
import gzip
import hashlib
import json
import struct
import tempfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from app.preprocessing import normalize_pixels

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
SOURCE = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
SEED = 42
CLASSES = [
    "Футболка/топ", "Брюки", "Свитер", "Платье", "Пальто",
    "Сандалии", "Рубашка", "Кроссовки", "Сумка", "Ботинки",
]
FILES = {
    "train_images": ("train-images-idx3-ubyte.gz", 2051, (60000, 28, 28)),
    "train_labels": ("train-labels-idx1-ubyte.gz", 2049, (60000,)),
    "test_images": ("t10k-images-idx3-ubyte.gz", 2051, (10000, 28, 28)),
    "test_labels": ("t10k-labels-idx1-ubyte.gz", 2049, (10000,)),
}


def load_data():
    """Загружает официальные файлы датасета и проверяет данные из локального кэша."""
    DATA.mkdir(exist_ok=True)
    arrays = {}
    checksums = {}
    for key, (name, magic, shape) in FILES.items():
        path = DATA / name
        if not path.exists():
            print(f"Загрузка {name}...", flush=True)
            with urllib.request.urlopen(SOURCE + name, timeout=120) as response:
                payload = response.read()
            temporary = path.with_suffix(".download")
            temporary.write_bytes(payload)
            temporary.replace(path)
        payload = path.read_bytes()
        checksums[name] = hashlib.sha256(payload).hexdigest()
        raw = gzip.decompress(payload)
        header_size = 4 * (len(shape) + 1)
        header = struct.unpack(">" + "I" * (len(shape) + 1), raw[:header_size])
        if header != (magic, *shape) or len(raw) != header_size + int(np.prod(shape)):
            raise ValueError(f"Некорректный IDX-файл: {path}")
        arrays[key] = np.frombuffer(raw, dtype=np.uint8, offset=header_size).reshape(shape)

    if set(np.unique(arrays["train_labels"])) != set(range(10)):
        raise ValueError("Ожидались все десять классов в обучающем наборе")
    if not np.isin(arrays["test_labels"], range(10)).all():
        raise ValueError("Недопустимые метки тестового набора")

    # Одинаковые изображения в обучении и проверке могут завысить оценку качества.
    images = np.concatenate([arrays["train_images"], arrays["test_images"]])
    hashes = [hashlib.sha256(image.tobytes()).digest() for image in images]
    if len(set(hashes)) != len(hashes):
        raise ValueError("Найдены повторяющиеся изображения. Проверьте данные до сплита")
    return arrays, checksums


def classification_metrics(labels, probabilities, classes, threshold):
    # Считаем общее качество и качество решений, принятых без модератора.
    predictions = classes[probabilities.argmax(axis=1)]
    accepted = probabilities.max(axis=1) >= threshold
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro")),
        "coverage": float(accepted.mean()),
        "auto_accuracy": float(accuracy_score(labels[accepted], predictions[accepted]))
        if accepted.any() else None,
        "automatic_count": int(accepted.sum()),
        "review_count": int((~accepted).sum()),
    }


def select_threshold(labels, probabilities, classes):
    # Выбираем порог по точности авторазметки и доле автоматически принятых изображений.
    rows = []
    for threshold in np.round(np.arange(0.10, 1.00, 0.05), 2):
        metrics = classification_metrics(labels, probabilities, classes, float(threshold))
        rows.append({"threshold": float(threshold), **metrics})
    eligible = [
        row for row in rows
        if row["auto_accuracy"] is not None
        and row["auto_accuracy"] >= 0.90 and row["coverage"] >= 0.40
    ]
    if eligible:
        selected = max(eligible, key=lambda row: row["coverage"])
    else:
        selected = max(
            (row for row in rows if row["auto_accuracy"] is not None),
            key=lambda row: (row["auto_accuracy"], row["coverage"]),
        )
    return selected["threshold"], rows, bool(eligible)


def train(model_version, threshold=None, output_dir=ARTIFACTS):
    # Повторяем эксперимент практики 3 и сохраняем модель вместе с результатами оценки.
    arrays, checksums = load_data()
    images = arrays["train_images"].reshape(60000, 784)
    labels = arrays["train_labels"]
    train_indices, val_indices = train_test_split(
        np.arange(len(labels)), test_size=0.1, stratify=labels, random_state=SEED,
    )
    np.savez_compressed(DATA / "split_indices.npz", train=train_indices, val=val_indices)
    pipeline = Pipeline([
        ("normalize", FunctionTransformer(normalize_pixels, validate=True)),
        ("clf", LogisticRegression(max_iter=1000, solver="lbfgs", C=1.0, random_state=SEED)),
    ])
    print("Обучение на 54000 изображениях...", flush=True)
    pipeline.fit(images[train_indices].astype(np.float32), labels[train_indices])
    if pipeline["clf"].n_iter_.max() >= 1000:
        raise RuntimeError("Оптимизатор достиг лимита итераций. Артефакты не опубликованы")
    val_probabilities = pipeline.predict_proba(images[val_indices].astype(np.float32))
    classes = pipeline.classes_
    threshold_mode = "fixed" if threshold is not None else "selected"
    threshold_rows = []
    if threshold is None:
        threshold, threshold_rows, _ = select_threshold(labels[val_indices], val_probabilities, classes)
    validation = classification_metrics(labels[val_indices], val_probabilities, classes, threshold)
    # Порог уже выбран на валидации. Теперь оцениваем модель на отдельной тестовой выборке.
    test_pixels = arrays["test_images"].reshape(10000, 784).astype(np.float32)
    test_probabilities = pipeline.predict_proba(test_pixels)
    test = classification_metrics(arrays["test_labels"], test_probabilities, classes, threshold)
    baseline_class = int(np.bincount(labels[train_indices], minlength=10).argmax())
    baseline_predictions = np.full(len(val_indices), baseline_class)
    baseline = {
        "accuracy": float(accuracy_score(labels[val_indices], baseline_predictions)),
        "macro_f1": float(f1_score(labels[val_indices], baseline_predictions, average="macro")),
    }
    meta = {
        "model_version": model_version,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "features": 784,
        "classes": 10,
        "class_names": CLASSES,
        "threshold": threshold,
        "threshold_mode": threshold_mode,
        "threshold_conditions_met": (validation["auto_accuracy"] or 0) >= 0.90 and validation["coverage"] >= 0.40,
        "input": {"shape": [28, 28], "pixel_range": [0, 255], "order": "row-major",
                  "normalization": "float32 / 255 inside Pipeline"},
        "data": {"name": "Fashion-MNIST", "version": "official IDX",
                 "source": SOURCE, "sha256": checksums,
                 "train_size": 54000, "validation_size": 6000, "test_size": 10000,
                 "seed": SEED, "duplicates": 0, "missing_values": 0},
        "metrics": {"validation": validation, "test": test, "baseline_validation": baseline},
        "threshold_search": threshold_rows,
        "library_versions": {
            "scikit-learn": sklearn_version, "numpy": np.__version__, "joblib": joblib.__version__,
        },
    }
    etalon = []
    for index in range(5):
        probabilities = test_probabilities[index]
        predicted = int(classes[probabilities.argmax()])
        etalon.append({
            "pixels": test_pixels[index].astype(int).tolist(),
            "true_class": int(arrays["test_labels"][index]),
            "expected_class": predicted,
            "probability": float(probabilities.max()),
            "all_probabilities": probabilities.tolist(),
            "requires_review": bool(probabilities.max() < threshold),
        })
    # Сначала записываем артефакты во временную папку, затем заменяем рабочие файлы.
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_dir) as staging:
        staging = Path(staging)
        joblib.dump(pipeline, staging / "pipeline.pkl")
        meta["model_sha256"] = hashlib.sha256((staging / "pipeline.pkl").read_bytes()).hexdigest()
        (staging / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        (staging / "etalon.json").write_text(json.dumps(etalon, ensure_ascii=False, indent=2), encoding="utf-8")
        for name in ("pipeline.pkl", "etalon.json", "meta.json"):
            (staging / name).replace(output_dir / name)
    print(json.dumps({"threshold": threshold, "validation": validation, "test": test},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Обучение Fashion-MNIST как в практике 3")
    parser.add_argument("--model-version", default="1.1.0")
    parser.add_argument("--threshold", type=float, help="Фиксированный порог уверенности от 0 до 1")
    parser.add_argument("--output-dir", type=Path, default=ARTIFACTS, help="Папка для артефактов")
    args = parser.parse_args()
    if args.threshold is not None and not 0 <= args.threshold <= 1:
        parser.error("--threshold должен быть числом от 0 до 1")
    train(args.model_version, args.threshold, args.output_dir)
