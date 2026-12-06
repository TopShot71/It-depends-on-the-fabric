import joblib
import numpy as np

from app.main import ARTIFACTS


def test_saved_pipeline_normalizes_raw_pixels():
    # Проверяем перевод исходных яркостей в диапазон от нуля до единицы.
    pipeline = joblib.load(ARTIFACTS / "pipeline.pkl")
    pixels = np.zeros((1, 784), dtype=np.float32)
    pixels[0, :3] = [0, 127.5, 255]
    np.testing.assert_allclose(pipeline["normalize"].transform(pixels)[0, :3], [0, 0.5, 1])
