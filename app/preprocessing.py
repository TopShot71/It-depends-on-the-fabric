import numpy as np


# Отдельный модуль позволяет найти функцию при загрузке сохранённого пайплайна.
def normalize_pixels(pixels):
    """Приводит яркости пикселей из диапазона 0–255 к диапазону 0–1."""
    return np.asarray(pixels, dtype=np.float32) / 255.0
