"""Regression coverage for full-resolution image lifetime during inference."""
import gc
import weakref

import numpy as np
from PIL import Image

from backend import crop_selector, inference_service


def test_full_resolution_pillow_image_is_released_before_segmentation(tmp_path, monkeypatch):
    photo = tmp_path / "photo.png"
    Image.new("RGB", (32, 32), (20, 60, 100)).save(photo)
    converted = []
    original_convert = Image.Image.convert

    def record_convert(image, *args, **kwargs):
        result = original_convert(image, *args, **kwargs)
        if not converted:
            converted.append(weakref.ref(result))
        return result

    monkeypatch.setattr(Image.Image, "convert", record_convert)
    monkeypatch.setattr(crop_selector, "select_crop", lambda *_: ((0, 0, 224, 224),))

    class Segmenter:
        def run(self, *_args):
            gc.collect()
            assert converted and converted[0]() is None, "full-resolution Pillow image survives into segmentation"
            return [np.ones((1, 448, 448), dtype=np.uint8)]

    class Regressor:
        def run(self, *_args):
            return [np.array([0.5], dtype=np.float32)]

    inference_service.predict_photo(photo, tmp_path / "model.jpg", None, Regressor(), Segmenter())
