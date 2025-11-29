from pathlib import Path

import cv2

from edge import agent


def test_run_inference_on_sample_image() -> None:
    img_path = Path(__file__).resolve().parents[1] / "tests" / "images" / "image.png"
    img = cv2.imread(str(img_path))
    assert img is not None, "sample image not found"

    value = agent.run_inference(img)
    assert isinstance(value, float)
    assert value >= 0.0
