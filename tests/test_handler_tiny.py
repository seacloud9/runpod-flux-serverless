"""Runs the real handler + FluxPipeline against the tiny test checkpoint.

This checks the handler's contract and wiring (validation, seeding, encoding,
output shape). Image quality is not checked: the tiny weights are random.
Run via `make test`, which points MODEL_ID at the tiny pipeline.
"""

import base64
import io
import os

import pytest
from PIL import Image

pytestmark = pytest.mark.tiny_model

if os.environ.get("MODEL_ID") != "hf-internal-testing/tiny-flux-pipe":
    pytest.skip("set MODEL_ID=hf-internal-testing/tiny-flux-pipe (use `make test`)", allow_module_level=True)

import handler  # noqa: E402

BASE = {"prompt": "a red fox in the snow", "width": 64, "height": 48, "num_inference_steps": 2}


def run(**overrides):
    return handler.handler({"id": "test", "input": {**BASE, **overrides}})


def decode(item) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(item["image"])))


def test_returns_png_of_requested_size_with_seed():
    out = run(seed=42)
    assert "error" not in out
    assert out["mime_type"] == "image/png"
    assert [i["seed"] for i in out["images"]] == [42]
    img = decode(out["images"][0])
    assert img.format == "PNG" and img.size == (64, 48)
    assert out["model"]["id"] == "hf-internal-testing/tiny-flux-pipe"
    assert out["parameters"]["prompt"] == BASE["prompt"]
    assert out["timings"]["inference_s"] >= 0


def test_same_seed_same_image():
    a = run(seed=7)["images"][0]["image"]
    b = run(seed=7)["images"][0]["image"]
    c = run(seed=8)["images"][0]["image"]
    assert a == b and a != c


def test_random_seed_is_reported():
    seed = run()["images"][0]["seed"]
    assert isinstance(seed, int) and seed >= 0


def test_multiple_images_get_consecutive_seeds():
    out = run(seed=100, num_images=3)
    assert [i["seed"] for i in out["images"]] == [100, 101, 102]


def test_jpeg_and_webp_output():
    assert decode(run(seed=1, output_format="jpeg")["images"][0]).format == "JPEG"
    assert decode(run(seed=1, output_format="webp")["images"][0]).format == "WEBP"


def test_invalid_input_returns_error_and_worker_keeps_working():
    bad = handler.handler({"id": "bad", "input": {"width": 64}})
    assert set(bad) == {"error"} and "prompt is required" in bad["error"]
    assert "error" not in run(seed=3)
