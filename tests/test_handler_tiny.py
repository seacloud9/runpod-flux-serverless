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
    assert out["worker_version"] == handler.__version__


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


def test_seeds_wrap_at_the_top_of_the_range():
    from schema import MAX_SEED

    out = run(seed=MAX_SEED, num_images=2)
    assert [i["seed"] for i in out["images"]] == [MAX_SEED, 0]


def test_pixel_budget_rejected_before_inference(monkeypatch):
    monkeypatch.setattr(handler, "get_model", lambda: pytest.fail("model must not be touched"))
    out = handler.handler({"id": "big", "input": {"prompt": "x", "width": 2048, "height": 2048, "num_images": 4}})
    assert "width x height x num_images must be at most" in out["error"]


class _Raising:
    def __init__(self, exc):
        self.exc = exc

    def pipe(self, **kwargs):
        raise self.exc


def test_out_of_memory_fails_the_job_and_recycles_the_worker(monkeypatch):
    import torch

    monkeypatch.setattr(handler, "get_model", lambda: _Raising(torch.OutOfMemoryError("CUDA out of memory")))
    out = run(seed=1)
    assert out["refresh_worker"] is True and "Out of GPU memory" in out["error"]


def test_unexpected_errors_propagate_to_the_sdk(monkeypatch):
    monkeypatch.setattr(handler, "get_model", lambda: _Raising(RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"):
        run(seed=1)


# --- The same cases through the Runpod SDK's own job runner -------------------
# These pin down how the SDK turns our return values into a job result: the
# "error" key marks the job FAILED, "refresh_worker" becomes stopPod, and an
# exception becomes a FAILED job carrying the traceback.


def sdk_result(job_input):
    import asyncio

    from runpod.serverless.modules.rp_job import run_job

    return asyncio.run(run_job(handler.handler, {"id": "sdk", "input": job_input}))


def test_sdk_success_returns_output_only():
    result = sdk_result({**BASE, "seed": 5})
    assert set(result) == {"output"} and result["output"]["images"][0]["seed"] == 5


def test_sdk_marks_validation_errors_failed_without_output():
    result = sdk_result({"width": 64})
    assert set(result) == {"error"} and "prompt is required" in result["error"]


def test_sdk_turns_refresh_worker_into_stop_pod(monkeypatch):
    import torch

    monkeypatch.setattr(handler, "get_model", lambda: _Raising(torch.OutOfMemoryError("oom")))
    result = sdk_result({**BASE, "seed": 1})
    assert result["stopPod"] is True and "Out of GPU memory" in result["error"]
    assert "output" not in result  # refresh_worker is not leaked to the caller


def test_sdk_reports_exceptions_with_type_and_message(monkeypatch):
    import json

    monkeypatch.setattr(handler, "get_model", lambda: _Raising(RuntimeError("boom")))
    info = json.loads(sdk_result({**BASE, "seed": 1})["error"])
    assert info["error_type"] == "<class 'RuntimeError'>" and info["error_message"] == "boom"
