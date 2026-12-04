"""Runpod Serverless handler: text prompt in, FLUX-generated image(s) out.

Request:  {"input": {"prompt": "a red fox in the snow", "seed": 42}}
Response: {"images": [{"image": "<base64>", "seed": 42}], "mime_type": "image/png", ...}

Run locally (tiny test model, no GPU needed): see README, "Run locally".
"""

from __future__ import annotations

import base64
import io
import logging
import os
import random
import time
from typing import Any

import runpod

from model import FluxModel
from schema import MAX_SEED, parse_input
from version import __version__

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("handler")
for _noisy in ("httpx", "httpx2", "httpcore", "urllib3"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)

_MODEL: FluxModel | None = None


def get_model() -> FluxModel:
    """Load the pipeline once per worker process and reuse it for every job."""
    global _MODEL
    if _MODEL is None:
        started = time.perf_counter()
        _MODEL = FluxModel()
        log.info("Worker %s: model ready in %.1fs: %s", __version__, time.perf_counter() - started,
                 _MODEL.describe())
    return _MODEL


def _min_side() -> int | None:
    value = os.environ.get("MIN_IMAGE_SIDE", "").strip()
    return int(value) if value else None


def encode_image(image: Any, fmt: str, quality: int) -> str:
    buf = io.BytesIO()
    if fmt == "png":
        image.save(buf, format="PNG")
    elif fmt == "jpeg":
        image.convert("RGB").save(buf, format="JPEG", quality=quality)
    else:
        image.save(buf, format="WEBP", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def handler(job: dict[str, Any]) -> dict[str, Any]:
    params, errors = parse_input(job.get("input"), min_side=_min_side())
    if params is None:
        # A returned "error" key marks the job FAILED without crashing the worker.
        return {"error": "Invalid input: " + "; ".join(errors)}

    import torch

    model = get_model()
    # A seed only needs to vary, not be unpredictable.
    base_seed = params.seed if params.seed is not None else random.randint(0, MAX_SEED)  # nosec B311
    seeds = [(base_seed + i) % (MAX_SEED + 1) for i in range(params.num_images)]
    # CPU generators give the same image for the same seed on any GPU type.
    generators = [torch.Generator("cpu").manual_seed(s) for s in seeds]

    started = time.perf_counter()
    try:
        with torch.inference_mode():
            result = model.pipe(
                prompt=params.prompt,
                width=params.width,
                height=params.height,
                num_inference_steps=params.num_inference_steps,
                guidance_scale=params.guidance_scale,
                max_sequence_length=params.max_sequence_length,
                num_images_per_prompt=params.num_images,
                generator=generators,
            )
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        log.exception("Out of GPU memory")
        # refresh_worker replaces this worker after the job, in case memory is fragmented.
        return {
            "error": "Out of GPU memory. Lower width/height/num_images, or use a larger GPU.",
            "refresh_worker": True,
        }
    inference_s = time.perf_counter() - started

    images = [
        {"image": encode_image(img, params.output_format, params.quality), "seed": seed}
        for img, seed in zip(result.images, seeds, strict=True)
    ]
    log.info(
        "Generated %d image(s) %dx%d, %d steps in %.2fs",
        len(images), params.width, params.height, params.num_inference_steps, inference_s,
    )
    return {
        "images": images,
        "mime_type": f"image/{params.output_format}",
        "parameters": params.to_dict(),
        "model": model.describe(),
        "timings": {"inference_s": round(inference_s, 3)},
        "worker_version": __version__,
    }


if __name__ == "__main__":
    # Load before accepting jobs: the worker only reports ready once FLUX is in memory.
    get_model()
    runpod.serverless.start({"handler": handler})
