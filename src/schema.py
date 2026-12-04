"""Input validation for the FLUX text-to-image job.

Kept free of torch/diffusers imports so it can be unit-tested instantly.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

MAX_SEED = 2**32 - 1
MAX_PROMPT_CHARS = 4000
OUTPUT_FORMATS = ("png", "jpeg", "webp")
# width * height * num_images. Allows four 1024x1024 images or one 2048x2048 image.
# Larger requests risk the 600 s execution timeout (four 1024x1024 images took
# 70 s on the verified GPU, and attention cost grows faster than pixel count) and
# base64 responses beyond the SDK's 20 MB advisory limit.
MAX_TOTAL_PIXELS = 4 * 1024 * 1024


@dataclass(frozen=True)
class GenerationParams:
    prompt: str
    width: int = 1024
    height: int = 1024
    num_inference_steps: int = 28
    guidance_scale: float = 3.5
    seed: int | None = None
    num_images: int = 1
    max_sequence_length: int = 512
    output_format: str = "png"
    quality: int = 90

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# name -> (python type(s), min, max). Bounds are inclusive; None means unbounded.
_NUMERIC_FIELDS: dict[str, tuple[tuple[type, ...], float | None, float | None]] = {
    "width": ((int,), 256, 2048),
    "height": ((int,), 256, 2048),
    "num_inference_steps": ((int,), 1, 100),
    "guidance_scale": ((int, float), 0.0, 20.0),
    "seed": ((int,), 0, MAX_SEED),
    "num_images": ((int,), 1, 4),
    "max_sequence_length": ((int,), 1, 512),
    "quality": ((int,), 1, 100),
}
_ALLOWED_KEYS = set(GenerationParams.__dataclass_fields__)


def parse_input(
    raw: Any, *, min_side: int | None = None
) -> tuple[GenerationParams | None, list[str]]:
    """Validate a job's ``input`` dict.

    Returns ``(params, [])`` on success or ``(None, errors)`` on failure.
    ``min_side`` overrides the 256px lower bound on width/height (used only by
    the tiny local test model, which is too small to render 256px quickly).
    """
    if not isinstance(raw, dict):
        return None, ["input must be a JSON object"]

    errors: list[str] = []

    unknown = sorted(set(raw) - _ALLOWED_KEYS)
    if unknown:
        errors.append(f"unknown input field(s): {', '.join(unknown)}")

    prompt = raw.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        errors.append("prompt is required and must be a non-empty string")
    elif len(prompt) > MAX_PROMPT_CHARS:
        errors.append(f"prompt must be at most {MAX_PROMPT_CHARS} characters")

    values: dict[str, Any] = {}
    for name, (types, lo, hi) in _NUMERIC_FIELDS.items():
        if name not in raw or (name == "seed" and raw[name] is None):
            continue
        value = raw[name]
        # bool is a subclass of int; reject it explicitly.
        if isinstance(value, bool) or not isinstance(value, types):
            kind = "a number" if float in types else "an integer"
            errors.append(f"{name} must be {kind}")
            continue
        if isinstance(value, float) and not math.isfinite(value):
            errors.append(f"{name} must be a finite number")
            continue
        if name in ("width", "height") and min_side is not None:
            lo = min_side
        if (lo is not None and value < lo) or (hi is not None and value > hi):
            errors.append(f"{name} must be between {lo} and {hi}")
            continue
        values[name] = float(value) if float in types else value

    for side in ("width", "height"):
        if side in values and values[side] % 16 != 0:
            errors.append(f"{side} must be a multiple of 16")

    budget_fields = ("width", "height", "num_images")
    width, height, count = (values.get(f, getattr(GenerationParams, f)) for f in budget_fields)
    # Skip when one of them was invalid: its default would make the message misleading.
    budget_known = all(f in values or f not in raw for f in budget_fields)
    if budget_known and width * height * count > MAX_TOTAL_PIXELS:
        errors.append(
            f"width x height x num_images must be at most {MAX_TOTAL_PIXELS} pixels "
            f"(got {width}x{height}x{count}); lower the size or the image count"
        )

    if "output_format" in raw:
        fmt = raw["output_format"]
        if not isinstance(fmt, str) or fmt.lower() not in OUTPUT_FORMATS:
            errors.append(f"output_format must be one of: {', '.join(OUTPUT_FORMATS)}")
        else:
            values["output_format"] = fmt.lower()

    if errors:
        return None, errors
    return GenerationParams(prompt=prompt.strip(), **values), []


def describe_limits(*, min_side: int | None = None) -> dict[str, Any]:
    """Bounds and defaults for each field, for clients that build a form (scripts/ui.py)."""
    defaults = {name: f.default for name, f in GenerationParams.__dataclass_fields__.items() if name != "prompt"}
    fields: dict[str, Any] = {}
    for name, (types, lo, hi) in _NUMERIC_FIELDS.items():
        if name in ("width", "height") and min_side is not None:
            lo = min_side
        fields[name] = {"min": lo, "max": hi, "integer": float not in types, "default": defaults[name]}
    fields["output_format"] = {"choices": list(OUTPUT_FORMATS), "default": defaults["output_format"]}
    return {
        "fields": fields,
        "max_prompt_chars": MAX_PROMPT_CHARS,
        "max_total_pixels": MAX_TOTAL_PIXELS,
        "side_multiple": 16,
    }
