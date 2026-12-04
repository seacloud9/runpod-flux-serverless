"""Locate FLUX weights and load the diffusers pipeline once per worker.

Where the weights come from, in order:

1. ``MODEL_PATH``: an explicit local directory. A baked image sets this.
2. Runpod model cache: the endpoint's **Model** field makes Runpod place the
   Hugging Face repo at
   ``/runpod-volume/huggingface-cache/hub/models--{org}--{name}/snapshots/{commit}``
   before the worker starts.
3. Hugging Face Hub download into ``HF_HOME``. This is the fallback. It needs
   ``HF_TOKEN`` for gated repos, and ``ALLOW_DOWNLOAD=0`` turns it off.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

DEFAULT_MODEL_ID = "black-forest-labs/FLUX.1-dev"
DEFAULT_CACHE_ROOT = "/runpod-volume/huggingface-cache/hub"
SUPPORTED_DTYPES = ("bfloat16", "float16", "float32")


def _env(name: str, default: str = "") -> str:
    """Read an env var, treating an empty string as unset (Docker ENV quirk)."""
    value = os.environ.get(name, "").strip()
    return value or default


def _env_flag(name: str, default: bool) -> bool:
    value = _env(name)
    if not value:
        return default
    return value.lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class ModelSource:
    location: str  # local directory or Hugging Face repo id
    kind: str  # "path" | "runpod-cache" | "hub"
    model_id: str
    revision: str


def find_cached_snapshot(model_id: str, revision: str, cache_root: str) -> Path | None:
    """Return the snapshot dir for ``model_id@revision`` in an HF-layout cache.

    Matches the requested revision through ``refs/<revision>`` or a commit
    hash. It accepts a lone snapshot only when no ref file exists, and never
    picks one of several snapshots by guessing.
    """
    repo_dir = Path(cache_root) / f"models--{model_id.replace('/', '--')}"
    snapshots = repo_dir / "snapshots"
    if not snapshots.is_dir():
        return None

    candidate: Path | None = None
    ref_file = repo_dir / "refs" / revision
    if (snapshots / revision).is_dir():
        candidate = snapshots / revision
    elif ref_file.is_file():
        candidate = snapshots / ref_file.read_text().strip()
    else:
        found = [p for p in snapshots.iterdir() if p.is_dir()]
        if len(found) == 1:
            log.warning("No refs/%s in %s; using the only snapshot %s", revision, repo_dir, found[0].name)
            candidate = found[0]
        elif found:
            log.warning("No refs/%s in %s and %d snapshots; not guessing", revision, repo_dir, len(found))

    if candidate is None or not (candidate / "model_index.json").is_file():
        return None
    return candidate


def resolve_model_source() -> ModelSource:
    model_id = _env("MODEL_ID", DEFAULT_MODEL_ID)
    revision = _env("MODEL_REVISION", "main")

    explicit = _env("MODEL_PATH")
    if explicit:
        if not (Path(explicit) / "model_index.json").is_file():
            raise RuntimeError(f"MODEL_PATH={explicit} does not contain model_index.json")
        return ModelSource(explicit, "path", model_id, revision)

    cache_root = _env("RUNPOD_HF_CACHE_ROOT", DEFAULT_CACHE_ROOT)
    snapshot = find_cached_snapshot(model_id, revision, cache_root)
    if snapshot is not None:
        return ModelSource(str(snapshot), "runpod-cache", model_id, revision)

    root = Path(cache_root)
    # The Runpod SDK uses the same check: this variable is only set on a deployed worker.
    deployed = bool(_env("RUNPOD_WEBHOOK_GET_JOB"))
    if not deployed and not root.exists():
        # Local runs and CI have no Runpod cache; that's expected, not a problem.
        log.info("No Runpod model cache at %s (not running on Runpod); using the Hugging Face Hub", cache_root)
        return ModelSource(model_id, "hub", model_id, revision)
    try:
        folders = sorted(islice((p.name for p in root.glob("models--*") if p.is_dir()), 20))
    except OSError:
        folders = ["<unreadable>"]
    log.warning(
        "Runpod cache miss: root_exists=%s, model_folders=%s (at most 20), HF_TOKEN=%s",
        root.exists(), folders, "set" if _env("HF_TOKEN") else "unset",
    )
    return ModelSource(model_id, "hub", model_id, revision)


def pick_device_and_dtype() -> tuple[str, Any]:
    import torch

    device = _env("DEVICE")
    if not device:
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    dtype_name = _env("TORCH_DTYPE", "float32" if device == "cpu" else "bfloat16")
    if dtype_name not in SUPPORTED_DTYPES:
        raise RuntimeError(f"TORCH_DTYPE={dtype_name!r} is not one of: {', '.join(SUPPORTED_DTYPES)}")
    return device, getattr(torch, dtype_name)


class FluxModel:
    """Wraps a loaded FluxPipeline plus how it was loaded (for logs and outputs)."""

    def __init__(self) -> None:
        import torch
        from diffusers import FluxPipeline

        self.source = resolve_model_source()
        self.device, self.dtype = pick_device_and_dtype()
        allow_download = _env_flag("ALLOW_DOWNLOAD", default=True)

        if self.source.kind == "hub" and not allow_download:
            raise RuntimeError(
                f"{self.source.model_id} not found in MODEL_PATH or the Runpod model cache, "
                "and ALLOW_DOWNLOAD=0. Set the endpoint's Model field to this repo."
            )

        log.info(
            "Loading %s from %s (%s) on %s/%s",
            self.source.model_id, self.source.location, self.source.kind, self.device, self.dtype,
        )
        if self.device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True

        kwargs: dict[str, Any] = {"dtype": self.dtype}
        if self.source.kind == "hub":
            kwargs["revision"] = self.source.revision
            if _env("HF_TOKEN"):
                kwargs["token"] = _env("HF_TOKEN")
        else:
            kwargs["local_files_only"] = True

        pipe = FluxPipeline.from_pretrained(self.source.location, **kwargs)

        self.cpu_offload = self.device == "cuda" and _env_flag("ENABLE_CPU_OFFLOAD", default=False)
        if self.cpu_offload:
            # Lets FLUX.1-dev fit on a 24 GB GPU at the cost of speed.
            pipe.enable_model_cpu_offload()
        else:
            pipe.to(self.device)
        pipe.set_progress_bar_config(disable=True)
        self.pipe = pipe

    def describe(self) -> dict[str, Any]:
        return {
            "id": self.source.model_id,
            "revision": self.source.revision,
            "source": self.source.kind,
            "device": self.device,
            "dtype": str(self.dtype).removeprefix("torch."),
            "cpu_offload": self.cpu_offload,
        }
