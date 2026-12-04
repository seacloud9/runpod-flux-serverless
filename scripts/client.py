#!/usr/bin/env python3
"""Send a prompt to the worker and save the returned image(s).

Same flow for both targets: POST /run, then poll /status/{id}.

  Local server (make serve):  python scripts/client.py --local "a red fox in the snow"
  Runpod endpoint:            RUNPOD_API_KEY=... python scripts/client.py --endpoint-id <id> "a red fox"
  Resume an existing job:     RUNPOD_API_KEY=... python scripts/client.py --endpoint-id <id> --job-id <job-id>

Uses only the standard library so it runs anywhere. scripts/ui.py reuses the
functions below.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

API_BASE = "https://api.runpod.ai/v2"
TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT"}
EXTENSIONS = {"image/png": "png", "image/jpeg": "jpg", "image/webp": "webp"}
# Rate limits (429), server errors and Cloudflare edge errors are worth retrying.
TRANSIENT_HTTP = {429, 500, 502, 503, 504, 520, 522, 524}
MAX_CONSECUTIVE_ERRORS = 6
JOB_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
INPUT_FIELDS = ("width", "height", "num_inference_steps", "guidance_scale", "seed",
                "num_images", "max_sequence_length", "output_format", "quality")


class ApiError(Exception):
    """A non-2xx HTTP response from the endpoint."""

    def __init__(self, status: int, url: str, body: str):
        super().__init__(f"HTTP {status} from {url}: {body[:500]}")
        self.status = status
        self.body = body


class JobTimeout(Exception):
    def __init__(self, job_id: str, state: str | None, waited: float):
        super().__init__(f"gave up after {waited:.0f}s; job {job_id} is still {state}")
        self.job_id = job_id
        self.state = state


def endpoint_base(endpoint_id: str) -> str:
    if not JOB_ID_RE.match(endpoint_id):
        raise ValueError(f"not a valid endpoint id: {endpoint_id!r}")
    return f"{API_BASE}/{endpoint_id}"


def local_base(url: str) -> str:
    """Validate a --local base URL: http(s) only, so urlopen never reads file:// or other schemes."""
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise ValueError(f"--local must be an http(s) URL such as http://localhost:8000, not {url!r}")
    return url.rstrip("/")


def request(method: str, url: str, api_key: str | None, body: dict | None = None,
            timeout: float = 60) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Content-Type", "application/json")
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    try:
        # nosec B310: URLs are built from API_BASE or a local_base()-checked http(s) URL.
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # nosec B310
            return json.loads(resp.read())
    except urllib.error.HTTPError as err:
        raise ApiError(err.code, url, err.read().decode(errors="replace")) from None


def is_transient(err: Exception) -> bool:
    if isinstance(err, ApiError):
        return err.status in TRANSIENT_HTTP
    return isinstance(err, (urllib.error.URLError, TimeoutError, ConnectionError))


def submit(base: str, api_key: str | None, job_input: dict, *, retries: int = 3) -> str:
    """POST /run and return the job id.

    Retries only on 429: any other failure may have created the job, and a
    retry could submit it twice.
    """
    for attempt in range(retries + 1):
        try:
            return request("POST", f"{base}/run", api_key, {"input": job_input})["id"]
        except ApiError as err:
            if err.status != 429 or attempt == retries:
                raise
            time.sleep(2 ** attempt)
    raise AssertionError("unreachable")


def get_status(base: str, api_key: str | None, job_id: str, *, local: bool) -> dict:
    # Runpod's API polls status with GET; the SDK's local simulator only accepts
    # POST (and runs the job during that first status call).
    return request("POST" if local else "GET", f"{base}/status/{job_id}", api_key, timeout=120)


def cancel(base: str, api_key: str | None, job_id: str) -> dict:
    return request("POST", f"{base}/cancel/{job_id}", api_key)


def wait_for_job(base: str, api_key: str | None, job_id: str, *, local: bool, timeout: float,
                 poll_interval: float = 2.0,
                 on_state: Callable[[str, float], None] | None = None) -> dict:
    """Poll until the job reaches a terminal state and return the last status."""
    started = time.monotonic()
    last_state = None
    errors = 0
    while True:
        try:
            status = get_status(base, api_key, job_id, local=local)
            errors = 0
        except Exception as err:  # classified just below: transient errors are retried
            errors += 1
            if not is_transient(err) or errors >= MAX_CONSECUTIVE_ERRORS:
                raise
            print(f"  transient error ({err}); retrying", file=sys.stderr)
            time.sleep(min(poll_interval * 2 ** errors, 30))
            continue
        state = status.get("status")
        if state != last_state and on_state:
            on_state(state, time.monotonic() - started)
        last_state = state
        if state in TERMINAL:
            return status
        if time.monotonic() - started > timeout:
            raise JobTimeout(job_id, state, time.monotonic() - started)
        time.sleep(poll_interval)


def save_outputs(status: dict, job_id: str, out_dir: Path) -> tuple[list[Path], Path]:
    """Write each image and a metadata JSON (without image bytes) to out_dir."""
    output = status["output"]
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = EXTENSIONS.get(output.get("mime_type"), "png")
    stamp = time.strftime("%Y%m%d-%H%M%S") + f"-{time.time_ns() % 1_000_000_000:09d}"
    paths = []
    for i, item in enumerate(output["images"]):
        path = out_dir / f"{stamp}-{job_id[:8]}-{i}-seed{item['seed']}.{ext}"
        path.write_bytes(base64.b64decode(item["image"]))
        paths.append(path)

    meta = {k: v for k, v in status.items() if k != "output"}
    meta["output"] = {k: v for k, v in output.items() if k != "images"}
    meta["output"]["seeds"] = [item["seed"] for item in output["images"]]
    meta_path = out_dir / f"{stamp}-{job_id[:8]}.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    return paths, meta_path


def summary_row(status: dict, job_id: str, wall_s: float, meta_path: Path | None) -> dict:
    output = status.get("output") or {}
    return {
        "id": job_id,
        "status": status.get("status"),
        "delayTime": status.get("delayTime"),
        "executionTime": status.get("executionTime"),
        "inference_s": output.get("timings", {}).get("inference_s"),
        "wall_s": round(wall_s, 3),
        "model_source": output.get("model", {}).get("source"),
        "metadata_path": str(meta_path) if meta_path else None,
    }


def run_job(base: str, api_key: str | None, job_input: dict | None, *, local: bool,
            timeout: float, out_dir: Path, job_id: str | None = None,
            poll_interval: float = 2.0) -> dict:
    """Submit (or resume) one job, wait for it, save its images, return a summary row."""
    started = time.monotonic()
    if job_id is None:
        job_id = submit(base, api_key, job_input or {})
        print(f"submitted job {job_id} to {base}")
    else:
        print(f"resuming job {job_id} on {base}")

    def show(state: str, elapsed: float) -> None:
        print(f"  [{elapsed:6.1f}s] {state}")

    status = wait_for_job(base, api_key, job_id, local=local, timeout=timeout,
                          poll_interval=poll_interval, on_state=show)
    state = status.get("status")
    if state != "COMPLETED":
        sys.exit(f"job {job_id} {state}: {json.dumps(status.get('error') or status, indent=2)[:2000]}")

    paths, meta_path = save_outputs(status, job_id, out_dir)
    for path in paths:
        print(f"saved {path}")
    print(f"metadata {meta_path}")
    for key in ("delayTime", "executionTime"):
        if key in status:
            print(f"{key}: {status[key] / 1000:.1f}s")
    return summary_row(status, job_id, time.monotonic() - started, meta_path)


def print_table(rows: list[dict]) -> None:
    def seconds(value):
        return "n/a" if value is None else f"{value / 1000:.3f}"

    print("\nrun         delayTime(s)  executionTime(s)  inference_s  wall_s  model.source")
    for row in rows:
        inference = row["inference_s"]
        inference = "n/a" if inference is None else f"{inference:.3f}"
        print(f"{row['label']:<11} {seconds(row['delayTime']):>12}  "
              f"{seconds(row['executionTime']):>16}  {inference:>11}  "
              f"{row['wall_s']:>6.3f}  {row['model_source'] or 'n/a'}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("prompt", nargs="?", help="text prompt (omit with --job-id)")
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument("--local", nargs="?", const="http://localhost:8000", metavar="URL",
                        help="local API server base URL (default http://localhost:8000)")
    target.add_argument("--endpoint-id", help="Runpod Serverless endpoint id (needs RUNPOD_API_KEY)")
    p.add_argument("--job-id", help="poll an existing job instead of submitting a new one")
    p.add_argument("--width", type=int)
    p.add_argument("--height", type=int)
    p.add_argument("--steps", type=int, dest="num_inference_steps")
    p.add_argument("--guidance", type=float, dest="guidance_scale")
    p.add_argument("--seed", type=int)
    p.add_argument("--num-images", type=int)
    p.add_argument("--max-seq-len", type=int, dest="max_sequence_length")
    p.add_argument("--format", choices=["png", "jpeg", "webp"], dest="output_format")
    p.add_argument("--quality", type=int, help="jpeg/webp quality, 1-100")
    p.add_argument("--out-dir", default="outputs")
    p.add_argument("--timeout", type=float, default=900, help="seconds to wait (cold starts can take minutes)")
    p.add_argument("--poll-interval", type=float, default=2.0, help="seconds between status calls")
    p.add_argument("--repeat", type=int, help="sequential jobs; first labeled cold/first, then warm")
    return p


def main(argv: list[str] | None = None) -> None:
    p = build_parser()
    args = p.parse_args(argv)
    if args.repeat is not None and args.repeat < 1:
        p.error("--repeat must be at least 1")
    if args.timeout <= 0:
        p.error("--timeout must be positive")
    if args.poll_interval <= 0:
        p.error("--poll-interval must be positive")
    if args.job_id:
        if args.repeat is not None:
            p.error("--job-id cannot be combined with --repeat")
        if not JOB_ID_RE.match(args.job_id):
            p.error("--job-id has unexpected characters")
    elif not args.prompt:
        p.error("a prompt is required (or pass --job-id to resume a job)")

    if args.endpoint_id:
        api_key = os.environ.get("RUNPOD_API_KEY")
        if not api_key:
            sys.exit("RUNPOD_API_KEY is not set")
        try:
            base = endpoint_base(args.endpoint_id)
        except ValueError as err:
            p.error(str(err))
        resume_hint = f"python scripts/client.py --endpoint-id {args.endpoint_id}"
    else:
        api_key = None
        try:
            base = local_base(args.local)
        except ValueError as err:
            p.error(str(err))
        resume_hint = f"python scripts/client.py --local {base}"

    job_input = None
    if not args.job_id:
        job_input = {"prompt": args.prompt}
        job_input.update({f: getattr(args, f) for f in INPUT_FIELDS if getattr(args, f) is not None})

    repeat = args.repeat if args.repeat is not None else 1
    rows: list[dict[str, Any]] = []
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / f"bench-{time.strftime('%Y%m%d-%H%M%S')}-{time.time_ns() % 1_000_000_000:09d}.json"
    try:
        for i in range(repeat):
            label = "cold/first" if i == 0 else f"warm {i}"
            if args.repeat is not None:
                print(f"\n{label} ({i + 1}/{repeat})")
            row = run_job(base, api_key, job_input, local=bool(args.local), timeout=args.timeout,
                          out_dir=out_dir, job_id=args.job_id, poll_interval=args.poll_interval)
            rows.append({"run": i + 1, "label": label, **row})
    except JobTimeout as err:
        hint = f"\nresume with: {resume_hint} --job-id {err.job_id}"
        if args.endpoint_id:
            hint += (f"\ncancel with: curl -X POST {base}/cancel/{err.job_id} "
                     '-H "Authorization: Bearer $RUNPOD_API_KEY"')
        sys.exit(f"{err}{hint}")
    except ApiError as err:
        sys.exit(str(err))
    finally:
        if args.repeat is not None:
            summary_path.write_text(json.dumps({"input": job_input, "requested_runs": repeat,
                                                "runs": rows}, indent=2))
            print_table(rows)
            print(f"benchmark {summary_path}")


if __name__ == "__main__":
    main()
