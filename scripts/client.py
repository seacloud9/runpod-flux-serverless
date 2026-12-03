#!/usr/bin/env python3
"""Send a prompt to the worker and save the returned image(s).

Same flow for both targets: POST /run, then poll /status/{id}.

  Local server (make serve):  python scripts/client.py --local "a red fox in the snow"
  Runpod endpoint:            RUNPOD_API_KEY=... python scripts/client.py --endpoint-id <id> "a red fox"

Uses only the standard library so it runs anywhere.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT"}
EXTENSIONS = {"image/png": "png", "image/jpeg": "jpg", "image/webp": "webp"}


def request(method: str, url: str, api_key: str | None, body: dict | None = None) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Content-Type", "application/json")
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as err:
        sys.exit(f"HTTP {err.code} from {url}: {err.read().decode(errors='replace')[:500]}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("prompt")
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument("--local", nargs="?", const="http://localhost:8000", metavar="URL",
                        help="local API server base URL (default http://localhost:8000)")
    target.add_argument("--endpoint-id", help="Runpod Serverless endpoint id (needs RUNPOD_API_KEY)")
    p.add_argument("--width", type=int)
    p.add_argument("--height", type=int)
    p.add_argument("--steps", type=int, dest="num_inference_steps")
    p.add_argument("--guidance", type=float, dest="guidance_scale")
    p.add_argument("--seed", type=int)
    p.add_argument("--num-images", type=int)
    p.add_argument("--max-seq-len", type=int, dest="max_sequence_length")
    p.add_argument("--format", choices=["png", "jpeg", "webp"], dest="output_format")
    p.add_argument("--out-dir", default="outputs")
    p.add_argument("--timeout", type=float, default=900, help="seconds to wait (cold starts can take minutes)")
    args = p.parse_args()

    if args.endpoint_id:
        api_key = os.environ.get("RUNPOD_API_KEY")
        if not api_key:
            sys.exit("RUNPOD_API_KEY is not set")
        base = f"https://api.runpod.ai/v2/{args.endpoint_id}"
    else:
        api_key = None
        base = args.local.rstrip("/")

    fields = ("width", "height", "num_inference_steps", "guidance_scale", "seed",
              "num_images", "max_sequence_length", "output_format")
    job_input = {"prompt": args.prompt}
    job_input.update({f: getattr(args, f) for f in fields if getattr(args, f) is not None})

    started = time.time()
    job = request("POST", f"{base}/run", api_key, {"input": job_input})
    job_id = job["id"]
    print(f"submitted job {job_id} to {base}")

    # Runpod's API polls status with GET; the SDK's local simulator only accepts
    # POST (and runs the job during that first status call).
    status_method = "POST" if args.local else "GET"
    last_status = None
    while True:
        status = request(status_method, f"{base}/status/{job_id}", api_key)
        state = status.get("status")
        if state != last_status:
            print(f"  [{time.time() - started:6.1f}s] {state}")
            last_status = state
        if state in TERMINAL:
            break
        if time.time() - started > args.timeout:
            sys.exit(f"gave up after {args.timeout:.0f}s; job {job_id} is still {state}")
        time.sleep(2)

    if state != "COMPLETED":
        sys.exit(f"job {state}: {json.dumps(status.get('error') or status, indent=2)[:2000]}")

    output = status["output"]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = EXTENSIONS.get(output.get("mime_type"), "png")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for i, item in enumerate(output["images"]):
        path = out_dir / f"{stamp}-{job_id[:8]}-{i}-seed{item['seed']}.{ext}"
        path.write_bytes(base64.b64decode(item["image"]))
        print(f"saved {path}")

    # Keep the response metadata (minus image bytes) next to the images.
    meta = {k: v for k, v in status.items() if k != "output"}
    meta["output"] = {k: v for k, v in output.items() if k != "images"}
    meta["output"]["seeds"] = [item["seed"] for item in output["images"]]
    meta_path = out_dir / f"{stamp}-{job_id[:8]}.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"metadata {meta_path}")
    for key in ("delayTime", "executionTime"):
        if key in status:
            print(f"{key}: {status[key] / 1000:.1f}s")


if __name__ == "__main__":
    main()
