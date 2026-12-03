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
    p.add_argument("--repeat", type=int, help="sequential jobs; first labeled cold/first, then warm")
    args = p.parse_args()
    if args.repeat is not None and args.repeat < 1:
        p.error("--repeat must be at least 1")
    if args.timeout <= 0:
        p.error("--timeout must be positive")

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

    repeat = args.repeat if args.repeat is not None else 1
    rows = []
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / f"bench-{time.strftime('%Y%m%d-%H%M%S')}-{time.time_ns() % 1_000_000_000:09d}.json"
    try:
        for i in range(repeat):
            label = "cold/first" if i == 0 else f"warm {i}"
            print(f"\n{label} ({i + 1}/{repeat})")
            row = run_job(base, api_key, job_input, local=bool(args.local),
                          timeout=args.timeout, out_dir=out_dir)
            rows.append({"run": i + 1, "label": label, **row})
    finally:
        if args.repeat is not None:
            summary_path.write_text(json.dumps({"input": job_input, "requested_runs": repeat,
                                               "runs": rows}, indent=2))
            print("\nrun         delayTime(s)  executionTime(s)  inference_s  wall_s  model.source")
            for row in rows:
                def seconds(value):
                    return "n/a" if value is None else f"{value / 1000:.3f}"
                inference = row["inference_s"]
                inference = "n/a" if inference is None else f"{inference:.3f}"
                print(f"{row['label']:<11} {seconds(row['delayTime']):>12}  "
                      f"{seconds(row['executionTime']):>16}  {inference:>11}  "
                      f"{row['wall_s']:>6.3f}  {row['model_source'] or 'n/a'}")
            print(f"benchmark {summary_path}")


def run_job(base: str, api_key: str | None, job_input: dict, *,
            local: bool, timeout: float, out_dir: Path) -> dict:
    started = time.monotonic()
    job = request("POST", f"{base}/run", api_key, {"input": job_input})
    job_id = job["id"]
    print(f"submitted job {job_id} to {base}")

    # Runpod's API polls status with GET; the SDK's local simulator only accepts
    # POST (and runs the job during that first status call).
    status_method = "POST" if local else "GET"
    last_status = None
    while True:
        status = request(status_method, f"{base}/status/{job_id}", api_key)
        state = status.get("status")
        if state != last_status:
            print(f"  [{time.monotonic() - started:6.1f}s] {state}")
            last_status = state
        if state in TERMINAL:
            break
        if time.monotonic() - started > timeout:
            sys.exit(f"gave up after {timeout:.0f}s; job {job_id} is still {state}")
        time.sleep(2)

    if state != "COMPLETED":
        sys.exit(f"job {state}: {json.dumps(status.get('error') or status, indent=2)[:2000]}")

    output = status["output"]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = EXTENSIONS.get(output.get("mime_type"), "png")
    stamp = time.strftime("%Y%m%d-%H%M%S") + f"-{time.time_ns() % 1_000_000_000:09d}"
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

    return {
        "id": job_id,
        "status": state,
        "delayTime": status.get("delayTime"),
        "executionTime": status.get("executionTime"),
        "inference_s": output.get("timings", {}).get("inference_s"),
        "wall_s": round(time.monotonic() - started, 3),
        "model_source": output.get("model", {}).get("source"),
        "metadata_path": str(meta_path),
    }


if __name__ == "__main__":
    main()
