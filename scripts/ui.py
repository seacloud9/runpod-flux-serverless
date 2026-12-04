#!/usr/bin/env python3
"""Browser UI for the FLUX worker: type a prompt, watch the job, see the image.

  Deployed endpoint:  RUNPOD_API_KEY=... python scripts/ui.py --endpoint-id <id>
  Local server:       python scripts/ui.py --local http://localhost:8000   (after `make serve`)

Serves one page on http://127.0.0.1:7860 and forwards three calls to the target:
/run, /status/{id} and (Runpod only) /cancel/{id}. The API key stays in this
process; the browser never sees it. Requests are checked with the worker's own
schema before submission, so a typo doesn't spend a job. The page can skip that
check to show the worker's own validation; a cost guard still refuses requests
above the pixel budget, because an older deployed worker may not enforce it.
Completed jobs are saved under outputs/ui/ like the CLI client's. Standard
library only.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))  # schema.py has no heavy imports

import client  # noqa: E402
from schema import MAX_TOTAL_PIXELS, GenerationParams, describe_limits, parse_input  # noqa: E402

PAGE = Path(__file__).with_name("ui.html")
MAX_BODY_BYTES = 64 * 1024
STATUS_PATH = re.compile(r"^/api/status/([A-Za-z0-9_-]{1,128})$")
CANCEL_PATH = re.compile(r"^/api/cancel/([A-Za-z0-9_-]{1,128})$")
CSP = ("default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
       "img-src data:; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")


def cost_guard(job_input: Any) -> list[str]:
    """Refuse requests that could hold a GPU for minutes, even with the schema check skipped.

    Only integer sizes matter: anything else fails the worker's validation at once.
    """
    if not isinstance(job_input, dict):
        return []

    def as_int(name: str) -> int:
        value = job_input.get(name)
        ok = isinstance(value, int) and not isinstance(value, bool)
        return value if ok else getattr(GenerationParams, name)

    width, height, count = as_int("width"), as_int("height"), as_int("num_images")
    if abs(width * height) * max(count, 1) > MAX_TOTAL_PIXELS:
        return [f"width x height x num_images is above {MAX_TOTAL_PIXELS} pixels "
                f"({width}x{height}x{count}); not sent even with the check skipped"]
    return []


class Target:
    """Where jobs go, plus what this process remembers about them."""

    def __init__(self, *, base: str, api_key: str | None, local: bool, label: str,
                 out_dir: Path, min_side: int | None):
        self.base = base
        self.api_key = api_key
        self.local = local
        self.label = label
        self.out_dir = out_dir
        self.min_side = min_side
        self.saved: dict[str, list[str]] = {}  # job id -> saved file paths
        self.lock = threading.Lock()

    @property
    def can_cancel(self) -> bool:
        return not self.local  # the SDK's local simulator has no /cancel route

    def config(self) -> dict[str, Any]:
        return {
            "target": "local" if self.local else "runpod",
            "label": self.label,
            "base": self.base,
            "can_cancel": self.can_cancel,
            "limits": describe_limits(min_side=self.min_side),
        }

    def save_once(self, job_id: str, status: dict) -> list[str]:
        with self.lock:
            if job_id not in self.saved:
                paths, meta = client.save_outputs(status, job_id, self.out_dir)
                self.saved[job_id] = [str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p)
                                      for p in [*paths, meta]]
            return self.saved[job_id]


def make_handler(target: Target, port: int) -> type[BaseHTTPRequestHandler]:
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class Handler(BaseHTTPRequestHandler):
        server_version = "flux-ui"
        sys_version = ""

        def log_message(self, fmt: str, *args: Any) -> None:
            # Status polls every second or two would drown the useful lines.
            if not self.path.startswith("/api/status/"):
                sys.stderr.write(f"{self.log_date_time_string()} {fmt % args}\n")

        # --- helpers -------------------------------------------------------
        def _send(self, code: int, body: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            if content_type.startswith("text/html"):
                self.send_header("Content-Security-Policy", CSP)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, payload: Any) -> None:
            self._send(code, json.dumps(payload).encode(), "application/json")

        def _trusted(self) -> bool:
            # Rejects DNS-rebinding (foreign Host) and cross-site requests, so
            # another web page can't spend credit through this local proxy.
            if self.headers.get("Host") not in allowed_hosts:
                self._json(HTTPStatus.FORBIDDEN, {"error": "unexpected Host header"})
                return False
            origin = self.headers.get("Origin")
            if origin and origin.split("://", 1)[-1] not in allowed_hosts:
                self._json(HTTPStatus.FORBIDDEN, {"error": "cross-origin request refused"})
                return False
            return True

        def _upstream(self, call) -> None:
            try:
                self._json(HTTPStatus.OK, call())
            except client.ApiError as err:
                self._json(HTTPStatus.BAD_GATEWAY, {"error": str(err), "upstream_status": err.status})
            except OSError as err:
                self._json(HTTPStatus.BAD_GATEWAY, {"error": f"could not reach {target.base}: {err}"})

        # --- routes --------------------------------------------------------
        def do_GET(self) -> None:
            if not self._trusted():
                return
            if self.path in ("/", "/index.html"):
                self._send(HTTPStatus.OK, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/config":
                self._json(HTTPStatus.OK, target.config())
            elif match := STATUS_PATH.match(self.path):
                self._upstream(lambda: self._status(match.group(1)))
            else:
                self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self) -> None:
            if not self._trusted():
                return
            if self.headers.get_content_type() != "application/json":
                self._json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "send application/json"})
                return
            if self.path == "/api/run":
                body = self._read_body()
                if body is not None:
                    self._run(body)
            elif (match := CANCEL_PATH.match(self.path)) and target.can_cancel:
                self._upstream(lambda: client.cancel(target.base, target.api_key, match.group(1)))
            else:
                self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def _read_body(self) -> Any:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = -1
            if not 0 < length <= MAX_BODY_BYTES:
                self._json(HTTPStatus.BAD_REQUEST, {"error": f"body must be 1-{MAX_BODY_BYTES} bytes"})
                return None
            try:
                return json.loads(self.rfile.read(length))
            except ValueError:
                self._json(HTTPStatus.BAD_REQUEST, {"error": "body is not valid JSON"})
                return None

        def _run(self, body: Any) -> None:
            if not isinstance(body, dict) or "input" not in body:
                self._json(HTTPStatus.BAD_REQUEST, {"error": 'send {"input": {...}}'})
                return
            job_input = body["input"]
            if body.get("check", True) is False:
                errors, guard = cost_guard(job_input), True
            else:
                errors, guard = parse_input(job_input, min_side=target.min_side)[1], False
            if errors:
                self._json(HTTPStatus.UNPROCESSABLE_ENTITY, {"errors": errors, "guard": guard})
                return

            self._upstream(lambda: {"id": client.submit(target.base, target.api_key, job_input)})

        def _status(self, job_id: str) -> dict:
            status = client.get_status(target.base, target.api_key, job_id, local=target.local)
            if status.get("status") == "COMPLETED" and isinstance(status.get("output"), dict):
                try:
                    status["saved"] = target.save_once(job_id, status)
                except (OSError, KeyError, ValueError) as err:
                    status["save_error"] = str(err)
            return status

    return Handler


def build_target(args: argparse.Namespace) -> Target:
    out_dir = Path(args.out_dir)
    if args.endpoint_id:
        api_key = os.environ.get("RUNPOD_API_KEY")
        if not api_key:
            sys.exit("RUNPOD_API_KEY is not set")
        return Target(base=client.endpoint_base(args.endpoint_id), api_key=api_key, local=False,
                      label=f"Runpod endpoint {args.endpoint_id}", out_dir=out_dir / "runpod",
                      min_side=None)
    min_side = os.environ.get("MIN_IMAGE_SIDE", "").strip()
    try:
        base = client.local_base(args.local)
    except ValueError as err:
        sys.exit(str(err))
    return Target(base=base, api_key=None, local=True, label=f"Local server {base}",
                  out_dir=out_dir / "local", min_side=int(min_side) if min_side else None)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument("--local", nargs="?", const="http://localhost:8000", metavar="URL",
                        help="local API server base URL (default http://localhost:8000)")
    target.add_argument("--endpoint-id", help="Runpod Serverless endpoint id (needs RUNPOD_API_KEY)")
    p.add_argument("--port", type=int, default=7860, help="UI port on 127.0.0.1 (default 7860)")
    p.add_argument("--out-dir", default="outputs/ui", help="where completed jobs are saved")
    args = p.parse_args(argv)

    t = build_target(args)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(t, args.port))
    print(f"FLUX UI for {t.label}\n  open http://127.0.0.1:{args.port}\n  images are saved to {t.out_dir}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
