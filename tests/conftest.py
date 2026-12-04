"""A fake Runpod queue API on localhost, shared by the client and UI tests."""

from __future__ import annotations

import base64
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from PIL import Image


def tiny_png_b64(color=(200, 40, 40)) -> str:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def completed(job_id: str, seeds=(42,)) -> dict:
    return {
        "id": job_id, "status": "COMPLETED", "delayTime": 1234, "executionTime": 5678,
        "workerId": "worker-1",
        "output": {
            "images": [{"image": tiny_png_b64(), "seed": s} for s in seeds],
            "mime_type": "image/png",
            "parameters": {"prompt": "x", "width": 8, "height": 8, "num_inference_steps": 2,
                           "guidance_scale": 3.5},
            "model": {"id": "m", "source": "runpod-cache", "device": "cuda", "dtype": "bfloat16",
                      "cpu_offload": False},
            "timings": {"inference_s": 4.321},
        },
    }


class FakeRunpod:
    """Scripted /run, /status/{id} and /cancel/{id}.

    ``script`` is the list of responses /status returns in order for the next
    job: a dict is sent as 200 JSON, an int as an empty error with that code.
    The last entry repeats.
    """

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict, dict | None]] = []  # method, path, headers, body
        self.script: list[dict | int] = []
        self.run_responses: list[dict | int] = []
        self.job_id = "job-abc12345"
        self._status_i = 0
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _reply(self, item):
                if isinstance(item, int):
                    self.send_response(item)
                    self.send_header("Content-Length", "11")
                    self.end_headers()
                    self.wfile.write(b'{"err":"x"}')
                    return
                body = json.dumps(item).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _record(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length)) if length else None
                fake.calls.append((self.command, self.path, dict(self.headers), body))
                return body

            def do_GET(self):
                self._record()
                self._route()

            def do_POST(self):
                self._record()
                self._route()

            def _route(self):
                if self.path == "/run" and self.command == "POST":
                    item = fake.run_responses.pop(0) if fake.run_responses else {
                        "id": fake.job_id, "status": "IN_QUEUE"}
                    self._reply(item)
                elif self.path.startswith("/status/"):
                    i = min(fake._status_i, len(fake.script) - 1)
                    fake._status_i += 1
                    self._reply(fake.script[i])
                elif self.path.startswith("/cancel/") and self.command == "POST":
                    self._reply({"id": self.path.rsplit("/", 1)[1], "status": "CANCELLED"})
                else:
                    self._reply(404)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()

    def paths(self) -> list[str]:
        return [f"{m} {p}" for m, p, _, _ in self.calls]

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def fake_runpod():
    fake = FakeRunpod()
    yield fake
    fake.close()
