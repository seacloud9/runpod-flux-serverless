"""scripts/ui.py: the local proxy keeps the key server-side, validates before spending a job."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

import ui
from conftest import completed

KEY = "rpa_test_key_never_leaves_the_proxy"


def start_ui(fake, tmp_path, *, local=False):
    target = ui.Target(base=fake.base, api_key=None if local else KEY, local=local, label="test",
                       out_dir=tmp_path / "out", min_side=None)
    server = ThreadingHTTPServer(("127.0.0.1", 0), ui.make_handler(target, 0))
    port = server.server_port
    server.RequestHandlerClass = ui.make_handler(target, port)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    return server, f"http://127.0.0.1:{port}"


@pytest.fixture
def ui_server(fake_runpod, tmp_path):
    server, url = start_ui(fake_runpod, tmp_path)
    yield url
    server.shutdown()
    server.server_close()


def call(url, method="GET", body=None, headers=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    if body is not None:
        req.add_header("Content-Type", "application/json")
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers), err.read()


def test_page_is_served_with_a_strict_csp(ui_server):
    status, headers, body = call(ui_server + "/")
    assert status == 200 and b"FLUX.1-dev" in body
    assert "connect-src 'self'" in headers["Content-Security-Policy"]
    assert headers["X-Content-Type-Options"] == "nosniff"


def test_config_exposes_limits_but_not_the_key(ui_server):
    status, _, body = call(ui_server + "/api/config")
    cfg = json.loads(body)
    assert status == 200 and cfg["target"] == "runpod" and cfg["can_cancel"] is True
    assert cfg["limits"]["fields"]["num_images"]["max"] == 4
    assert KEY not in body.decode()


def test_invalid_input_is_rejected_before_any_job_is_sent(ui_server, fake_runpod):
    status, _, body = call(ui_server + "/api/run", "POST", {"input": {"prompt": "", "width": 100}})
    assert status == 422
    errors = json.loads(body)["errors"]
    assert any("prompt is required" in e for e in errors) and any("width" in e for e in errors)
    assert fake_runpod.calls == []


def test_run_then_status_proxies_with_the_key_and_saves_once(ui_server, fake_runpod, tmp_path):
    fake_runpod.script = [{"status": "IN_QUEUE"}, completed(fake_runpod.job_id)]
    status, _, body = call(ui_server + "/api/run", "POST", {"input": {"prompt": "a fox", "seed": 1}})
    assert (status, json.loads(body)) == (200, {"id": fake_runpod.job_id})
    assert fake_runpod.calls[0][2]["Authorization"] == f"Bearer {KEY}"
    assert fake_runpod.calls[0][3] == {"input": {"prompt": "a fox", "seed": 1}}

    assert json.loads(call(f"{ui_server}/api/status/{fake_runpod.job_id}")[2])["status"] == "IN_QUEUE"
    done = json.loads(call(f"{ui_server}/api/status/{fake_runpod.job_id}")[2])
    assert done["status"] == "COMPLETED" and len(done["saved"]) == 2  # image + metadata
    assert all(Path(p).exists() for p in done["saved"])
    again = json.loads(call(f"{ui_server}/api/status/{fake_runpod.job_id}")[2])
    assert again["saved"] == done["saved"]
    assert len(list((tmp_path / "out").iterdir())) == 2
    assert fake_runpod.paths()[1] == f"GET /status/{fake_runpod.job_id}"


def test_cancel_is_forwarded(ui_server, fake_runpod):
    status, _, body = call(ui_server + "/api/cancel/job-1", "POST", {})
    assert status == 200 and json.loads(body)["status"] == "CANCELLED"
    assert fake_runpod.paths() == ["POST /cancel/job-1"]


def test_upstream_errors_become_502_without_leaking_the_key(ui_server, fake_runpod):
    fake_runpod.run_responses = [401]
    status, _, body = call(ui_server + "/api/run", "POST", {"input": {"prompt": "a fox"}})
    assert status == 502 and json.loads(body)["upstream_status"] == 401
    assert KEY not in body.decode()


@pytest.mark.parametrize("path, method, body, headers, code", [
    ("/api/config", "GET", None, {"Host": "evil.example:80"}, 403),       # DNS rebinding
    ("/api/run", "POST", {"input": {"prompt": "x"}}, {"Origin": "https://evil.example"}, 403),
    ("/api/status/../../secrets", "GET", None, {}, 404),
    ("/api/status/a%2Fb", "GET", None, {}, 404),
    ("/api/anything", "POST", {}, {}, 404),
])
def test_refuses_foreign_and_unknown_requests(ui_server, fake_runpod, path, method, body, headers, code):
    assert call(ui_server + path, method, body, headers)[0] == code
    assert fake_runpod.calls == []


def test_post_must_be_json(ui_server, fake_runpod):
    req = urllib.request.Request(ui_server + "/api/run", data=b"prompt=x", method="POST")
    req.add_header("Content-Type", "application/x-www-form-urlencoded")
    with pytest.raises(urllib.error.HTTPError) as err:
        urllib.request.urlopen(req, timeout=10)
    assert err.value.code == 415
    assert fake_runpod.calls == []


def test_local_target_has_no_cancel_and_polls_with_post(fake_runpod, tmp_path):
    server, url = start_ui(fake_runpod, tmp_path, local=True)
    try:
        assert json.loads(call(url + "/api/config")[2])["can_cancel"] is False
        assert call(url + "/api/cancel/job-1", "POST", {})[0] == 404
        fake_runpod.script = [completed("job-1")]
        assert json.loads(call(url + "/api/status/job-1")[2])["status"] == "COMPLETED"
        assert fake_runpod.paths() == ["POST /status/job-1"]
    finally:
        server.shutdown()
        server.server_close()


def test_skipping_the_check_forwards_invalid_input_unchanged(ui_server, fake_runpod):
    bad = {"prompt": "x", "width": 1000, "steps": 20}  # not a multiple of 16, unknown field
    status, _, body = call(ui_server + "/api/run", "POST", {"input": bad, "check": False})
    assert status == 200 and json.loads(body)["id"] == fake_runpod.job_id
    assert fake_runpod.calls[0][3] == {"input": bad}


def test_cost_guard_applies_even_when_the_check_is_skipped(ui_server, fake_runpod):
    huge = {"prompt": "x", "width": 2048, "height": 2048, "num_images": 4}
    status, _, body = call(ui_server + "/api/run", "POST", {"input": huge, "check": False})
    payload = json.loads(body)
    assert status == 422 and payload["guard"] is True
    assert "not sent even with the check skipped" in payload["errors"][0]
    assert fake_runpod.calls == []


def test_body_must_have_an_input_key(ui_server, fake_runpod):
    assert call(ui_server + "/api/run", "POST", {"prompt": "x"})[0] == 400
    assert fake_runpod.calls == []


@pytest.mark.parametrize("job_input, refused", [
    ({"prompt": "x"}, False),
    ({"num_images": 4}, False),                                   # 4 x 1024x1024 by default
    ({"num_images": 5}, True),                                    # default size x 5
    ({"width": 2048, "height": 2048, "num_images": 2}, True),
    ({"width": "4096", "height": 4096.0, "num_images": True}, False),  # non-ints fail validation instead
    ({"width": -4096, "height": 4096}, True),
    ("not an object", False),
    (None, False),
])
def test_cost_guard(job_input, refused):
    assert bool(ui.cost_guard(job_input)) is refused
