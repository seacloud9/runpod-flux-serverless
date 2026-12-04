"""scripts/client.py against a fake Runpod API: submit, poll, retry, save, resume."""

from __future__ import annotations

import json

import pytest

import client
from conftest import completed

FAST = {"timeout": 5, "poll_interval": 0.01}


def test_submit_poll_and_save(fake_runpod, tmp_path):
    fake_runpod.script = [{"status": "IN_QUEUE"}, {"status": "IN_PROGRESS"}, completed(fake_runpod.job_id, (7, 8))]
    row = client.run_job(fake_runpod.base, "secret-key", {"prompt": "x"}, local=False, out_dir=tmp_path, **FAST)

    assert fake_runpod.paths()[0] == "POST /run"
    assert fake_runpod.calls[0][3] == {"input": {"prompt": "x"}}
    assert all(c[2]["Authorization"] == "Bearer secret-key" for c in fake_runpod.calls)
    assert {m for m, p, _, _ in fake_runpod.calls if p.startswith("/status/")} == {"GET"}

    assert row["status"] == "COMPLETED" and row["inference_s"] == 4.321
    assert (row["delayTime"], row["executionTime"], row["model_source"]) == (1234, 5678, "runpod-cache")
    pngs = sorted(tmp_path.glob("*.png"))
    assert [p.name.split("seed")[1] for p in pngs] == ["7.png", "8.png"]
    meta = json.loads((tmp_path / row["metadata_path"].split("/")[-1]).read_text())
    assert meta["output"]["seeds"] == [7, 8]
    assert "images" not in meta["output"]  # no base64 in metadata
    assert "secret-key" not in json.dumps(meta)


def test_local_simulator_polls_with_post(fake_runpod, tmp_path):
    fake_runpod.script = [completed(fake_runpod.job_id)]
    client.run_job(fake_runpod.base, None, {"prompt": "x"}, local=True, out_dir=tmp_path, **FAST)
    assert fake_runpod.paths()[1] == f"POST /status/{fake_runpod.job_id}"
    assert "Authorization" not in fake_runpod.calls[0][2]


def test_transient_status_errors_are_retried(fake_runpod, tmp_path):
    fake_runpod.script = [{"status": "IN_QUEUE"}, 429, 502, 524, completed(fake_runpod.job_id)]
    row = client.run_job(fake_runpod.base, "k", {"prompt": "x"}, local=False, out_dir=tmp_path, **FAST)
    assert row["status"] == "COMPLETED"


def test_persistent_transient_errors_give_up(fake_runpod):
    fake_runpod.script = [503]
    with pytest.raises(client.ApiError) as err:
        client.wait_for_job(fake_runpod.base, "k", "job-1", local=False, **FAST)
    assert err.value.status == 503
    assert len(fake_runpod.calls) == client.MAX_CONSECUTIVE_ERRORS


def test_not_found_is_not_retried(fake_runpod):
    fake_runpod.script = [404]
    with pytest.raises(client.ApiError):
        client.wait_for_job(fake_runpod.base, "k", "expired-job", local=False, **FAST)
    assert len(fake_runpod.calls) == 1


def test_submit_retries_rate_limit_but_not_server_errors(fake_runpod, monkeypatch):
    monkeypatch.setattr(client.time, "sleep", lambda s: None)
    fake_runpod.run_responses = [429, {"id": "job-2"}]
    assert client.submit(fake_runpod.base, "k", {"prompt": "x"}) == "job-2"

    # A 5xx may already have queued the job, so retrying could run it twice.
    fake_runpod.run_responses = [500, {"id": "job-3"}]
    with pytest.raises(client.ApiError):
        client.submit(fake_runpod.base, "k", {"prompt": "x"})


def test_failed_job_exits_with_the_error(fake_runpod, tmp_path):
    fake_runpod.script = [{"id": fake_runpod.job_id, "status": "FAILED",
                           "error": "Invalid input: width must be between 256 and 2048"}]
    with pytest.raises(SystemExit) as exc:
        client.run_job(fake_runpod.base, "k", {"prompt": "x"}, local=False, out_dir=tmp_path, **FAST)
    assert "width must be between 256 and 2048" in str(exc.value.code)
    assert not list(tmp_path.iterdir())


def test_timeout_raises_with_job_id(fake_runpod):
    fake_runpod.script = [{"status": "IN_QUEUE"}]
    with pytest.raises(client.JobTimeout) as err:
        client.wait_for_job(fake_runpod.base, "k", "job-9", local=False, timeout=0.05, poll_interval=0.01)
    assert err.value.job_id == "job-9" and err.value.state == "IN_QUEUE"


def test_cli_resume_by_job_id_does_not_submit(fake_runpod, tmp_path):
    fake_runpod.script = [completed("job-resume")]
    client.main(["--local", fake_runpod.base, "--job-id", "job-resume", "--out-dir", str(tmp_path),
                 "--poll-interval", "0.01"])
    assert fake_runpod.paths() == ["POST /status/job-resume"]
    assert len(list(tmp_path.glob("*.png"))) == 1


def test_cli_timeout_prints_resume_hint(fake_runpod, tmp_path, capsys):
    fake_runpod.script = [{"status": "IN_QUEUE"}]
    with pytest.raises(SystemExit) as exc:
        client.main(["--local", fake_runpod.base, "a fox", "--out-dir", str(tmp_path),
                     "--timeout", "0.05", "--poll-interval", "0.01"])
    assert f"--job-id {fake_runpod.job_id}" in str(exc.value.code)


def test_cli_sends_only_given_fields_and_writes_bench_summary(fake_runpod, tmp_path, capsys):
    fake_runpod.script = [completed(fake_runpod.job_id)]
    client.main(["--local", fake_runpod.base, "a fox", "--seed", "5", "--format", "webp", "--quality", "80",
                 "--repeat", "2", "--out-dir", str(tmp_path), "--poll-interval", "0.01"])
    runs = [c for c in fake_runpod.calls if c[1] == "/run"]
    assert len(runs) == 2
    assert runs[0][3] == {"input": {"prompt": "a fox", "seed": 5, "output_format": "webp", "quality": 80}}
    summary = json.loads(next(tmp_path.glob("bench-*.json")).read_text())
    assert [r["label"] for r in summary["runs"]] == ["cold/first", "warm 1"]
    assert "cold/first" in capsys.readouterr().out


@pytest.mark.parametrize("argv, message", [
    (["--local"], "a prompt is required"),
    (["--local", "--job-id", "x", "--repeat", "2"], "cannot be combined"),
    (["--local", "--job-id", "../etc"], "unexpected characters"),
    (["--local", "p", "--repeat", "0"], "at least 1"),
])
def test_cli_argument_errors(argv, message, capsys):
    with pytest.raises(SystemExit):
        client.main(argv)
    assert message in capsys.readouterr().err


def test_endpoint_id_is_validated():
    assert client.endpoint_base("pxrm4gh7hb49kc") == "https://api.runpod.ai/v2/pxrm4gh7hb49kc"
    with pytest.raises(ValueError):
        client.endpoint_base("abc/../../v1")


@pytest.mark.parametrize("url", ["file:///etc/passwd", "ftp://host/x", "localhost:8000", "http://"])
def test_local_url_must_be_http(url):
    with pytest.raises(ValueError, match="http"):
        client.local_base(url)


def test_cli_rejects_non_http_local_url(capsys):
    with pytest.raises(SystemExit):
        client.main(["--local", "file:///etc", "a fox"])
    assert "must be an http(s) URL" in capsys.readouterr().err
