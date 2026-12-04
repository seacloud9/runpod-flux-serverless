"""Weight-location logic: explicit path, Runpod HF cache layout, Hub fallback."""

from pathlib import Path

import pytest

from model import find_cached_snapshot, resolve_model_source

MODEL = "black-forest-labs/FLUX.1-dev"


def make_snapshot(root: Path, commit: str, *, ref: str | None = "main", complete: bool = True) -> Path:
    repo = root / "models--black-forest-labs--FLUX.1-dev"
    snap = repo / "snapshots" / commit
    snap.mkdir(parents=True)
    if complete:
        (snap / "model_index.json").write_text("{}")
    if ref:
        (repo / "refs").mkdir(exist_ok=True)
        (repo / "refs" / ref).write_text(commit + "\n")
    return snap


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ("MODEL_ID", "MODEL_REVISION", "MODEL_PATH", "RUNPOD_HF_CACHE_ROOT"):
        monkeypatch.delenv(name, raising=False)


def test_snapshot_found_via_ref(tmp_path):
    snap = make_snapshot(tmp_path, "abc123")
    assert find_cached_snapshot(MODEL, "main", str(tmp_path)) == snap


def test_snapshot_found_by_commit_hash(tmp_path):
    snap = make_snapshot(tmp_path, "abc123", ref=None)
    make_snapshot(tmp_path, "def456", ref=None)
    assert find_cached_snapshot(MODEL, "abc123", str(tmp_path)) == snap


def test_lone_snapshot_without_ref_is_used(tmp_path):
    snap = make_snapshot(tmp_path, "abc123", ref=None)
    assert find_cached_snapshot(MODEL, "main", str(tmp_path)) == snap


def test_never_guesses_between_several_snapshots(tmp_path):
    make_snapshot(tmp_path, "abc123", ref=None)
    make_snapshot(tmp_path, "def456", ref=None)
    assert find_cached_snapshot(MODEL, "main", str(tmp_path)) is None


def test_incomplete_snapshot_ignored(tmp_path):
    make_snapshot(tmp_path, "abc123", complete=False)
    assert find_cached_snapshot(MODEL, "main", str(tmp_path)) is None


def test_missing_cache_root(tmp_path):
    assert find_cached_snapshot(MODEL, "main", str(tmp_path / "nope")) is None


def test_precedence_path_then_cache_then_hub(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    snap = make_snapshot(cache, "abc123")
    monkeypatch.setenv("RUNPOD_HF_CACHE_ROOT", str(cache))

    src = resolve_model_source()
    assert (src.kind, src.location) == ("runpod-cache", str(snap))

    baked = tmp_path / "baked"
    baked.mkdir()
    (baked / "model_index.json").write_text("{}")
    monkeypatch.setenv("MODEL_PATH", str(baked))
    assert resolve_model_source().kind == "path"

    monkeypatch.delenv("MODEL_PATH")
    monkeypatch.setenv("RUNPOD_HF_CACHE_ROOT", str(tmp_path / "empty"))
    src = resolve_model_source()
    assert (src.kind, src.location, src.revision) == ("hub", MODEL, "main")


def test_empty_model_path_is_treated_as_unset(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", "")
    monkeypatch.setenv("RUNPOD_HF_CACHE_ROOT", str(tmp_path))
    assert resolve_model_source().kind == "hub"


def test_bad_model_path_fails_loudly(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path))
    with pytest.raises(RuntimeError, match=r"model_index\.json"):
        resolve_model_source()


@pytest.mark.parametrize("token", ["", "test-token-value-do-not-log"])
def test_cache_miss_diagnostics(tmp_path, monkeypatch, caplog, token):
    monkeypatch.delenv("RUNPOD_WEBHOOK_GET_JOB", raising=False)
    monkeypatch.setenv("RUNPOD_HF_CACHE_ROOT", str(tmp_path))
    monkeypatch.setenv("HF_TOKEN", token)
    for i in range(25):
        (tmp_path / f"models--other--model{i:02}").mkdir()
    (tmp_path / "unrelated-folder").mkdir()
    (tmp_path / "models--not-a-directory").touch()
    assert resolve_model_source().kind == "hub"
    record = next(r for r in caplog.records if "Runpod cache miss" in r.message)
    assert record.levelname == "WARNING"
    assert "root_exists=True" in record.message
    assert record.message.count("models--other--model") == 20
    assert "unrelated-folder" not in record.message
    assert "models--not-a-directory" not in record.message
    assert f"HF_TOKEN={'set' if token else 'unset'}" in record.message
    assert "test-token-value-do-not-log" not in caplog.text


def test_ref_pointing_at_missing_snapshot_is_a_miss(tmp_path):
    make_snapshot(tmp_path, "abc123")
    (tmp_path / "models--black-forest-labs--FLUX.1-dev" / "refs" / "main").write_text("gone999\n")
    assert find_cached_snapshot(MODEL, "main", str(tmp_path)) is None


def test_pinned_revision_ignores_other_snapshots(tmp_path, monkeypatch):
    make_snapshot(tmp_path, "abc123")  # refs/main -> abc123
    pinned = make_snapshot(tmp_path, "def456", ref=None)
    monkeypatch.setenv("RUNPOD_HF_CACHE_ROOT", str(tmp_path))
    monkeypatch.setenv("MODEL_REVISION", "def456")
    assert resolve_model_source().location == str(pinned)


def test_other_model_id_maps_to_its_own_folder(tmp_path, monkeypatch):
    make_snapshot(tmp_path, "abc123")
    monkeypatch.setenv("RUNPOD_HF_CACHE_ROOT", str(tmp_path))
    monkeypatch.setenv("MODEL_ID", "black-forest-labs/FLUX.1-schnell")
    assert resolve_model_source().kind == "hub"


@pytest.mark.parametrize("value, expected", [
    ("", True), ("1", True), ("true", True), ("YES", True), ("on", True),
    ("0", False), ("false", False), ("no", False), ("off", False), ("  ", True),
])
def test_env_flag_parsing(monkeypatch, value, expected):
    from model import _env_flag

    monkeypatch.setenv("ALLOW_DOWNLOAD", value)
    assert _env_flag("ALLOW_DOWNLOAD", default=True) is expected


def test_dtype_defaults_and_validation(monkeypatch):
    import torch

    from model import pick_device_and_dtype

    monkeypatch.setenv("DEVICE", "cpu")
    monkeypatch.delenv("TORCH_DTYPE", raising=False)
    assert pick_device_and_dtype() == ("cpu", torch.float32)
    monkeypatch.setenv("TORCH_DTYPE", "bfloat16")
    assert pick_device_and_dtype() == ("cpu", torch.bfloat16)
    monkeypatch.setenv("TORCH_DTYPE", "float8")
    with pytest.raises(RuntimeError, match=r"TORCH_DTYPE='float8' is not one of"):
        pick_device_and_dtype()


def test_no_cache_off_runpod_is_not_a_warning(tmp_path, monkeypatch, caplog):
    # Local runs and CI: no Runpod cache and no Runpod worker env, so no warning noise.
    monkeypatch.delenv("RUNPOD_WEBHOOK_GET_JOB", raising=False)
    monkeypatch.setenv("RUNPOD_HF_CACHE_ROOT", str(tmp_path / "absent"))
    caplog.set_level("INFO")
    assert resolve_model_source().kind == "hub"
    assert not [r for r in caplog.records if r.levelname == "WARNING"]
    assert "not running on Runpod" in caplog.text


def test_no_cache_on_runpod_warns(tmp_path, monkeypatch, caplog):
    # On a deployed worker a missing cache root means the endpoint's Model setting is missing.
    monkeypatch.setenv("RUNPOD_WEBHOOK_GET_JOB", "https://api.runpod.ai/v2/example/job-take/$ID")
    monkeypatch.setenv("RUNPOD_HF_CACHE_ROOT", str(tmp_path / "absent"))
    assert resolve_model_source().kind == "hub"
    record = next(r for r in caplog.records if "Runpod cache miss" in r.message)
    assert record.levelname == "WARNING" and "root_exists=False" in record.message
