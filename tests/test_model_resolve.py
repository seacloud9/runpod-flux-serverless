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
    with pytest.raises(RuntimeError, match="model_index.json"):
        resolve_model_source()
