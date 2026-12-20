"""Offline contracts for the optional history encoder and its private model store."""

import hashlib
import json
import math
import sys
import traceback
from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

from app import cli
from app.services import history_encoder as encoder
from app.services import local_models as models


UNIT = [1.0] + [0.0] * (encoder.DIMENSIONS - 1)


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    files = {}
    for name in encoder.FILES:
        content = name.encode()
        (tmp_path / name).write_bytes(content)
        files[name] = (len(content), hashlib.sha256(content).hexdigest())
    monkeypatch.setattr(encoder, "FILES", files)
    return tmp_path


def test_disabled_and_invalid_input_never_load(snapshot, monkeypatch):
    monkeypatch.setattr(encoder, "_load", lambda _: pytest.fail("unexpected load"))
    with pytest.raises(encoder.EncoderUnavailableError):
        encoder.HistoryEncoder().encode(["message"], "passage")
    provider = encoder.HistoryEncoder(snapshot)
    for texts in ([], [" "], ["x"] * 33, ["x" * 8193]):
        with pytest.raises(ValueError):
            provider.encode(texts, "passage")
    with pytest.raises(ValueError):
        provider.encode(["message"], "wrong")
    stopped = Event()
    stopped.set()
    with pytest.raises(CancelledError):
        provider.load(stopped)


@pytest.mark.parametrize("filename", list(encoder.FILES))
def test_rejects_same_size_tampering_before_load(snapshot, monkeypatch, filename):
    monkeypatch.setattr(encoder, "_load", lambda _: pytest.fail("unverified load"))
    (snapshot / filename).write_bytes(b"!" * len(filename))
    with pytest.raises(encoder.EncoderUnavailableError):
        encoder.HistoryEncoder(snapshot).load()


def test_refuses_extra_model_inputs_and_missing_weights(snapshot):
    extra = snapshot / "adapter_config.json"
    extra.write_text("{}")
    with pytest.raises(ValueError, match="Unexpected"):
        encoder.verify_files(snapshot)
    with pytest.raises(encoder.EncoderUnavailableError, match="five pinned inputs"):
        encoder.HistoryEncoder(snapshot).load()
    extra.unlink()
    (snapshot / "model.safetensors").unlink()
    with pytest.raises(ValueError, match="Incomplete"):
        encoder.verify_files(snapshot)


@pytest.mark.parametrize("name", [".cache", ".geist-artifact.json"])
def test_rejects_linked_metadata_before_reading_manifest(snapshot, monkeypatch, name):
    manifest = snapshot / ".geist-artifact.json"
    manifest.write_text("{}")
    (snapshot / ".cache").mkdir()
    # Simulate the link on Windows hosts without symlink privileges.
    original = Path.is_symlink
    monkeypatch.setattr(Path, "is_symlink", lambda path: path.name == name or original(path))
    with pytest.raises(ValueError, match="Unexpected"):
        models.LocalModelManager._verify_snapshot(models.HISTORY_ENCODER, snapshot)
    with pytest.raises(ValueError, match="Unexpected"):
        encoder.verify_files(snapshot)


def test_missing_runtime_spec_reports_unavailable(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(__spec__=None))
    assert not encoder.runtime_available()
    ready, _ = models.local_artifact_runtime_status(models.HISTORY_ENCODER)
    assert not ready


@pytest.mark.parametrize("location", ["root", "cache", "nested", "parent", "partial"])
def test_junctions_are_rejected_before_download_or_removal(tmp_path, monkeypatch, location):
    import stat

    monkeypatch.setenv("GEIST_MODEL_HOME", str(tmp_path))
    store = models.history_encoder_store()
    artifact = models.HISTORY_ENCODER
    root = store._artifact_path(artifact)
    cache = root / ".cache"
    nested = cache / "huggingface"
    nested.mkdir(parents=True)
    partial = store._partial_path(artifact)
    partial.mkdir(parents=True)
    marker = root / "config.json"
    marker.write_bytes(b"untouched")
    junction = {
        "root": root,
        "cache": cache,
        "nested": nested,
        "parent": root.parent,
        "partial": partial,
    }[location]
    original = Path.lstat

    def lstat(path):
        if path == junction:
            # Simulate FILE_ATTRIBUTE_REPARSE_POINT on any test host.
            return SimpleNamespace(st_mode=stat.S_IFDIR, st_file_attributes=0x400)
        return original(path)

    monkeypatch.setattr(Path, "lstat", lstat)
    try:
        if location in {"root", "cache", "nested"}:
            with pytest.raises(encoder.EncoderUnavailableError, match="partial download"):
                encoder.prepare_download(root)
            with pytest.raises(ValueError):
                encoder.verify_files(root)
        if location in {"root", "parent", "partial"}:
            with pytest.raises(ValueError, match="Linked"):
                store.remove_artifact(artifact.id)
        assert marker.read_bytes() == b"untouched"
    finally:
        store.shutdown()


def test_snapshot_metadata_types(snapshot):
    (snapshot / ".cache").write_bytes(b"")
    with pytest.raises(ValueError, match="cache directory"):
        encoder.verify_files(snapshot)
    (snapshot / ".cache").unlink()
    (snapshot / ".geist-artifact.json").mkdir()
    with pytest.raises(ValueError, match="Invalid local encoder file"):
        encoder.verify_files(snapshot)


def test_prefix_batch_order_reuse_and_close(snapshot, monkeypatch):
    loads = []
    batches = []

    def load(directory):
        loads.append(directory)

        def run(texts):
            batches.append(texts)
            return [UNIT] * len(texts)

        return run

    monkeypatch.setattr(encoder, "_load", load)
    provider = encoder.HistoryEncoder(snapshot)
    assert not loads
    assert provider.encode(["alpha"], "query") == [UNIT]
    assert len(provider.encode([str(i) for i in range(9)], "passage")) == 9
    assert loads == [snapshot]
    assert batches == [["query: alpha"], [f"passage: {i}" for i in range(8)], ["passage: 8"]]
    provider.close()
    with pytest.raises(encoder.EncoderUnavailableError):
        provider.encode(["alpha"], "query")


def test_cancel_during_inference_or_while_waiting(snapshot, monkeypatch):
    entered, release, running, waiting = Event(), Event(), Event(), Event()
    calls = []

    def run(texts):
        calls.append(len(texts))
        entered.set()
        assert release.wait(5)
        return [UNIT] * len(texts)

    monkeypatch.setattr(encoder, "_load", lambda _: run)
    provider = encoder.HistoryEncoder(snapshot)
    with ThreadPoolExecutor(2) as pool:
        job = pool.submit(provider.encode, ["one"] * 10, "passage", running)
        try:
            assert entered.wait(5)
            other = pool.submit(provider.encode, ["two"], "query", waiting)
            waiting.set()
            with pytest.raises(CancelledError):
                other.result(timeout=2)
            running.set()
        finally:
            release.set()
        with pytest.raises(CancelledError):
            job.result(timeout=2)
    assert calls == [8]


@pytest.mark.parametrize("result", [[], [[1.0]], [[math.nan] * 384], [[0.0] * 384], [UNIT, UNIT]])
def test_rejects_bad_output(snapshot, monkeypatch, result):
    monkeypatch.setattr(encoder, "_load", lambda _: lambda texts: result)
    with pytest.raises(encoder.EncoderUnavailableError):
        encoder.HistoryEncoder(snapshot).encode(["one"], "query")


def test_failures_do_not_include_input(snapshot, monkeypatch):
    def fail(texts):
        raise RuntimeError(str(texts))

    monkeypatch.setattr(encoder, "_load", lambda _: fail)
    private = "private message"
    with pytest.raises(encoder.EncoderUnavailableError) as caught:
        encoder.HistoryEncoder(snapshot).encode([private], "query")
    assert private not in "".join(traceback.format_exception(caught.value))
    monkeypatch.setattr(encoder, "_load", fail)
    with pytest.raises(encoder.EncoderUnavailableError) as caught:
        encoder.HistoryEncoder(snapshot).load()
    assert str(snapshot) not in "".join(traceback.format_exception(caught.value))


def test_local_only_loader_rejects_token_overflow_before_inference(snapshot, monkeypatch):
    class Tokenizer:
        @staticmethod
        def from_pretrained(directory, **kwargs):
            assert directory == snapshot
            assert kwargs == {"local_files_only": True, "trust_remote_code": False}
            return Tokenizer()

        def __call__(self, texts, **kwargs):
            assert kwargs["truncation"] is False
            return SimpleNamespace(input_ids=SimpleNamespace(shape=(len(texts), 513)))

    class Model:
        @staticmethod
        def from_pretrained(directory, **kwargs):
            assert directory == snapshot
            assert kwargs == {
                "local_files_only": True,
                "trust_remote_code": False,
                "use_safetensors": True,
            }
            return Model()

        def to(self, device):
            assert device == "cpu"
            return self

        def eval(self):
            return self

        def __call__(self, **kwargs):
            pytest.fail("no inference on truncated passages")

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(inference_mode=nullcontext))
    monkeypatch.setitem(
        sys.modules, "transformers", SimpleNamespace(AutoModel=Model, AutoTokenizer=Tokenizer)
    )
    with pytest.raises(encoder.InputTooLongError):
        encoder.HistoryEncoder(snapshot).encode(["long text"], "passage")


@pytest.mark.parametrize("recover", [False, True])
def test_download_digest_does_not_block_inventory(snapshot, monkeypatch, recover):
    monkeypatch.setenv("GEIST_MODEL_HOME", str(snapshot / "home"))
    store = models.history_encoder_store()
    artifact = models.HISTORY_ENCODER
    target = store._artifact_path(artifact)
    target.mkdir(parents=True)
    for name in encoder.FILES:
        (target / name).write_bytes((snapshot / name).read_bytes())
    store._write_directory_manifest(artifact, target)
    if not recover:
        assert store.status(artifact.id)["status"] == "installed"
    entered, release = Event(), Event()
    calls = []
    verify = encoder.verify_files

    def pause(path, cancel=None, *, digests=True):
        if digests:
            calls.append(path)
            entered.set()
            assert release.wait(5)
        verify(path, cancel, digests=digests)

    monkeypatch.setattr(encoder, "verify_files", pause)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            download = pool.submit(store.download_artifact, artifact.id)
            try:
                assert entered.wait(2)
                status = pool.submit(store.status, artifact.id).result(timeout=2)
                assert status["status"] == ("not_installed" if recover else "installed")
                assert len(pool.submit(store.list_artifacts).result(timeout=2)) == 1
                with pytest.raises(RuntimeError, match="verification"):
                    store.remove_artifact(artifact.id)
            finally:
                release.set()
            assert download.result(timeout=2) == target
        assert store.status(artifact.id)["status"] == "installed"
        assert calls == [target]
    finally:
        store.shutdown()


@pytest.mark.parametrize("after_hash", [False, True])
def test_cancel_during_download_verification(snapshot, monkeypatch, after_hash):
    artifact = models.HISTORY_ENCODER
    entered, release = Event(), Event()
    verify = encoder.verify_files

    def download(_artifact, destination, progress):
        for name in encoder.FILES:
            (destination / name).write_bytes((snapshot / name).read_bytes())

    def pause(path, cancel=None, *, digests=True):
        if after_hash:
            verify(path, cancel, digests=digests)
        entered.set()
        assert release.wait(5)
        if not after_hash:
            verify(path, cancel, digests=digests)

    store = models.LocalModelManager(
        snapshot / "store",
        artifacts=(artifact,),
        downloader=download,
        artifact_support=lambda _: True,
    )
    monkeypatch.setattr(encoder, "verify_files", pause)
    try:
        store.request_download(artifact.id)
        try:
            assert entered.wait(3)
            assert store.cancel_download(artifact.id)["status"] == "cancelling"
        finally:
            release.set()
        with pytest.raises(models.ModelDownloadCancelledError):
            store._futures[artifact.id].result(timeout=3)
        assert store.status(artifact.id)["status"] == "cancelled"
        assert not store._artifact_path(artifact).exists()
        assert store._partial_path(artifact).is_dir()
    finally:
        store.shutdown()


def test_cli_partial_download_retry_and_invalid_layout(snapshot, monkeypatch, capsys):
    import huggingface_hub

    home = snapshot / "home"
    monkeypatch.setenv("GEIST_MODEL_HOME", str(home))
    store = models.history_encoder_store()
    partial = store._partial_path(models.HISTORY_ENCODER)
    store.shutdown()
    partial.mkdir(parents=True)
    stray = partial / "private-name"
    stray.write_bytes(b"unknown")
    leftover = partial / "model.safetensors.incomplete"
    leftover.write_bytes(b"partial")
    cache = partial / ".cache"
    cache.mkdir()
    marker = cache / "resume"
    marker.write_bytes(b"keep")

    def fetch(**kwargs):
        assert Path(kwargs["local_dir"]) == partial
        assert marker.read_bytes() == b"keep"
        assert not leftover.exists()
        for name in encoder.FILES:
            (partial / name).write_bytes((snapshot / name).read_bytes())

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fetch)
    assert cli.main(["history-encoder", "download"]) == 1
    error = capsys.readouterr().err
    assert "partial download" in error and str(home) not in error and "private-name" not in error
    assert stray.exists() and leftover.exists()
    stray.unlink()
    assert cli.main(["history-encoder", "download"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "installed"


def test_cli_lifecycle_only_download_fetches(snapshot, tmp_path, monkeypatch, capsys):
    import huggingface_hub

    home = tmp_path / "model-home"
    monkeypatch.setenv("GEIST_MODEL_HOME", str(home))
    monkeypatch.setattr(encoder, "runtime_available", lambda: True)
    monkeypatch.setattr(encoder, "_load", lambda _: lambda texts: [UNIT])
    requests = []

    def fetch(**kwargs):
        requests.append(kwargs)
        for name in encoder.FILES:
            (Path(kwargs["local_dir"]) / name).write_bytes((snapshot / name).read_bytes())

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fetch)

    def invoke(action, expected=0):
        assert cli.main(["history-encoder", action]) == expected
        output = capsys.readouterr().out
        assert str(home) not in output and "Local encoder check" not in output
        return json.loads(output)

    assert invoke("status")["status"] == "not_installed"
    assert invoke("check", 1)["status"] == "not_installed"
    assert not requests and not home.exists()
    assert models.HISTORY_ENCODER not in models.CURATED_LOCAL_ARTIFACTS
    assert invoke("download")["status"] == "installed"
    assert len(requests) == 1
    options = requests[0]
    assert options["repo_id"] == encoder.MODEL_ID and options["revision"] == encoder.REVISION
    assert options["token"] is False and set(options["allow_patterns"]) == set(encoder.FILES)
    assert invoke("check")["dimensions"] == 384
    monkeypatch.setattr(encoder, "runtime_available", lambda: False)
    assert not invoke("check", 1)["runtime_available"]
    monkeypatch.setattr(encoder, "runtime_available", lambda: True)
    weights = next(home.rglob("model.safetensors"))
    weights.write_bytes(b"!" * weights.stat().st_size)
    assert invoke("status")["status"] == "installed"  # Size check only.
    for available, action in ((True, "check"), (False, "check"), (True, "download")):
        monkeypatch.setattr(encoder, "runtime_available", lambda ready=available: ready)
        assert cli.main(["history-encoder", action]) == 1
        error = capsys.readouterr().err
        assert "Invalid encoder files" in error and str(home) not in error
        assert "geist history-encoder remove" in error
    # The failed download must invalidate persisted state even at the original size.
    index = home / "history-encoder" / "index.json"
    saved = json.loads(index.read_text(encoding="utf-8"))["states"][models.HISTORY_ENCODER.id]
    assert saved["status"] == "not_installed" and saved["path"] is None
    assert invoke("status")["status"] == "not_installed"
    weights.write_bytes((snapshot / "model.safetensors").read_bytes())
    assert invoke("status")["status"] == "installed"
    weights.write_bytes(b"short")
    assert invoke("status")["status"] == "not_installed"
    assert invoke("remove")["status"] == "not_installed"
    assert not weights.exists()
    assert len(requests) == 1
    assert list(home.rglob("index.json")) == [index]
    default = models.LocalModelManager()
    try:
        assert default.index_path == home / "index.json"
        assert not default.index_path.exists()
        with pytest.raises(KeyError):
            default.get_artifact(models.HISTORY_ENCODER.id)
    finally:
        default.shutdown()
    assert (snapshot / "model.safetensors").exists()


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        (models.InsufficientStorageError, "Free disk space"),
        (ConnectionError, "connectivity"),
        (ValueError, "Invalid encoder files"),
    ],
)
def test_cli_sanitizes_download_errors(tmp_path, monkeypatch, capsys, failure, message):
    monkeypatch.setenv("GEIST_MODEL_HOME", str(tmp_path))

    def fail(*args):
        raise failure("private server URL")

    monkeypatch.setattr(models.LocalModelManager, "download_artifact", fail)
    assert cli.main(["history-encoder", "download"]) == 1
    output = capsys.readouterr()
    assert not output.out and message in output.err
    assert "private server" not in output.err


@pytest.mark.parametrize("action", ["status", "remove", "check", "download"])
def test_cli_malformed_inventory_does_not_suggest_removing_weights(
    tmp_path, monkeypatch, capsys, action
):
    monkeypatch.setenv("GEIST_MODEL_HOME", str(tmp_path))
    root = tmp_path / "history-encoder"
    root.mkdir()
    index = root / "index.json"
    contents = json.dumps({"states": {models.HISTORY_ENCODER.id: None}})
    index.write_text(contents, encoding="utf-8")
    assert cli.main(["history-encoder", action]) == 1
    output = capsys.readouterr()
    assert not output.out and "inventory" in output.err
    assert str(tmp_path) not in output.err and "remove" not in output.err.lower()
    assert index.read_text(encoding="utf-8") == contents


def test_public_download_does_not_depend_on_artifact_id_or_name(tmp_path, monkeypatch):
    from dataclasses import replace

    import huggingface_hub

    requests = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **kw: requests.append(kw))
    artifact = replace(models.HISTORY_ENCODER, id="alternate-id", display_name="Renamed")
    manager = models.LocalModelManager(tmp_path, artifacts=(artifact,))
    try:
        manager._download_hugging_face_snapshot(artifact, tmp_path, lambda *_: None)
    finally:
        manager.shutdown()
    assert requests[0]["token"] is False
