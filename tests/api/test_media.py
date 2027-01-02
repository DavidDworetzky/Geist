import errno
import io
import json
import os
import struct
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from agents.models.tool_calling import (
    ChatMessage,
    InvocationApproval,
    ModelEvent,
    ModelRequestConfig,
    ModelTurn,
    ToolCall,
    ToolContext,
)
from app.services import media, video_loras
from app.services import media_runtime as native
from app.services.agent_permissions import AgentPermissions
from app.services.chat_orchestrator import ChatOrchestrator
from app.services.tool_registry import build_default_tool_registry


API = "/api/v1/media"


@pytest.fixture()
def client(workspace_client, tmp_path, monkeypatch):
    monkeypatch.setenv("GEIST_DATA_DIR", str(tmp_path))
    native.root().mkdir(exist_ok=True)
    monkeypatch.setattr(native, "has_text_headroom", lambda: False)
    monkeypatch.setattr(native, "ready", lambda model: model in native.MODELS)
    monkeypatch.setattr("app.main.release_idle_text_for_media", lambda: None)
    yield workspace_client
    media.stop()


def wait_for(client, job, status):
    for _ in range(150):
        row = client.get(f"{API}/jobs/{job}").json()
        if row["status"] == status:
            return row
        time.sleep(0.02)
    pytest.fail(str(row))


def fake_render(spec, output, cancel, stage, *, workspace):
    assert workspace == 1
    stage("generating")
    output.mkdir()
    (output / "image.png").write_bytes(b"test image")
    (output / "poster.jpg").write_bytes(b"test poster")


def test_direct_generation_and_ownership(client, monkeypatch):
    monkeypatch.setattr(native, "render", fake_render)
    payload = {"request_id": "media-123", "model": "flux-klein-4b", "prompt": "A lake", "seed": 0}
    job = client.post(API + "/jobs", json=payload)
    assert job.status_code == 202, job.text
    job_id = job.json()["id"]
    assert client.post(API + "/jobs", json=payload).json()["id"] == job_id
    assert client.post(API + "/jobs", json={**payload, "seed": 1}).status_code == 422
    row = wait_for(client, job_id, "succeeded")
    assert row["recipe"]["seed"] == 0
    assert row["recipe"]["prompt"] == "A lake"
    history = client.get(f"/agent/chat_history/{row['chat_id']}/paginated").json()
    assert history["chat_history"][0]["artifacts"][0]["id"] == job_id
    assert "A lake" not in str(history)
    url = f"{API}/jobs/{job_id}"
    partial = client.get(url + "/file/png", headers={"Range": "bytes=2-4"})
    assert partial.status_code == 206 and partial.content == b"st "
    assert client.get(url + "/file/mp4").status_code == 404
    other = media.submit(2, "key", "flux-klein-4b", native.Options(prompt="Other"), None)
    assert client.get(f"{API}/jobs/{other['id']}").status_code == 404
    assert client.delete(f"{API}/jobs/{other['id']}").status_code == 404
    assert len(client.get(API + "/jobs").json()) == 1
    assert client.delete(url).status_code == 204
    assert not media.output(job_id).exists()
    assert client.get(url).status_code == 404


def test_direct_media_respects_local_only_chat(client, monkeypatch):
    monkeypatch.setattr(native, "render", fake_render)
    monkeypatch.setattr(media, "get_workspace_privacy_mode", lambda workspace_id: "local_only")
    payload = {"request_id": "local-only", "model": "flux-klein-4b", "prompt": "A lake"}
    job = client.post(API + "/jobs", json=payload).json()
    wait_for(client, job["id"], "succeeded")
    with media.SessionLocal() as db:
        chat = db.get(media.ChatSession, job["chat_id"])
        assert chat and chat.local_only_taint


def test_submit_recovers_when_a_concurrent_insert_wins(client, monkeypatch):
    from sqlalchemy.orm import Query

    monkeypatch.setattr(native, "render", fake_render)
    body = {"request_id": "duplicate-123", "model": "flux-klein-4b", "prompt": "A lake"}
    job = client.post(API + "/jobs", json=body).json()
    wait_for(client, job["id"], "succeeded")
    original = Query.first
    missed = False

    def miss_initial_lookup(query):
        nonlocal missed
        if not missed and query.column_descriptions[0]["entity"] is media.MediaJob:
            missed = True
            return None
        return original(query)

    monkeypatch.setattr(Query, "first", miss_initial_lookup)
    assert client.post(API + "/jobs", json=body).json()["id"] == job["id"]
    assert missed
    with media.SessionLocal() as db:
        assert db.query(media.ChatSession).count() == 1


def test_chat_and_media_append_both_survive(client, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from app.models.database.chat_session import update_chat_history

    monkeypatch.setattr(media, "start", lambda: None)
    chat_id = update_chat_history("First", "OK", user_id=1).chat_session_id
    ready = threading.Barrier(2)

    def turn():
        ready.wait(timeout=5)
        update_chat_history("Second", "Reply", session_id=chat_id, user_id=1)

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(turn)
        ready.wait(timeout=5)
        media.submit(1, "card", "flux-klein-4b", native.Options(prompt="Lake"), chat_id)
        future.result(timeout=10)
    with media.SessionLocal() as db:
        entries = json.loads(db.get(media.ChatSession, chat_id).chat_history)
        assert sorted(item["user"] for item in entries) == ["Create local image", "First", "Second"]


def test_native_timeout_is_actionable(client, monkeypatch):
    def slow(*args, **kwargs):
        raise TimeoutError("Native worker timed out")

    monkeypatch.setattr(native, "render", slow)
    job = media.submit(1, "slow", "flux-klein-4b", native.Options(prompt="Lake"), None)
    assert "timed out" in wait_for(client, job["id"], "failed")["error"]


def test_busy_stream_has_terminal_event(monkeypatch):
    from app import main

    monkeypatch.setattr(main, "resolve_agent_type", lambda _: next(iter(main._LOCAL_AGENT_TYPES)))
    monkeypatch.setattr(media, "_rendering", True)
    events = list(main.stream_chat_events(main.CompleteTextParams(prompt="hi"), chat_id=77))
    assert [e.event for e in events] == ["error", "done"]
    assert events[0].payload["chat_id"] == 77
    assert events[1].payload == {"run_id": None, "chat_id": 77}


def test_worker_waits_for_process_lock(client, monkeypatch):
    attempts = []

    def claim(lock):
        attempts.append(lock)
        if len(attempts) == 1:
            raise OSError(errno.EACCES, "Busy")
        media._stop.set()

    monkeypatch.setattr(media, "_claim_worker", claim)
    monkeypatch.setattr(media, "_stop", threading.Event())
    monkeypatch.setattr(media._stop, "wait", lambda _: False)
    media._consume()
    assert len(attempts) == 2


def test_recovery_skips_bad_recipe_and_removes_partial(client, monkeypatch):
    monkeypatch.setattr(native, "render", fake_render)
    with monkeypatch.context() as patch:
        patch.setattr(media, "start", lambda: None)
        ids = [
            media.submit(1, key, "flux-klein-4b", native.Options(prompt=key), None)["id"]
            for key in ("bad", "good")
        ]
    with media.SessionLocal() as db:
        row = db.get(media.MediaJob, ids[0])
        assert row
        row.recipe = "{"
        db.commit()
    partial = media.output("a" * 32).with_suffix(".partial")
    partial.mkdir(parents=True)
    media.start()
    assert wait_for(client, ids[0], "failed")["recipe"] is None
    wait_for(client, ids[1], "succeeded")
    assert not partial.exists()


def test_cancel_and_limits(client, monkeypatch):
    def render(spec, output, cancel, stage, *, workspace):
        stage("generating")
        assert cancel.wait(4)
        native.check(cancel)

    monkeypatch.setattr(native, "render", render)
    body = {
        "request_id": "video-123",
        "model": "wan-1.3b",
        "prompt": "A boat",
        "seconds": 3,
        "guidance": 4,
        "flow_shift": 5,
    }
    for bad in (
        {"seconds": 2},
        {"path": "x"},
        {"size": "999x999"},
        {"steps": 100},
        {"prompt": " "},
        {"prompt": "a boat <lora:example:0.5>"},
        {"negative_prompt": "<lora:example:1>"},
    ):
        assert client.post(API + "/jobs", json={**body, **bad}).status_code == 422
    with media.text_turn(True):
        job = client.post(API + "/jobs", json=body).json()
        row = wait_for(client, job["id"], "waiting_for_device")
        assert row["recipe"]["guidance"] == 4 and row["recipe"]["flow_shift"] == 5
    wait_for(client, job["id"], "generating")
    assert client.post(f"{API}/jobs/{job['id']}/cancel").json()["status"] == "cancelled"
    assert not media.output(job["id"]).exists()
    monkeypatch.setitem(media._cancel, job["id"], threading.Event())
    with pytest.raises(ValueError, match="pending work"):
        media.remove("wan-1.3b")


def test_model_defaults_and_tool_turn(client, monkeypatch):
    monkeypatch.setattr(native, "render", fake_render)
    old = client.get("/api/v1/user-settings/").json()
    registry = build_default_tool_registry()
    context = ToolContext(workspace_id=1, chat_id=None, run_id="check")
    assert not registry.definitions_for_intent(context, "image_generation")
    updated = client.put(
        "/api/v1/user-settings/", json={"image_model": "flux-klein-4b", "video_model": "wan-1.3b"}
    ).json()
    assert updated["default_local_model"] == old["default_local_model"]
    assert [d.name for d in registry.definitions_for_intent(context, "video_generation")] == [
        "video.generate_local"
    ]
    call = ToolCall.create("image.generate_local", {"prompt": "A lake"})
    assert registry.execute(call, context).status == "awaiting_approval"
    assert client.get(API + "/jobs").json() == []

    class Backend:
        supports_native_tool_calling = True
        turns = 0

        def stream_model_turn(self, messages, tools, config):
            self.turns += 1
            yield ModelEvent.turn_complete(ModelTurn(tool_calls=[call]))

    backend = Backend()
    orchestrator = ChatOrchestrator(
        registry, permissions_loader=lambda _: AgentPermissions(mode="auto_approve")
    )
    events = list(
        orchestrator.stream(
            backend=backend,
            prompt="Draw a lake",
            workspace_id=1,
            chat_id=None,
            config=ModelRequestConfig(),
            system_prompt=None,
            memory_enabled=False,
        )
    )
    assert backend.turns == 1
    assert events[-1].event == "done"
    assert len(client.get(API + "/jobs").json()) == 1
    registry.shutdown()


def test_tool_presets_are_model_specific_and_overrides_are_ephemeral(client, monkeypatch):
    monkeypatch.setattr(native, "render", fake_render)
    client.put(
        "/api/v1/user-settings/", json={"image_model": "flux-klein-4b", "video_model": "wan-1.3b"}
    )
    registry = build_default_tool_registry()
    context = ToolContext(
        workspace_id=1, chat_id=None, run_id="custom", permission_mode="auto_approve"
    )
    profiles = {p["id"]: p["defaults"] for p in client.get(API + "/models").json()}
    image = registry.get("image.generate_local", context).parameters_schema()["properties"]
    video = registry.get("video.generate_local", context).parameters_schema()["properties"]
    assert "seconds" not in image and "negative_prompt" not in image
    assert video["seconds"]["default"] == 5
    assert video["steps"]["default"] == profiles["wan-1.3b"]["steps"]
    assert (
        registry.execute(
            ToolCall.create("image.generate_local", {"prompt": "boat", "seconds": 3}), context
        ).error
        == "invalid_arguments"
    )
    result = registry.execute(
        ToolCall.create(
            "video.generate_local",
            {"prompt": "boat", "seconds": 3, "seed": 42, "steps": 22, "flow_shift": 4.5},
        ),
        context,
    )
    assert result.succeeded
    job = client.get(f"{API}/jobs/{result.artifacts[0].id}").json()
    assert job["recipe"]["seconds"] == 3 and job["recipe"]["steps"] == 22
    assert job["recipe"]["seed"] == 42 and job["recipe"]["flow_shift"] == 4.5
    assert job["recipe"]["negative_prompt"] == profiles["wan-1.3b"]["negative_prompt"]
    assert job["recipe"]["guidance"] == profiles["wan-1.3b"]["guidance"]
    assert profiles == {p["id"]: p["defaults"] for p in client.get(API + "/models").json()}
    registry.shutdown()


@pytest.mark.parametrize("shared", [True, False])
def test_resident_text_can_continue_only_with_headroom(monkeypatch, shared):
    evictions = []
    monkeypatch.setattr(native, "has_text_headroom", lambda: shared)
    monkeypatch.setattr("app.main.release_idle_text_for_media", lambda: evictions.append(1))
    with media.reserve_device(threading.Event()):
        assert media.rendering()
        with media.text_turn(False):
            pass
        if shared:
            with media.text_turn(True):
                assert not evictions
        else:
            assert evictions
            with pytest.raises(RuntimeError), media.text_turn(True):
                pass
    with media.text_turn(True):
        assert not media.rendering()


@pytest.mark.parametrize(
    ("system", "devices", "expected"),
    [
        ("windows", b"CUDA0\tNVIDIA GeForce\nCPU\tIntel", "cuda0"),
        ("linux", b"Vulkan0\tIntel\nVulkan1\tNVIDIA RTX", "vulkan1"),
        ("darwin", b"Metal\tApple M3", "metal"),
        ("darwin", b"MTL0\tApple M2 Max\nBLAS\tAccelerate\nCPU\tApple M2 Max", "mtl0"),
        ("darwin", b"BLAS\tAccelerate\nCPU\tApple M2 Max", None),
        ("linux", b"MTL0\tApple M2 Max", None),
        ("linux", b"CPU\tIntel", None),
    ],
)
def test_device_selection(tmp_path, monkeypatch, system, devices, expected):
    monkeypatch.setattr(native, "SYSTEM", system)
    monkeypatch.setattr(
        native.subprocess,
        "run",
        lambda *a, **kw: native.subprocess.CompletedProcess([], 0, devices),
    )
    if expected:
        assert native.device(tmp_path) == expected
    else:
        with pytest.raises(native.DeviceUnavailableError):
            native.device(tmp_path)


@pytest.mark.parametrize("model", ["flux-klein-4b", "wan-1.3b"])
def test_curated_native_command(tmp_path, monkeypatch, model):
    commands = []
    runtime_dirs = []
    spec = native.recipe(model, native.Options(prompt="A private prompt", seed=0), 11)

    def record(folder, args, cancel, timeout, *, runtime_dir=None):
        commands.append(args)
        runtime_dirs.append(runtime_dir)
        assert runtime_dir is not None and runtime_dir != folder
        if args[0] == "sd-cli":
            assert (folder / "prompt.txt").read_text() == spec["prompt"]
            assert not (runtime_dir / "prompt.txt").exists()
            if model == "wan-1.3b":
                assert (folder / "negative.txt").read_text() == spec["negative_prompt"]
                for frame in range(81):
                    (folder / f"frame_{frame:03}.png").touch()
            else:
                (folder / "image.png").touch()

    monkeypatch.setattr(native, "root", lambda: tmp_path)
    monkeypatch.setattr(native.shutil, "disk_usage", lambda _: SimpleNamespace(free=10**10))
    monkeypatch.setattr(native, "unpack", lambda *_: None)
    monkeypatch.setattr(native, "device", lambda _: "cuda0")
    monkeypatch.setattr(native, "verify", lambda *_: None)
    monkeypatch.setattr(native, "execute", record)
    native.render(spec, tmp_path / "result", threading.Event(), lambda _: None)
    args = commands[0]
    assert spec["prompt"] not in args and args[args.index("--seed") + 1] == "0"
    assert args[args.index("--backend") + 1] == "cuda0"
    if model == "wan-1.3b":
        assert args[args.index("--sampling-method") + 1] == "dpm++2m"
        assert args[args.index("--scheduler") + 1] == "simple"
        assert args[args.index("--steps") + 1] == "28"
        assert args[args.index("--video-frames") + 1] == "81"
        assert "--vae-tiling" not in args
        assert "libx264" in commands[1] and "libvpx-vp9" in commands[1]
    else:
        assert args[args.index("--sampling-method") + 1] == "euler"
        assert args[args.index("--steps") + 1] == "4"
        assert "--video-frames" not in args


LORAS = API + "/loras/wan-1.3b"


def adapter_bytes(block=0, width=1536):
    header = {}
    n = 0
    for label, shape in (("A", [1, width]), ("B", [width, 1])):
        header[f"transformer.blocks.{block}.attn1.to_q.lora_{label}.weight"] = {
            "dtype": "F16",
            "shape": shape,
            "data_offsets": [n, n + width * 2],
        }
        n += width * 2
    encoded = json.dumps(header).encode()
    return struct.pack("<Q", len(encoded)) + encoded + bytes(n)


def add_adapter(client, block=0):
    result = client.post(
        LORAS,
        files={"file": ("example.safetensors", adapter_bytes(block))},
        data={"name": f"Private style {block}"},
    )
    assert result.status_code == 201, result.text
    return result.json()["entries"][-1]["id"]


_RECORD = b"(2 / 2) LoRA tensors have been applied, lora_file_path = /private/adapter0.safetensors"


def test_adapter_space_checked_before_copy(client, monkeypatch):
    payload = adapter_bytes()
    free = len(payload) - 1
    checked = []

    def usage(folder):
        checked.append(folder)
        return SimpleNamespace(free=free)

    monkeypatch.setattr(video_loras.shutil, "disk_usage", usage)
    with monkeypatch.context() as patch:

        def unexpected_copy(*args, **kwargs):
            pytest.fail("Should reject before creating the temporary library copy")

        patch.setattr(video_loras.tempfile, "TemporaryDirectory", unexpected_copy)
        response = client.post(
            LORAS, files={"file": ("adapter.safetensors", payload)}, data={"name": "Sample"}
        )
    assert response.status_code == 507
    assert "disk space" in response.json()["detail"]
    assert checked == [video_loras.directory(1, video_loras.MODEL)]
    assert client.get(LORAS).json()["entries"] == []
    free = len(payload)
    add_adapter(client)


def test_adapter_capture_after_verbose_output_and_split_records():
    report = native._AdapterReport({"adapter0.safetensors"})
    for _ in range(80):
        report.feed(b"(progress)" * 6554)
        assert len(report.fragment) <= native._MAX_RECORD
    for byte in _RECORD:
        report.feed(bytes([byte]))
    report.verify()
    assert report.counts == {"adapter0.safetensors": (2, 2)}
    assert not report.fragment


@pytest.mark.parametrize("outcome", ["success", "cancel", "timeout"])
def test_inherited_output_handle_cannot_stall_worker(tmp_path, monkeypatch, outcome):
    (tmp_path / "adapter0.safetensors").touch()
    read_fd, write_fd = os.pipe()
    reader = os.fdopen(read_fd, "rb")
    cancel = threading.Event()
    process = SimpleNamespace(stdout=reader, returncode=0 if outcome == "success" else None)

    @contextmanager
    def launch(*args, **kwargs):
        with reader:
            if outcome == "cancel":
                cancel.set()
            yield process

    process.poll = lambda: process.returncode
    process.kill = lambda: setattr(process, "returncode", -1)
    process.wait = process.poll
    monkeypatch.setattr(native.subprocess, "Popen", launch)
    # Keep a real writer open after the direct child has exited.
    with os.fdopen(write_fd, "wb", buffering=0) as writer:
        writer.write(_RECORD)
        timer = threading.Timer(6, writer.close)
        timer.start()
        try:
            args = ["sd-cli", "--lora-model-dir"]
            if outcome == "success":
                native.execute(tmp_path, args, cancel, 60)
            else:
                with pytest.raises(InterruptedError if outcome == "cancel" else TimeoutError):
                    native.execute(tmp_path, args, cancel, -1 if outcome == "timeout" else 60)
                assert process.returncode == -1
            assert reader.closed and not writer.closed
        finally:
            timer.cancel()


@pytest.mark.parametrize(
    ("error", "status", "message"),
    [
        (PermissionError("locked"), 409, "permissions"),
        (OSError(errno.EBUSY, "busy"), 409, "permissions"),
        (OSError(errno.ENOSPC, "full"), 507, "disk space"),
        (OSError(errno.EIO, "unknown"), 500, "local storage"),
    ],
)
def test_adapter_storage_errors(client, monkeypatch, error, status, message):
    def fail_import(*args):
        raise error

    monkeypatch.setattr(video_loras, "import_file", fail_import)
    response = client.post(
        LORAS, files={"file": ("adapter.safetensors", b"test")}, data={"name": "Sample"}
    )
    monkeypatch.setattr(video_loras, "set_defaults", fail_import)
    monkeypatch.setattr(media, "remove_lora", fail_import)
    for result in (
        response,
        client.put(LORAS, json={"loras": []}),
        client.delete(LORAS + "/" + "a" * 64),
    ):
        assert result.status_code == status
        assert message in result.json()["detail"]


@pytest.mark.asyncio
@pytest.mark.parametrize("declared", [None, 16, 9999999])
async def test_adapter_request_limit_before_multipart_spooling(client, monkeypatch, declared):
    from contextlib import AsyncExitStack

    from fastapi import HTTPException
    from starlette import formparsers
    from starlette.requests import Request

    from app.api.v1.endpoints.media import _AdapterUploadRoute

    def _iter_routes(routes):
        for candidate in routes:
            nested = getattr(candidate, "original_router", None)
            if nested is not None:
                yield from _iter_routes(nested.routes)
            else:
                yield candidate

    monkeypatch.setattr(video_loras, "MAX_FILE", 4096)
    route = next(r for r in _iter_routes(client.app.routes) if isinstance(r, _AdapterUploadRoute))
    headers = [(b"content-type", b"multipart/form-data; boundary=test")]
    if declared is not None:
        headers.append((b"content-length", str(declared).encode()))
    spool = formparsers.SpooledTemporaryFile(max_size=1)
    monkeypatch.setattr(formparsers, "SpooledTemporaryFile", lambda **kw: spool)
    chunks = [
        b'--test\r\nContent-Disposition: form-data; name="file"; filename="a.safetensors"\r\n\r\nstart',
        b"x" * 70000,
        b"never read",
    ]

    async def receive():
        return {"type": "http.request", "body": chunks.pop(0), "more_body": True}

    try:
        async with AsyncExitStack() as stack:
            scope = {
                "type": "http",
                "method": "POST",
                "headers": headers,
                "app": client.app,
                "fastapi_middleware_astack": stack,
            }
            with pytest.raises(HTTPException) as exc:
                await route.get_route_handler()(Request(scope, receive))
        assert exc.value.status_code == 413
        if declared == 9999999:
            assert len(chunks) == 3
        else:
            assert chunks == [b"never read"]
            assert spool.closed
    finally:
        spool.close()


def test_adapter_import_limit(client, monkeypatch):
    from fastapi import HTTPException, UploadFile

    from app.api.v1.endpoints.media import import_adapter

    assert client.post(LORAS, data={"name": "not a file"}).status_code == 415
    monkeypatch.setattr(video_loras, "MAX_FILE", 2)
    for size in (None, 4):
        upload = UploadFile(filename="sample.safetensors", file=io.BytesIO(b"0123"), size=size)
        with pytest.raises(HTTPException) as error:
            import_adapter(video_loras.MODEL, upload, "sample", SimpleNamespace(workspace_id=1))
        assert error.value.status_code == 413


def test_failed_library_save(tmp_path, monkeypatch):
    def fail_sync(fd):
        raise OSError("sync failed")

    path = tmp_path / "library.json"
    path.write_bytes(b"original")
    monkeypatch.setattr(os, "fsync", fail_sync)
    with pytest.raises(OSError, match="sync failed"):
        video_loras.save(tmp_path, video_loras.Library())
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == b"original"


def test_library_sync_order(tmp_path, monkeypatch):
    import stat

    syncs = []
    real_sync = os.fsync

    def track(fd):
        is_dir = stat.S_ISDIR(os.fstat(fd).st_mode)
        syncs.append(is_dir)
        if is_dir:
            assert (tmp_path / "library.json").exists()
        real_sync(fd)

    monkeypatch.setattr(os, "fsync", track)
    video_loras.save(tmp_path, video_loras.Library())
    assert syncs == ([False, True] if os.name == "posix" else [False])
    assert list(tmp_path.iterdir()) == [tmp_path / "library.json"]


def test_native_adapter_report(caplog):
    record = b"(2 / 2) LoRA tensors have been applied, lora_file_path = /private/adapter"
    files = {"adapter0.safetensors", "adapter1.safetensors"}
    line = record + b"0.safetensors\r" + record + b"1.safetensors"
    report = native._AdapterReport(files)
    report.feed(line)
    report.verify()
    report = native._AdapterReport(files)
    report.feed(line.replace(b"(2 / 2)", b"(1 / 2)"))
    with pytest.raises(RuntimeError, match="every LoRA"):
        report.verify()
    assert native.VERSION in caplog.text and "(1, 2)" in caplog.text
    assert "private" not in caplog.text


def test_unknown_adapter_model(client):
    path = API + "/loras/unknown"
    assert client.get(path).status_code == 404
    assert (
        client.post(path, files={"file": ("bad.safetensors", b"")}, data={"name": "x"}).status_code
        == 404
    )
    assert client.put(path, json={"loras": []}).status_code == 404
    assert client.delete(path + "/" + "a" * 64).status_code == 404


def test_adapter_import_and_validation(client, tmp_path):
    for bad in (b"invalid", adapter_bytes(30), adapter_bytes(width=5120), adapter_bytes()[:-1]):
        assert (
            client.post(
                LORAS, files={"file": ("bad.safetensors", bad)}, data={"name": "bad"}
            ).status_code
            == 422
        )
    assert (
        client.post(
            LORAS, files={"file": ("other.pt", adapter_bytes())}, data={"name": "unsafe"}
        ).status_code
        == 422
    )
    assert (
        client.post(
            LORAS, files={"file": ("ok.safetensors", adapter_bytes())}, data={"name": "../bad"}
        ).status_code
        == 422
    )
    first = add_adapter(client)
    duplicate = client.post(
        LORAS, files={"file": ("other.safetensors", adapter_bytes())}, data={"name": "another name"}
    )
    assert duplicate.status_code == 422
    assert "different name" in duplicate.json()["detail"]
    original = video_loras.directory(1, video_loras.MODEL) / (first + ".safetensors")
    with original.open("rb") as active:
        assert add_adapter(client) == first
        assert original.stat().st_ino == os.fstat(active.fileno()).st_ino
    assert client.delete(LORAS + "/" + "b" * 64).status_code == 404
    assert len(client.get(LORAS).json()["entries"]) == 1
    assert not video_loras.library(2).entries
    selected = {"id": first, "weight": 0.7}
    for bad_stack in (
        [selected, selected],
        [{**selected, "weight": 0}],
        [{**selected, "weight": 3}],
        [{"id": "../bad"}],
        [{"id": "a" * 64}],
    ):
        assert client.put(LORAS, json={"loras": bad_stack}).status_code == 422
    stack = video_loras.Stack(loras=[selected])
    tag = video_loras.stage(1, video_loras.MODEL, stack, tmp_path, threading.Event())
    assert tag == "<lora:adapter0.safetensors:0.70000000>"
    assert b"self_attn.q.lora_down.weight" in (tmp_path / "adapter0.safetensors").read_bytes()
    source = video_loras.directory(1, video_loras.MODEL) / (first + ".safetensors")
    source.write_bytes(adapter_bytes()[:-1] + b"x")
    retry = tmp_path / "retry"
    retry.mkdir()
    with pytest.raises(ValueError, match="changed"):
        video_loras.stage(1, video_loras.MODEL, stack, retry, threading.Event())


def test_unreadable_library_isolated_from_chat_and_gallery(client, monkeypatch):
    identifier = add_adapter(client)
    client.put(LORAS, json={"loras": [{"id": identifier}]})
    client.put("/api/v1/user-settings/", json={"video_model": video_loras.MODEL})
    monkeypatch.setattr(native, "render", fake_render)
    job = media.submit(
        1, "good", video_loras.MODEL, native.Options(prompt="Lake"), None, local_operator=True
    )
    wait_for(client, job["id"], "succeeded")
    path = video_loras.directory(1, video_loras.MODEL) / "library.json"
    saved = path.read_bytes()
    path.write_bytes(b"{")
    assert client.get(LORAS).status_code == 503
    assert client.put(LORAS, json={"loras": []}).status_code == 503
    assert client.delete(LORAS + "/" + identifier).status_code == 503
    assert (
        client.post(
            LORAS, files={"file": ("sample.safetensors", adapter_bytes())}, data={"name": "Sample"}
        ).status_code
        == 503
    )
    assert path.read_bytes() == b"{"
    assert client.get(API + "/jobs/" + job["id"]).json()["lora_names"][identifier] == "Missing LoRA"
    context = ToolContext(
        workspace_id=1,
        chat_id=None,
        run_id="broken",
        permission_mode="auto_approve",
        local_operator=True,
        local_video_library=True,
    )
    registry = build_default_tool_registry()
    try:
        name = "video.generate_local"
        assert registry.definitions_for_context(context)
        orchestrator = ChatOrchestrator(registry)
        invalid = orchestrator._new_invocation(
            ToolCall.create(name, {"prompt": "Lake", "loras": [{"id": identifier, "weight": 4}]}),
            context,
        )
        assert registry.execute(invalid, context).error == "invalid_arguments"
        pending = orchestrator._new_invocation(ToolCall.create(name, {"prompt": "Lake"}), context)
        assert orchestrator._build_tool_preview(pending, context) is None
        off = orchestrator._new_invocation(
            ToolCall.create(name, {"prompt": "Lake", "loras": []}), context
        )
        assert registry.execute(off, context).succeeded
        path.write_bytes(saved)
        assert registry.execute(pending, context).error == "tool_unavailable"
    finally:
        registry.shutdown()


def test_locked_adapter_delete_preserves_library_for_retry(client, monkeypatch):
    identifier = add_adapter(client)
    stack = {"loras": [{"id": identifier, "weight": 0.5}]}
    before = client.put(LORAS, json=stack).json()
    path = video_loras.directory(1, video_loras.MODEL) / (identifier + ".safetensors")
    original = Path.unlink

    def locked(file, *args, **kwargs):
        if file == path:
            raise PermissionError("locked")
        return original(file, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", locked)
        result = client.delete(LORAS + "/" + identifier)
        assert result.status_code == 409
        assert client.get(LORAS).json() == before
        assert path.exists()
    assert client.delete(LORAS + "/" + identifier).status_code == 200
    assert not path.exists()


def test_corrupt_pending_recipe_prevents_deletion(client, monkeypatch):
    identifier = add_adapter(client)
    monkeypatch.setattr(media, "start", lambda: None)
    job = media.submit(1, "pending", video_loras.MODEL, native.Options(prompt="Lake"), None)
    with media.SessionLocal() as db:
        db.get(media.MediaJob, job["id"]).recipe = "null"
        db.commit()
    result = client.delete(LORAS + "/" + identifier)
    assert result.status_code == 409
    assert "pending recipe" in result.json()["detail"]
    assert client.get(LORAS).json()["entries"]


def test_remote_operator_cannot_inherit_private_stack(client, monkeypatch):
    from app.security.operator import OperatorCapability, OperatorPrincipal, get_operator_principal

    identifier = add_adapter(client)
    stack = [{"id": identifier, "weight": 0.75}]
    client.put(LORAS, json={"loras": stack})
    monkeypatch.setattr(native, "render", fake_render)
    body = {"model": video_loras.MODEL, "request_id": "remote-video-1", "prompt": "Lake"}
    principal = OperatorPrincipal(
        "remote",
        "remote",
        1,
        False,
        frozenset({OperatorCapability.WORKSPACE_READ, OperatorCapability.WORKSPACE_WRITE}),
    )
    with monkeypatch.context() as patch:
        patch.setitem(client.app.dependency_overrides, get_operator_principal, lambda: principal)
        assert client.post(API + "/jobs", json={**body, "loras": stack}).status_code == 403
        response = client.post(API + "/jobs", json=body)
        assert response.status_code == 202
        assert (
            client.post(API + "/jobs", json={**body, "loras": []}).json()["id"]
            == response.json()["id"]
        )
    job = wait_for(client, response.json()["id"], "succeeded")
    assert not job["recipe"].get("loras")
    assert client.get(LORAS).json()["defaults"]["loras"] == stack
    assert client.post(API + "/jobs", json=body).status_code == 422


def test_gallery_list_scrubs_private_stacks_for_remote_operators(client, monkeypatch):
    from app.security.operator import OperatorCapability, OperatorPrincipal, get_operator_principal

    identifier = add_adapter(client)
    stack = [{"id": identifier, "weight": 0.5}]
    monkeypatch.setattr(native, "render", fake_render)
    body = {"model": video_loras.MODEL, "request_id": "gallery-video-1", "prompt": "Lake"}
    job = client.post(API + "/jobs", json={**body, "loras": stack}).json()
    wait_for(client, job["id"], "succeeded")
    [local] = client.get(API + "/jobs").json()
    assert local["recipe"]["loras"] == stack
    assert local["lora_names"] == {identifier: "Private style 0"}
    principal = OperatorPrincipal(
        "remote", "remote", 1, False, frozenset({OperatorCapability.WORKSPACE_READ})
    )
    with monkeypatch.context() as patch:
        patch.setitem(client.app.dependency_overrides, get_operator_principal, lambda: principal)
        [remote] = client.get(API + "/jobs").json()
        detail = client.get(API + "/jobs/" + job["id"]).json()
    for row in (remote, detail):
        assert row["private_loras"] is True
        assert "loras" not in row["recipe"] and "lora_names" not in row
        assert identifier not in json.dumps(row)


def test_lora_render_stages_adapters_beside_cached_runtime(tmp_path, monkeypatch):
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    adapter = {"id": "a" * 64, "weight": 0.5}
    spec = native.recipe(
        video_loras.MODEL,
        native.WanOptions(prompt="A private prompt", seed=0, loras=[adapter]),
        11,
    )
    staged: list[tuple[int, Path]] = []
    launched = []

    def stage(workspace, model, stack, folder, cancel):
        staged.append((workspace, folder))
        (folder / "adapter0.safetensors").write_bytes(b"adapter")
        return "<lora:adapter0.safetensors:0.50000000>"

    def record(folder, args, cancel, timeout, *, runtime_dir=None):
        launched.append(args[0])
        assert runtime_dir == runtime
        if args[0] == "sd-cli":
            assert args[args.index("--lora-model-dir") + 1] == "."
            assert (folder / "adapter0.safetensors").is_file()
            assert not list(runtime.glob("adapter*"))
            prompt = (folder / "prompt.txt").read_text()
            assert prompt == spec["prompt"] + " <lora:adapter0.safetensors:0.50000000>"
            for frame in range(81):
                (folder / f"frame_{frame:03}.png").touch()

    monkeypatch.setattr(native, "root", lambda: tmp_path)
    monkeypatch.setattr(native.shutil, "disk_usage", lambda _: SimpleNamespace(free=10**10))
    monkeypatch.setattr(native, "ensure_runtime", lambda cancel: runtime)
    monkeypatch.setattr(native, "ensure_verified", lambda *_: None)
    monkeypatch.setattr(native, "device", lambda folder: "cuda0")
    monkeypatch.setattr(native, "execute", record)
    monkeypatch.setattr(video_loras, "stage", stage)
    with pytest.raises(ValueError, match="workspace"):
        native.render(spec, tmp_path / "missing", threading.Event(), lambda _: None)
    native.render(spec, tmp_path / "out", threading.Event(), lambda _: None, workspace=7)
    assert [workspace for workspace, _ in staged] == [7]
    assert staged[0][1] != runtime and not staged[0][1].exists()
    assert launched == ["sd-cli", "ffmpeg", "ffmpeg"]


def test_default_stack_and_direct_overrides(client, monkeypatch):
    first, second = add_adapter(client), add_adapter(client, 1)
    stack = [{"id": first, "weight": 0.6}, {"id": second, "weight": -0.3}]
    assert client.put(LORAS, json={"loras": stack}).status_code == 200
    body = {"model": video_loras.MODEL, "request_id": "my-video-1", "prompt": "Lake"}
    monkeypatch.setattr(native, "render", fake_render)
    with media.text_turn(True):
        queued = client.post(API + "/jobs", json=body).json()
        assert "recipe" not in queued and "private_loras" not in queued
        assert first not in json.dumps(media.card(queued).to_dict())
        assert client.delete(LORAS + "/" + first).status_code == 409
    job = wait_for(client, queued["id"], "succeeded")
    assert job["recipe"]["loras"] == stack
    assert job["lora_names"][first] == "Private style 0"
    with media.SessionLocal() as db:
        remote = media.public(db.get(media.MediaJob, queued["id"]), detail=True, local=False)
        assert remote["private_loras"] is True
        assert "lora_names" not in remote
        assert "loras" not in remote["recipe"]
        assert remote["recipe"]["prompt"] == "Lake"
    disabled = client.post(
        API + "/jobs", json={**body, "loras": [], "request_id": "my-video-2"}
    ).json()
    assert not wait_for(client, disabled["id"], "succeeded")["recipe"].get("loras")
    assert client.get(LORAS).json()["defaults"]["loras"] == stack
    assert client.delete(LORAS + "/" + first).json()["defaults"]["loras"] == stack[1:]
    assert (
        client.post(
            API + "/jobs", json={**body, "loras": stack, "request_id": "my-video-3"}
        ).status_code
        == 422
    )
    assert add_adapter(client) == first


@pytest.mark.parametrize("local_operator", [True, False])
def test_preview_locality_is_bound_to_request_and_not_persisted(
    client, monkeypatch, local_operator
):
    from starlette.requests import Request

    from app.main import CompleteTextParams, authorize_requested_workspace_root
    from app.security.operator import OperatorPrincipal

    principal = OperatorPrincipal("test", "test", 1, local_operator, frozenset())
    request = Request({"type": "http", "headers": [], "state": {"operator_principal": principal}})
    params = CompleteTextParams.model_validate({"prompt": "Lake", "_local_operator": True})
    assert not params._local_operator
    authorize_requested_workspace_root(params, request)
    assert params._local_operator is local_operator
    identifier = add_adapter(client)
    client.put(LORAS, json={"loras": [{"id": identifier, "weight": 0.8}]})
    client.put("/api/v1/user-settings/", json={"video_model": video_loras.MODEL})
    monkeypatch.setattr(native, "render", fake_render)

    class Backend:
        supports_native_tool_calling = True

        def stream_model_turn(self, messages, tools, config):
            call = ToolCall.create("video.generate_local", {"prompt": "Lake"})
            yield ModelEvent.turn_complete(ModelTurn(tool_calls=[call]))

    registry = build_default_tool_registry()
    orchestrator = ChatOrchestrator(
        registry, permissions_loader=lambda _: AgentPermissions(mode="auto_approve")
    )
    try:
        events = list(
            orchestrator.stream(
                backend=Backend(),
                prompt="Lake",
                workspace_id=1,
                chat_id=None,
                config=ModelRequestConfig(),
                system_prompt=None,
                memory_enabled=False,
                local_operator=params._local_operator,
            )
        )
        previews = [e.payload.preview for e in events if e.event == "tool_call"]
        assert previews and ("Private style" in str(previews)) is local_operator
        assert events[-1].event == "done"
        with media.SessionLocal() as db:
            history = db.query(media.ChatSession).one().chat_history
            recipe = json.loads(db.query(media.MediaJob).one().recipe)
            assert bool(recipe.get("loras")) is local_operator
            assert identifier not in history and "Private style" not in history
            assert "video.generate_local" in history
            assert '"loras"' not in history
    finally:
        registry.shutdown()


@pytest.mark.parametrize("weight", [1, -1, 2, -2])
def test_whole_number_lora_strengths(weight):
    payload = {"loras": [{"id": "a" * 64, "weight": weight}]}
    assert video_loras.Stack.model_validate_json(json.dumps(payload)).loras[0].weight == weight
    assert video_loras.Stack.model_validate(payload).loras[0].weight == weight


def test_nonstreaming_invalid_video_stacks_skip_approval(client, monkeypatch):
    identifier = add_adapter(client)
    client.put("/api/v1/user-settings/", json={"video_model": video_loras.MODEL})
    stacks = [
        [{"id": "f" * 64}],
        [{"id": identifier, "weight": 0}],
        [{"id": identifier}, {"id": identifier}],
    ]

    class Backend:
        supports_native_tool_calling = True
        turns = 0

        def stream_model_turn(self, messages, tools, config):
            self.turns += 1
            if self.turns == 1:
                call = ToolCall.create("video.generate_local", {"prompt": "Lake", "seconds": 4})
                yield ModelEvent.turn_complete(ModelTurn(tool_calls=[call]))
            elif self.turns <= len(stacks) + 1:
                tool = next(t for t in tools if t.name == "video.generate_local")
                assert "loras" in tool.parameters_schema()["properties"]
                call = ToolCall.create(
                    tool.name, {"prompt": "Lake", "loras": stacks[self.turns - 2]}
                )
                yield ModelEvent.turn_complete(ModelTurn(tool_calls=[call]))
            else:
                yield ModelEvent.turn_complete(ModelTurn(text="Check the stack."))

    monkeypatch.setattr("agents.local_agent.LocalAgent", Backend)
    registry = build_default_tool_registry()
    orchestrator = ChatOrchestrator(
        registry, permissions_loader=lambda _: AgentPermissions(mode="require_approval")
    )
    try:
        completion = orchestrator.complete(
            backend=Backend(),
            prompt="Generate a video",
            workspace_id=1,
            chat_id=None,
            config=ModelRequestConfig(),
            system_prompt=None,
            memory_enabled=False,
            local_operator=True,
        )
        assert [t.error for t in completion.tool_calls] == ["invalid_arguments"] * 4
        assert "seconds" in completion.tool_calls[0].result_summary
        assert "LoRA" not in completion.tool_calls[0].result_summary
        assert "LoRA" in completion.tool_calls[1].result_summary
        assert all(not t.requires_approval for t in completion.tool_calls)
        assert client.get(API + "/jobs").json() == []
    finally:
        registry.shutdown()


def test_lora_tool_visibility_freeze_and_history(client, monkeypatch):
    first, second = add_adapter(client), add_adapter(client, 1)
    stack = [{"id": first, "weight": 0.5}]
    client.put(LORAS, json={"loras": stack})
    client.put("/api/v1/user-settings/", json={"video_model": video_loras.MODEL})
    monkeypatch.setattr(native, "render", fake_render)
    registry = build_default_tool_registry()
    orchestrator = ChatOrchestrator(registry)
    name = "video.generate_local"

    def context(run, local=False):
        return ToolContext(
            workspace_id=1,
            chat_id=None,
            run_id=run,
            permission_mode="auto_approve",
            local_operator=True,
            local_video_library=local,
        )

    online, local = context("net"), context("device", True)
    missing = context("absent")
    raw = ToolCall.create(name, {"prompt": "Lake"})
    missing.invocation_approval = InvocationApproval(raw)
    result = registry.execute(raw, missing)
    assert result.error == "approval_stale" and "fresh preview" in result.content
    missing.video_stacks[raw.id] = None
    result = registry.execute(raw, missing)
    assert result.error == "tool_unavailable"
    assert '{"disable_loras": true}' in result.content and '"loras":' not in result.content
    local.video_stacks[raw.id] = None
    result = registry.execute(raw, local)
    assert result.error == "tool_unavailable"
    assert '{"loras": []}' in result.content and "disable_loras" not in result.content
    remote_schema = registry.get(name, online)
    assert "loras" not in remote_schema.parameters_schema()["properties"]
    assert "disable_loras" in remote_schema.parameters_schema()["properties"]
    assert (
        first not in remote_schema.description and "Private style" not in remote_schema.description
    )
    assert (
        first in registry.get(name, local).description
        and "Private style" in registry.get(name, local).description
    )
    call = orchestrator._new_invocation(ToolCall.create(name, {"prompt": "Lake"}), online)
    assert orchestrator._build_tool_preview(call, online)["loras"] == [
        {"name": "Private style 0", "weight": 0.5}
    ]
    online.local_operator = False
    assert orchestrator._build_tool_preview(call, online) is None
    online.local_operator = True
    assert first not in json.dumps(call.to_dict())
    provider_call = orchestrator._without_local_adapters(
        [ChatMessage(role="assistant", tool_calls=[call])]
    )[0].tool_calls[0]
    assert set(provider_call.to_dict()) == {"id", "name", "arguments"}
    assert "Private style" not in json.dumps(provider_call.to_openai())
    assert first not in json.dumps(provider_call.to_openai())
    client.put(LORAS, json={"loras": []})

    def run(call, ctx):
        result = registry.execute(call, ctx)
        assert result.succeeded and first not in result.content
        return wait_for(client, result.artifacts[0].id, "succeeded")["recipe"].get("loras", [])

    assert run(call, online) == stack
    client.put(LORAS, json={"loras": stack})
    assert (
        run(ToolCall.create(name, {"prompt": "Lake", "disable_loras": True}), context("off")) == []
    )
    custom = [{"id": second, "weight": 1.5}]
    override = ToolCall.create(name, {"prompt": "Lake", "loras": custom})
    assert registry.execute(override, online).error == "invalid_arguments"
    assert run(override, local) == custom
    assert client.get(LORAS).json()["defaults"]["loras"] == stack
    message = ChatMessage(role="assistant", tool_calls=[override])
    assert second not in json.dumps(orchestrator._without_local_adapters([message])[0].to_dict())
    assert "loras" in override.arguments

    remote = context("remote")
    remote.local_operator = False
    rejected = orchestrator._new_invocation(override, remote)
    assert rejected.id in remote.video_argument_errors
    assert registry.execute(rejected, remote).error == "invalid_arguments"

    # A pre-approved stack may disappear before the registry dispatches it.
    stale = context("stale")
    pending = orchestrator._new_invocation(raw, stale)
    stale.invocation_approval = InvocationApproval(pending)
    def queued():
        return [(job["id"], job["status"]) for job in client.get(API + "/jobs").json()]

    before = queued()
    assert client.delete(LORAS + "/" + first).status_code == 200
    result = registry.execute(pending, stale)
    assert result.error == "approval_stale" and "fresh preview" in result.content
    assert first not in result.content
    assert queued() == before
    registry.shutdown()


def test_component_verification_and_cancel(tmp_path):
    path = tmp_path / "model"
    path.write_bytes(b"wrong")
    stop = threading.Event()
    with pytest.raises(ValueError):
        native.verify(path, "flux", stop)
    stop.set()
    with pytest.raises(InterruptedError):
        native.verify(path, "flux", stop)


def test_gallery_list_includes_recipe(client, monkeypatch):
    monkeypatch.setattr(native, "render", fake_render)
    payload = {"request_id": "gallery-123", "model": "flux-klein-4b", "prompt": "Harbor", "seed": 7}
    job_id = client.post(API + "/jobs", json=payload).json()["id"]
    wait_for(client, job_id, "succeeded")
    rows = client.get(API + "/jobs").json()
    assert len(rows) == 1
    assert rows[0]["id"] == job_id
    assert rows[0]["recipe"]["prompt"] == "Harbor"
    assert rows[0]["recipe"]["seed"] == 7


def test_delete_job_blocks_cancelling_worker_and_restores_on_commit_failure(client, monkeypatch):
    from sqlalchemy.orm import Session as SqlAlchemySession

    monkeypatch.setattr(native, "render", fake_render)
    job = client.post(
        API + "/jobs",
        json={"request_id": "delete-safe-1", "model": "flux-klein-4b", "prompt": "Cove"},
    ).json()
    job_id = job["id"]
    wait_for(client, job_id, "succeeded")

    monkeypatch.setitem(media._cancel, job_id, threading.Event())
    assert client.delete(f"{API}/jobs/{job_id}").status_code == 409
    assert (media.output(job_id) / "image.png").is_file()
    monkeypatch.delitem(media._cancel, job_id)

    original_commit = SqlAlchemySession.commit
    failed_once = False

    def fail_commit(session):
        nonlocal failed_once
        if not failed_once:
            failed_once = True
            raise RuntimeError("Simulated commit failure")
        return original_commit(session)

    monkeypatch.setattr(SqlAlchemySession, "commit", fail_commit)
    with pytest.raises(RuntimeError, match="Simulated commit failure"):
        media.delete_job(1, job_id)
    assert failed_once
    assert (media.output(job_id) / "image.png").is_file()
    assert client.get(f"{API}/jobs/{job_id}").status_code == 200

    assert client.delete(f"{API}/jobs/{job_id}").status_code == 204
    assert not media.output(job_id).exists()
    assert not media.output(job_id).with_suffix(".deleting").exists()


def test_delete_media_job_maps_service_errors(client, monkeypatch):
    monkeypatch.setattr(native, "render", fake_render)
    job = client.post(
        API + "/jobs",
        json={"request_id": "delete-errors-1", "model": "flux-klein-4b", "prompt": "Dune"},
    ).json()
    job_id = job["id"]
    wait_for(client, job_id, "succeeded")

    missing = client.delete(f"{API}/jobs/{'0' * 32}")
    assert missing.status_code == 404
    assert missing.json()["detail"] == "Media not found"

    monkeypatch.setitem(media._cancel, job_id, threading.Event())
    busy = client.delete(f"{API}/jobs/{job_id}")
    assert busy.status_code == 409
    assert busy.json()["detail"] == "Cancel generation first"
    monkeypatch.delitem(media._cancel, job_id)

    asset_dir = media.output(job_id)
    original_rename = Path.rename

    def locked_rename(self: Path, target: Path):
        if self == asset_dir:
            raise PermissionError(errno.EACCES, "locked", str(asset_dir))
        return original_rename(self, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", locked_rename)
        locked = client.delete(f"{API}/jobs/{job_id}")
    assert locked.status_code == 409
    assert locked.json()["detail"] == "Close playback and retry deletion"
    assert str(asset_dir) not in locked.json()["detail"]
    assert (asset_dir / "image.png").is_file()

    def raw_os_error(workspace_id: int, target_job_id: str) -> None:
        raise OSError(errno.EBUSY, "Device or resource busy", "/private/asset/path")

    with monkeypatch.context() as patch:
        patch.setattr(media, "delete_job", raw_os_error)
        raw_locked = client.delete(f"{API}/jobs/{job_id}")
    assert raw_locked.status_code == 409
    assert raw_locked.json()["detail"] == "Close playback and retry deletion"
    assert "/private/asset/path" not in raw_locked.json()["detail"]


def test_recover_reconciles_pending_deleting_directories(client, monkeypatch):
    monkeypatch.setattr(native, "render", fake_render)
    job = client.post(
        API + "/jobs",
        json={"request_id": "recover-del-1", "model": "flux-klein-4b", "prompt": "Pine"},
    ).json()
    job_id = job["id"]
    wait_for(client, job_id, "succeeded")
    media.stop()

    asset_dir = media.output(job_id)
    pending_existing = asset_dir.with_suffix(".deleting")
    asset_dir.rename(pending_existing)

    orphan_deleting = media.output("b" * 32).with_suffix(".deleting")
    orphan_deleting.mkdir(parents=True)
    (orphan_deleting / "image.png").write_bytes(b"orphan")

    media._recover()
    assert (asset_dir / "image.png").is_file()
    assert not pending_existing.exists()
    assert not orphan_deleting.exists()


def test_unpack_handles_duplicate_filenames_across_runtime_archives(tmp_path, monkeypatch):
    import hashlib
    import zipfile

    downloads = tmp_path / "downloads"
    downloads.mkdir()

    def build_zip(members: dict[str, bytes]) -> tuple[bytes, str]:
        archive_path = tmp_path / f"tmp-{len(members)}-{next(iter(members)).replace('/', '_')}.zip"
        with zipfile.ZipFile(archive_path, "w") as zf:
            for member_name, data in members.items():
                zf.writestr(member_name, data)
        raw = archive_path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        (downloads / digest).write_bytes(raw)
        return raw, digest

    raw_main, digest_main = build_zip(
        {
            "bin/sd-cli": b"sd-binary",
            "bin/shared.so.1": b"same-lib",
            "bin/override.so.1": b"v1",
        }
    )
    raw_extra, digest_extra = build_zip(
        {
            "lib/shared.so.1": b"same-lib",
            "lib/override.so.1": b"v2",
        }
    )
    raw_ffmpeg, digest_ffmpeg = build_zip({"imageio_ffmpeg/binaries/ffmpeg-linux64": b"ffmpeg-bin"})

    monkeypatch.setattr(native, "root", lambda: tmp_path)
    monkeypatch.setattr(native, "EXE", "")
    monkeypatch.setattr(native, "RUNTIME", ("rt_main", "rt_extra", "rt_ffmpeg"))
    monkeypatch.setattr(
        native,
        "PINS",
        {
            "rt_main": ("https://example/main.zip", len(raw_main), digest_main),
            "rt_extra": ("https://example/extra.zip", len(raw_extra), digest_extra),
            "rt_ffmpeg": ("https://example/ffmpeg.whl", len(raw_ffmpeg), digest_ffmpeg),
        },
    )

    out_dir = tmp_path / "unpacked"
    out_dir.mkdir()
    native.unpack(out_dir, threading.Event())
    assert (out_dir / "sd-cli").read_bytes() == b"sd-binary"
    assert (out_dir / "ffmpeg").read_bytes() == b"ffmpeg-bin"
    assert (out_dir / "shared.so.1").read_bytes() == b"same-lib"
    assert (out_dir / "override.so.1").read_bytes() == b"v2"


def test_render_reuses_cached_runtime_and_verified_weights(tmp_path, monkeypatch):
    import hashlib
    import os
    import zipfile

    downloads = tmp_path / "downloads"
    downloads.mkdir()

    def write_pin(payload: bytes) -> tuple[str, int, str]:
        digest = hashlib.sha256(payload).hexdigest()
        (downloads / digest).write_bytes(payload)
        return ("https://example/file", len(payload), digest)

    def make_zip(members: dict[str, bytes]) -> bytes:
        zip_path = tmp_path / f"zip-{hash(tuple(members))}.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            for member_name, data in members.items():
                zf.writestr(member_name, data)
        return zip_path.read_bytes()

    pins = {
        "rt_sd": write_pin(make_zip({"sd-cli": b"sd-binary"})),
        "rt_ffmpeg": write_pin(make_zip({"imageio_ffmpeg/binaries/ffmpeg-linux": b"ffmpeg-bin"})),
        "flux": write_pin(b"flux-weights"),
        "flux_vae": write_pin(b"vae-weights"),
        "qwen": write_pin(b"qwen-weights"),
    }
    monkeypatch.setattr(native, "root", lambda: tmp_path)
    monkeypatch.setattr(native, "EXE", "")
    monkeypatch.setattr(native, "RUNTIME", ("rt_sd", "rt_ffmpeg"))
    monkeypatch.setattr(native, "PINS", pins)
    monkeypatch.setattr(native, "device", lambda _: "vulkan0")
    monkeypatch.setattr(native.shutil, "disk_usage", lambda _: SimpleNamespace(free=10**10))

    unpack_calls = 0
    verify_calls: list[str] = []
    real_unpack = native.unpack
    real_verify = native.verify

    def counted_unpack(folder, cancel):
        nonlocal unpack_calls
        unpack_calls += 1
        return real_unpack(folder, cancel)

    def counted_verify(path, key, cancel):
        verify_calls.append(key)
        return real_verify(path, key, cancel)

    def fake_exec(work_dir, args, cancel, timeout, *, runtime_dir=None):
        assert runtime_dir is not None and (runtime_dir / "sd-cli").is_file()
        if args[0] == "sd-cli":
            (work_dir / "image.png").write_bytes(b"png")

    monkeypatch.setattr(native, "unpack", counted_unpack)
    monkeypatch.setattr(native, "verify", counted_verify)
    monkeypatch.setattr(native, "execute", fake_exec)

    spec = native.recipe("flux-klein-4b", native.Options(prompt="Fjord", seed=1), 1)
    native.render(spec, tmp_path / "out-1", threading.Event(), lambda _: None)
    assert unpack_calls == 1
    assert sorted(verify_calls) == ["flux", "flux_vae", "qwen", "rt_ffmpeg", "rt_sd"]

    verify_calls.clear()
    native.render(spec, tmp_path / "out-2", threading.Event(), lambda _: None)
    assert unpack_calls == 1
    assert verify_calls == []

    # Mutating a weight file must invalidate the signature cache and fail verification.
    weight_path = native.component("flux")
    prev_stat = weight_path.stat()
    weight_path.write_bytes(b"corrupt-flux")
    os.utime(weight_path, ns=(prev_stat.st_atime_ns, prev_stat.st_mtime_ns + 1_000_000))
    with pytest.raises(ValueError, match="verification failed"):
        native.render(spec, tmp_path / "out-3", threading.Event(), lambda _: None)
    assert "flux" in verify_calls


def test_ensure_runtime_preserves_in_use_sibling_until_released(tmp_path, monkeypatch):
    import hashlib
    import zipfile

    downloads = tmp_path / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)

    def write_pin(content: bytes) -> tuple[str, int, str]:
        digest = hashlib.sha256(content).hexdigest()
        (downloads / digest).write_bytes(content)
        return ("https://example/" + digest, len(content), digest)

    def make_zip(members: dict[str, bytes]) -> bytes:
        zip_path = tmp_path / f"zip-{hash(tuple(members))}.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            for member_name, data in members.items():
                zf.writestr(member_name, data)
        return zip_path.read_bytes()

    pins = {
        "rt_sd": write_pin(make_zip({"sd-cli": b"sd-binary-v1"})),
        "rt_ffmpeg": write_pin(make_zip({"imageio_ffmpeg/binaries/ffmpeg-linux": b"ffmpeg-v1"})),
        "flux": write_pin(b"flux-weights"),
        "flux_vae": write_pin(b"vae-weights"),
        "qwen": write_pin(b"qwen-weights"),
    }
    monkeypatch.setattr(native, "root", lambda: tmp_path)
    monkeypatch.setattr(native, "EXE", "")
    monkeypatch.setattr(native, "RUNTIME", ("rt_sd", "rt_ffmpeg"))
    monkeypatch.setattr(native, "PINS", pins)
    monkeypatch.setattr(native, "device", lambda _: "vulkan0")
    monkeypatch.setattr(native.shutil, "disk_usage", lambda _: SimpleNamespace(free=10**10))

    seen: dict[str, Path] = {}

    def fake_exec(work_dir, args, cancel, timeout, *, runtime_dir=None):
        assert runtime_dir is not None
        if args[0] == "sd-cli":
            seen["v1"] = runtime_dir
            # Simulate a concurrent runtime version update while this render is in flight.
            monkeypatch.setattr(native, "VERSION", native.VERSION + "-next")
            seen["v2"] = native.ensure_runtime(cancel)
            assert seen["v2"] != seen["v1"]
            assert seen["v1"].is_dir() and (seen["v1"] / "sd-cli").is_file()
            assert seen["v2"].is_dir() and (seen["v2"] / "sd-cli").is_file()
            (work_dir / "image.png").write_bytes(b"png")

    monkeypatch.setattr(native, "execute", fake_exec)

    spec = native.recipe("flux-klein-4b", native.Options(prompt="Fjord", seed=1), 1)
    native.render(spec, tmp_path / "out", threading.Event(), lambda _: None)
    assert "v1" in seen and "v2" in seen
    # Once the in-flight render releases v1, deferred cleanup removes the superseded directory.
    assert not seen["v1"].exists()
    assert seen["v2"].is_dir()


def test_download_resets_oversized_and_corrupt_part_in_same_attempt(tmp_path, monkeypatch):
    import contextlib
    import hashlib

    payload = b"0123456789abcdef"
    digest = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(native, "root", lambda: tmp_path)
    monkeypatch.setattr(native, "PINS", {"sample": ("https://example/sample", len(payload), digest)})

    seen_headers: list[dict[str, str]] = []

    class FakeResponse:
        status_code = 200
        headers: dict[str, str] = {}

        def raise_for_status(self) -> None:
            return None

        def iter_bytes(self, _chunk: int):
            yield payload

    @contextlib.contextmanager
    def fake_stream(method, url, *, headers, follow_redirects, timeout):
        seen_headers.append(dict(headers))
        yield FakeResponse()

    monkeypatch.setattr(native.httpx, "stream", fake_stream)

    dest = native.component("sample")
    part = dest.with_suffix(".part")
    part.parent.mkdir(parents=True, exist_ok=True)
    part.write_bytes(b"x" * (len(payload) + 10))

    reported: list[int] = []
    native.download("sample", threading.Event(), reported.append)
    assert dest.read_bytes() == payload
    assert not part.exists()
    assert reported[-1] == len(payload)
    assert "Range" not in seen_headers[0]

    # Corrupt exact-size .part should also reset and download cleanly in the same attempt.
    dest.unlink()
    part.write_bytes(b"z" * len(payload))
    native.download("sample", threading.Event(), reported.append)
    assert dest.read_bytes() == payload
    assert not part.exists()
    assert len(seen_headers) == 2


def test_media_migration_downgrade_and_reupgrade_sqlite(tmp_path):
    import importlib

    from alembic import command
    from sqlalchemy import inspect, text

    from app.database_upgrade import _alembic_config, upgrade_database
    from app.models.database import database
    from app.models.database.database import Base, Session, configure_database
    from app.models.database.database_config import DatabaseConfig
    from app.models.database.geist_user import GeistUser
    from app.models.database.user_settings import UserSettings

    original = database.DATABASE_CONFIG
    engine = configure_database(
        DatabaseConfig(provider="sqlite", database_url=f"sqlite:///{tmp_path / 'media-mig.sqlite3'}")
    )
    importlib.import_module("app.models.database")
    Base.metadata.create_all(engine)
    try:
        with engine.begin() as connection:
            connection.execute(
                GeistUser.__table__.insert().values(user_id=1, workspace_key="default")
            )
            connection.execute(
                UserSettings.__table__.insert().values(
                    user_id=1,
                    default_local_model="preserved-model",
                    image_model="flux-klein-4b",
                    video_model="wan-1.3b",
                )
            )
        config = _alembic_config()
        command.stamp(config, "e4816b7a3c20")
        command.downgrade(config, "b5d7f9a1c3e6")
        with engine.connect() as connection:
            inspector = inspect(connection)
            assert not inspector.has_table("media_job")
            columns = {col["name"] for col in inspector.get_columns("user_settings")}
            assert "image_model" not in columns
            assert "video_model" not in columns
            assert (
                connection.execute(
                    text("SELECT default_local_model FROM user_settings WHERE user_id = 1")
                ).scalar_one()
                == "preserved-model"
            )
        upgrade_database()
        with engine.connect() as connection:
            inspector = inspect(connection)
            assert inspector.has_table("media_job")
            columns = {col["name"] for col in inspector.get_columns("user_settings")}
            assert {"image_model", "video_model"}.issubset(columns)
    finally:
        Session.remove()
        engine.dispose()
        configure_database(original)
