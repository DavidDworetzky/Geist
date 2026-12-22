import errno
import json
import threading
import time
from types import SimpleNamespace

import pytest

from agents.models.tool_calling import (
    ModelEvent,
    ModelRequestConfig,
    ModelTurn,
    ToolCall,
    ToolContext,
)
from app.services import media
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


def fake_render(spec, output, cancel, stage):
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
    def slow(*args):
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
    def render(spec, output, cancel, stage):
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
