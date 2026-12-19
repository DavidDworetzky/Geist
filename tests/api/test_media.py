import threading
import time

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


def test_cancel_and_limits(client, monkeypatch):
    def render(spec, output, cancel, stage):
        stage("generating")
        assert cancel.wait(4)
        native.check(cancel)

    monkeypatch.setattr(native, "render", render)
    body = {"request_id": "video-123", "model": "wan-1.3b", "prompt": "A boat", "seconds": 3}
    for bad in (
        {"seconds": 2},
        {"path": "x"},
        {"size": "999x999"},
        {"steps": 100},
        {"prompt": " "},
    ):
        assert client.post(API + "/jobs", json={**body, **bad}).status_code == 422
    with media.text_turn(True):
        job = client.post(API + "/jobs", json=body).json()
        wait_for(client, job["id"], "waiting_for_device")
    wait_for(client, job["id"], "generating")
    assert client.post(f"{API}/jobs/{job['id']}/cancel").json()["status"] == "cancelled"
    assert not media.output(job["id"]).exists()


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


def test_component_verification_and_cancel(tmp_path):
    path = tmp_path / "model"
    path.write_bytes(b"wrong")
    stop = threading.Event()
    with pytest.raises(ValueError):
        native.verify(path, "flux", stop)
    stop.set()
    with pytest.raises(InterruptedError):
        native.verify(path, "flux", stop)
