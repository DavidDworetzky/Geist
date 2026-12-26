"""Owner changes on a shared registry, job queue and model store."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from adapters.image_generation_adapter import ImageGenerationAdapter
from adapters.job_status_adapter import JobStatusAdapter
from agents.architectures.mlx_llama_runner import MLXLlamaRunner
from agents.models.tool_calling import ToolCall, ToolContext
from app.models.database.agent_profile import available_profiles
from app.models.database.geist_user import bind_profile, bound_profile
from app.models.database.job import enqueue_job, get_job, get_jobs
from app.services import job_queue
from app.services.local_models import LocalModelArtifact, LocalModelManager
from app.services.provider_credentials import ProviderCredentialService
from app.services.tool_registry import build_default_tool_registry


@pytest.fixture
def owners(workspace_client, monkeypatch):
    assert workspace_client.post("/api/v1/profiles/", json={"name": "Work"}).status_code == 201
    secrets = {}
    backend = SimpleNamespace(
        backend_name="test",
        get_secret=secrets.get,
        set_secret=secrets.__setitem__,
        delete_secret=lambda key: secrets.pop(key, None),
    )
    monkeypatch.setattr("app.services.provider_credentials.get_credential_backend", lambda: backend)
    monkeypatch.setenv("HF_TOKEN", "synthetic-personal")
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-personal")
    return available_profiles()


def test_image_tool_follows_current_owner_and_revocation(owners, monkeypatch, tmp_path):
    personal, work = owners
    monkeypatch.setenv("GEIST_EXEC_BACKEND", "off")
    monkeypatch.setenv("GEIST_MARKDOWN_ROOT", str(tmp_path))
    monkeypatch.setattr("app.services.media.selected", lambda owner, kind: "online")
    requests = []

    def generate(self, **kwargs):
        requests.append((bound_profile(), self.api_key))
        return {"summary": "Synthetic image"}

    monkeypatch.setattr(ImageGenerationAdapter, "generate_image", generate)
    with bind_profile(personal):
        registry = build_default_tool_registry()

    def invoke(owner):
        call = ToolCall.create("image.generate", {"prompt": "test"})
        context = ToolContext(owner.workspace_id, None, "test")
        return registry.execute(call, context)

    try:
        with bind_profile(work):
            assert invoke(work).error == "tool_unavailable"
            ProviderCredentialService.set_provider_api_key("openai", "synthetic-work")
            assert invoke(work).succeeded
            ProviderCredentialService.delete_provider_api_key("openai")
            assert invoke(work).error == "tool_unavailable"
        with bind_profile(personal):
            assert invoke(personal).succeeded
        assert requests == [(work, "synthetic-work"), (personal, "synthetic-personal")]
    finally:
        registry.shutdown()


def test_implicit_adapter_jobs_are_owned_even_when_polled_by_id(owners, monkeypatch):
    personal, work = owners
    monkeypatch.setitem(
        job_queue._handlers, "tool.call", lambda _: {"result": bound_profile().display_name}
    )
    with bind_profile(work):
        queued = job_queue.enqueue("tool.call", {})
        assert queued.user_id == work.workspace_id
        with pytest.raises(ValueError, match="owner"):
            enqueue_job("tool.call", user_id=personal.workspace_id)
    assert job_queue.JobWorker().run_once()
    assert bound_profile() is None
    checker = JobStatusAdapter()
    with bind_profile(personal):
        assert checker.check_async_tool(queued.job_id)["status"] == "not_found"
        assert get_job(queued.job_id, user_id=work.workspace_id) is None
        assert get_jobs() == get_jobs(user_id=work.workspace_id) == []
    with bind_profile(work):
        assert checker.check_async_tool(queued.job_id)["result"] == {"result": work.display_name}
        assert [job.job_id for job in get_jobs()] == [queued.job_id]


def test_shared_model_store_scopes_download_worker_and_disables_implicit_login(
    owners, monkeypatch, tmp_path
):
    personal, work = owners
    requests = []

    def fetch(**kwargs):
        requests.append((bound_profile(), kwargs["token"]))
        path = Path(kwargs["local_dir"])
        (path / "config.json").write_text("{}")
        (path / "tokenizer.json").write_text("{}")
        (path / "model.safetensors").write_bytes(b"fixture")

    monkeypatch.setattr("huggingface_hub.snapshot_download", fetch)
    artifacts = tuple(
        LocalModelArtifact(
            id=name,
            model_id="test/" + name,
            display_name=name,
            format="snapshot",
            backend="mlx_llama",
            filename="snapshot",
            repo_id="test/" + name,
            revision="a" * 40,
        )
        for name in ("first", "second", "third")
    )
    store = LocalModelManager(tmp_path, artifacts=artifacts, artifact_support=lambda _: True)
    try:
        for owner, name in ((work, "first"), (personal, "second"), (work, "third")):
            with bind_profile(owner):
                if name == "third":
                    ProviderCredentialService.set_provider_api_key("huggingface", "synthetic-work")
                store.request_download(name)
            store._futures[name].result(timeout=5)
        with bind_profile(personal):
            assert store.request_download("first")["status"] == "installed"
            assert store.require_installed("third")[0] == artifacts[2]
        assert requests == [
            (work, False),
            (personal, "synthetic-personal"),
            (work, "synthetic-work"),
        ]
        assert "synthetic-" not in json.dumps(store.list_artifacts())
    finally:
        store.shutdown()


def test_mlx_worker_tracks_each_call_without_sticking_to_initial_owner(owners):
    personal, work = owners
    runner = MLXLlamaRunner()
    try:
        for owner in (work, personal, work):
            with bind_profile(owner):
                assert runner._on_worker(bound_profile) == owner
    finally:
        runner._shutdown_worker()


@pytest.mark.parametrize("runner_name", ["transformers", "vllm", "missing-tokenizer"])
def test_runner_hub_loads_never_inherit_machine_login(owners, monkeypatch, tmp_path, runner_name):
    # Exercise the real runner loading methods with no optional ML installation.
    # Keep this module instance private so the fake loaders cannot leak to other tests.
    runner_kind = "transformers" if runner_name == "transformers" else "vllm"
    spec = importlib.util.find_spec(f"agents.architectures.{runner_kind}_runner")
    module = importlib.util.module_from_spec(spec)
    with monkeypatch.context() as imports:
        for library in ("torch", "transformers", "safetensors", "safetensors.torch"):
            imports.setitem(sys.modules, library, MagicMock())
        spec.loader.exec_module(module)
    tokenizer, config, model = MagicMock(), MagicMock(), MagicMock()
    model.from_config.return_value.to.return_value.load_state_dict.return_value = ([], [])
    config.from_pretrained.return_value.architectures = ["Phi3ForCausalLM"]
    monkeypatch.setattr(module, "AutoTokenizer", tokenizer)
    monkeypatch.setattr(module, "AutoConfig", config)
    monkeypatch.setattr(module, "AutoModelForCausalLM", model)
    with bind_profile(owners[1]):
        if runner_name == "transformers":
            module.TransformersRunner().load("test/profile-runner", {"device": "cpu"})
            assert config.from_pretrained.call_args.kwargs["token"] is False
        else:
            runner = module.VLLMRunner()
            runner.model_id = "test/runner"
            if runner_name == "missing-tokenizer":
                (tmp_path / "config.json").write_text("{}")
                runner.weights_dir = str(tmp_path)
                runner._load_from_safetensors([])
            else:
                runner._load_from_hub()
    assert tokenizer.from_pretrained.call_args.kwargs["token"] is False
    if runner_name != "missing-tokenizer":
        assert model.from_pretrained.call_args.kwargs["token"] is False
