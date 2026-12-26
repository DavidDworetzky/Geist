import datetime
import threading
from types import SimpleNamespace

import pytest

from app.models.database.agent_routine import AgentRoutineModel
from app.services.routine_scheduler import RoutineScheduler


@pytest.fixture(autouse=True)
def enable_test_schedulers(monkeypatch):
    monkeypatch.setenv("GEIST_ROUTINE_SCHEDULER_ENABLED", "1")


def _routine(routine_id=1, name="digest", user_id=1) -> AgentRoutineModel:
    now = datetime.datetime(2026, 8, 2, 12, 0, 0)
    return AgentRoutineModel(
        routine_id=routine_id,
        user_id=user_id,
        name=name,
        prompt="Summarize the week",
        interval_minutes=60,
        enabled=True,
        last_run_at=None,
        next_run_at=now,
        create_date=now,
        update_date=now,
    )


def test_replacement_process_stays_paused_until_explicit_resume(monkeypatch):
    monkeypatch.setenv("GEIST_ROUTINE_START_PAUSED", "1")
    claimed = []
    scheduler = RoutineScheduler(
        runner=lambda *_: None,
        due_loader=lambda: [_routine()],
        routine_claimer=lambda item: claimed.append(item.routine_id) or True,
    )
    assert scheduler.run_due_once() == 0 and not claimed
    scheduler.resume()
    assert scheduler.run_due_once() == 1 and claimed == [1]


def test_run_due_once_claims_before_running():
    order = []

    def claim(routine):
        order.append(("claim", routine.routine_id))
        return True

    scheduler = RoutineScheduler(
        runner=lambda routine, cancellation: order.append(("run", routine.routine_id)),
        due_loader=lambda: [_routine(1), _routine(2)],
        routine_claimer=claim,
    )

    ran = scheduler.run_due_once()

    assert ran == 2
    # claim-before-run: a crash mid-run delays the next occurrence instead of
    # re-firing the same routine forever.
    assert order == [("claim", 1), ("run", 1), ("claim", 2), ("run", 2)]


def test_stop_after_claim_records_cancelled_before_worker_start(monkeypatch):
    outcomes = []
    scheduler = RoutineScheduler(runner=lambda *_: pytest.fail("Started after stop"))
    monkeypatch.setattr(scheduler, "_record_outcome", lambda *args: outcomes.append(args))
    scheduler.stop()
    assert not scheduler._execute(_routine())
    assert outcomes[0][1] == "cancelled"


def test_runner_failure_does_not_stop_other_routines():
    ran = []

    def flaky_runner(routine, cancellation):
        if routine.routine_id == 1:
            raise RuntimeError("model unavailable")
        ran.append(routine.routine_id)

    scheduler = RoutineScheduler(
        runner=flaky_runner,
        due_loader=lambda: [_routine(1), _routine(2)],
        routine_claimer=lambda routine: True,
    )

    assert scheduler.run_due_once() == 1
    assert ran == [2]


def test_claim_failure_skips_that_routine():
    ran = []

    def failing_claimer(routine):
        if routine.routine_id == 1:
            raise RuntimeError("db down")
        return True

    scheduler = RoutineScheduler(
        runner=lambda routine, cancellation: ran.append(routine.routine_id),
        due_loader=lambda: [_routine(1), _routine(2)],
        routine_claimer=failing_claimer,
    )

    assert scheduler.run_due_once() == 1
    assert ran == [2]


def test_due_loader_failure_is_contained():
    def broken_loader():
        raise RuntimeError("db down")

    scheduler = RoutineScheduler(
        runner=lambda routine, cancellation: None,
        due_loader=broken_loader,
        routine_claimer=lambda routine: True,
    )
    assert scheduler.run_due_once() == 0


def test_lost_claim_does_not_run_duplicate_occurrence():
    ran = []
    scheduler = RoutineScheduler(
        runner=lambda routine, cancellation: ran.append(routine.routine_id),
        due_loader=lambda: [_routine(1)],
        routine_claimer=lambda routine: False,
    )

    assert scheduler.run_due_once() == 0
    assert ran == []


def test_start_stop_lifecycle():
    scheduler = RoutineScheduler(
        runner=lambda routine, cancellation: None,
        poll_interval_seconds=3600,
        due_loader=lambda: [],
        routine_claimer=lambda routine: True,
    )
    scheduler.start()
    assert scheduler._thread is not None and scheduler._thread.is_alive()
    scheduler.stop(timeout=2)
    assert scheduler._thread is None


def test_run_routine_uses_owning_user(monkeypatch):
    import app.main as main

    captured = {}

    class FakeAgent:
        def stream_model_turn(self):
            raise AssertionError("test seam only")

    def stream(**kwargs):
        captured.update(kwargs)
        return iter(())

    monkeypatch.setattr(main, "get_active_agent", lambda agent_type: FakeAgent())
    monkeypatch.setattr(main, "get_default_workspace", lambda: SimpleNamespace(workspace_id=42))
    monkeypatch.setattr(
        main.UserSettingsService,
        "get_or_create_workspace_settings_by_id",
        lambda workspace_id: SimpleNamespace(
            default_max_tokens=77,
            default_temperature=0.2,
            default_top_p=0.8,
            default_frequency_penalty=0.1,
            default_presence_penalty=0.3,
        ),
    )
    monkeypatch.setattr(main.chat_orchestrator, "stream", stream)

    main.run_routine(_routine(user_id=42))

    assert captured["workspace_id"] == 42
    assert captured["config"].max_tokens == 77
    assert captured["config"].temperature == 0.2
    assert captured["prompt"].startswith("[Scheduled routine #1: digest]")


def test_disabled_scheduler_and_bounded_batch():
    calls = []
    scheduler = RoutineScheduler(
        runner=lambda routine, cancellation: calls.append(routine.routine_id),
        due_loader=lambda: [_routine(1), _routine(2)],
        routine_claimer=lambda routine: True,
        enabled=False,
        batch_size=1,
    )
    scheduler.start()
    assert scheduler._thread is None
    assert scheduler.run_due_once() == 0
    scheduler.enabled = True
    assert scheduler.run_due_once() == 1
    assert calls == [1]


def test_timed_out_runner_is_cancelled_and_never_replaced_while_alive():
    release = threading.Event()
    cancellations = []

    def blocked(routine, cancellation):
        cancellations.append(cancellation)
        release.wait(2)

    scheduler = RoutineScheduler(
        runner=blocked,
        due_loader=lambda: [_routine(1), _routine(2)],
        routine_claimer=lambda routine: True,
        run_timeout_seconds=0.02,
    )
    try:
        assert scheduler.run_due_once() == 0
        assert cancellations[0].is_set()
        assert scheduler.blocked
        worker = scheduler._active_run
        assert scheduler.run_due_once() == 0
        assert scheduler._active_run is worker
        assert len(cancellations) == 1
    finally:
        release.set()
        scheduler._active_run.join(1)
    assert not scheduler.blocked


def test_run_routine_returns_chat_id_and_preserves_it_on_failure(monkeypatch):
    import app.main as main
    from app.services.chat_orchestrator import ChatStreamEvent
    from app.services.routine_scheduler import RoutineExecutionError

    class FakeAgent:
        def stream_model_turn(self):
            raise AssertionError("test seam only")

    monkeypatch.setattr(main, "get_active_agent", lambda agent_type: FakeAgent())
    monkeypatch.setattr(main, "get_default_workspace", lambda: SimpleNamespace(workspace_id=42))
    monkeypatch.setattr(
        main.UserSettingsService,
        "get_or_create_workspace_settings_by_id",
        lambda workspace_id: SimpleNamespace(
            default_agent_type="local",
            default_max_tokens=77,
            default_temperature=0.2,
            default_top_p=0.8,
            default_frequency_penalty=0.1,
            default_presence_penalty=0.3,
        ),
    )
    monkeypatch.setattr(
        main.chat_orchestrator,
        "stream",
        lambda **kwargs: iter(
            [
                ChatStreamEvent("run_started", {"run_id": "r1", "chat_id": None}),
                ChatStreamEvent("done", {"run_id": "r1", "chat_id": 91}),
            ]
        ),
    )
    assert main.run_routine(_routine(user_id=42)) == 91

    monkeypatch.setattr(
        main.chat_orchestrator,
        "stream",
        lambda **kwargs: iter(
            [
                ChatStreamEvent("error", {"run_id": "r2", "chat_id": 92, "message": "boom"}),
            ]
        ),
    )
    with pytest.raises(RoutineExecutionError, match="boom") as exc_info:
        main.run_routine(_routine(user_id=42))
    assert exc_info.value.chat_id == 92

    # Scheduler preserves extracted error message and truncates overly long messages to 500 chars.
    outcomes = []
    monkeypatch.setattr(
        "app.services.routine_scheduler.finish_routine_run",
        lambda routine, status, error=None, *, chat_id=None: outcomes.append(
            (routine.routine_id, status, error, chat_id)
        ),
    )
    scheduler = RoutineScheduler(
        runner=lambda routine, cancellation: main.run_routine(routine, cancellation),
        due_loader=lambda: [_routine(user_id=42)],
        routine_claimer=lambda routine: True,
    )
    assert scheduler.run_due_once() == 0
    assert outcomes == [(1, "failed", "boom", 92)]


def test_run_routine_routes_online_override_through_user_settings_and_privacy(monkeypatch):
    import app.main as main
    from agents.architectures.registry import ModelInfo, OnlineModelProviders
    from app.services.privacy_policy import PrivacyPolicyError
    from app.services.routine_scheduler import RoutineExecutionError

    captured_calls = []

    class FakeAgent:
        def stream_model_turn(self):
            raise AssertionError("test seam only")

    def fake_create_agent(workspace_id, agent_context, overrides=None):
        captured_calls.append((workspace_id, overrides))
        return FakeAgent()

    anthropic_spec = ModelInfo(
        id="claude-3-5-sonnet-20241022",
        name="Claude 3.5 Sonnet",
        provider=OnlineModelProviders.ANTHROPIC,
        local=False,
    )
    monkeypatch.setattr(
        "agents.architectures.registry.get_model_by_id",
        lambda model_id: anthropic_spec if model_id == "claude-3-5-sonnet-20241022" else None,
    )
    monkeypatch.setattr(main, "get_default_workspace", lambda: SimpleNamespace(workspace_id=42))
    monkeypatch.setattr(main, "get_default_agent_context", lambda: SimpleNamespace())
    monkeypatch.setattr(
        main.UserSettingsService,
        "get_or_create_workspace_settings_by_id",
        lambda workspace_id: SimpleNamespace(
            default_agent_type="local",
            default_local_model="Qwen/Qwen3-4B",
            default_online_provider="openai",
            default_online_model="gpt-4",
            privacy_mode="standard",
            default_max_tokens=100,
            default_temperature=0.5,
            default_top_p=1.0,
            default_frequency_penalty=0.0,
            default_presence_penalty=0.0,
        ),
    )
    monkeypatch.setattr(
        main.UserSettingsService,
        "create_agent_from_workspace_settings",
        fake_create_agent,
    )
    monkeypatch.setattr(main.chat_orchestrator, "stream", lambda **kwargs: iter(()))

    online_routine = _routine(user_id=42)
    online_routine.agent_type = "online"
    online_routine.model = "claude-3-5-sonnet-20241022"
    main.run_routine(online_routine)

    assert len(captured_calls) == 1
    assert captured_calls[0][0] == 42
    assert captured_calls[0][1].agent_type == "online"
    assert captured_calls[0][1].model == "claude-3-5-sonnet-20241022"
    assert captured_calls[0][1].endpoint == "https://api.anthropic.com/v1/messages"

    # Unknown online models fail clearly instead of silently falling back to the default provider.
    unknown_online_routine = _routine(user_id=42)
    unknown_online_routine.agent_type = "online"
    unknown_online_routine.model = "not-in-catalog-model"
    with pytest.raises(RoutineExecutionError, match="not found in the model catalog"):
        main.run_routine(unknown_online_routine)

    outcomes = []
    monkeypatch.setattr(
        "app.services.routine_scheduler.finish_routine_run",
        lambda routine, status, error=None, *, chat_id=None: outcomes.append(
            (routine.routine_id, status, error, chat_id)
        ),
    )

    long_policy_error = "Outbound cloud inference is blocked: " + ("x" * 700)

    def blocked_runner(routine, cancellation):
        raise PrivacyPolicyError(long_policy_error)

    scheduler = RoutineScheduler(
        runner=blocked_runner,
        due_loader=lambda: [online_routine],
        routine_claimer=lambda routine: True,
    )
    assert scheduler.run_due_once() == 0
    assert len(outcomes) == 1
    assert outcomes[0][0] == 1
    assert outcomes[0][1] == "failed"
    assert outcomes[0][2] == long_policy_error[:500]
    assert len(outcomes[0][2]) == 500
    assert outcomes[0][3] is None


def test_run_routine_local_override_shares_active_cache_and_never_evicts_default(monkeypatch):
    import app.main as main
    from app.services.routine_scheduler import RoutineExecutionError

    active_calls = []
    phased_out = []

    class FakeAgent:
        def stream_model_turn(self):
            raise AssertionError("test seam only")

    cached_default_agent = FakeAgent()
    original_cache = dict(main.agent_cache)
    original_signatures = dict(main._agent_cache_signatures)

    monkeypatch.setattr(main, "get_default_workspace", lambda: SimpleNamespace(workspace_id=42))
    monkeypatch.setattr(
        main,
        "get_active_agent",
        lambda agent_type: active_calls.append(agent_type) or cached_default_agent,
    )
    monkeypatch.setattr(main, "_phase_out_agent_safely", lambda agent: phased_out.append(agent))
    monkeypatch.setattr(
        main.UserSettingsService,
        "get_or_create_workspace_settings_by_id",
        lambda workspace_id: SimpleNamespace(
            default_agent_type="online",
            default_local_model="Qwen/Qwen3-4B",
            default_max_tokens=100,
            default_temperature=0.5,
            default_top_p=1.0,
            default_frequency_penalty=0.0,
            default_presence_penalty=0.0,
        ),
    )
    monkeypatch.setattr(main.chat_orchestrator, "stream", lambda **kwargs: iter(()))

    try:
        main.agent_cache[main.AgentType.LOCALAGENT] = cached_default_agent
        main._agent_cache_signatures[main.AgentType.LOCALAGENT] = "sig-default"

        local_routine = _routine(user_id=42)
        local_routine.agent_type = "local"
        local_routine.model = None
        main.run_routine(local_routine)
        assert active_calls == [main.AgentType.LOCALAGENT]

        # A routine requesting a non-default local model must fail without evicting
        # or phasing out the active cached default local agent.
        non_default_local = _routine(user_id=42)
        non_default_local.agent_type = "local"
        non_default_local.model = "meta-llama/Llama-3.2-3B-Instruct"
        with pytest.raises(
            RoutineExecutionError, match="does not match the active workspace local"
        ):
            main.run_routine(non_default_local)

        assert main.agent_cache[main.AgentType.LOCALAGENT] is cached_default_agent
        assert main._agent_cache_signatures[main.AgentType.LOCALAGENT] == "sig-default"
        assert phased_out == []
    finally:
        main.agent_cache.update(original_cache)
        main._agent_cache_signatures.update(original_signatures)


def test_user_settings_local_override_with_unset_default_and_strict_zdr_endpoint(monkeypatch):
    from app.models.user_settings import (
        AgentConfigRequest,
        AgentFactoryConfig,
        UserSettingsResponse,
    )
    from app.services.privacy_policy import PrivacyPolicyError
    from app.services.user_settings_service import UserSettingsService

    # Unset/empty default_local_model must not crash canonicalization when overrides.model is set.
    settings_without_local_default = UserSettingsResponse.model_construct(
        user_settings_id=1,
        user_id=42,
        default_agent_type="online",
        default_local_model="",
        default_local_artifact_id="stale-artifact",
        default_online_provider="openrouter",
        default_online_model="openai/gpt-4o-mini",
        privacy_mode="strict_zdr",
        backup_providers=[],
        default_max_tokens=100,
        default_temperature=0.5,
        default_top_p=1.0,
        default_frequency_penalty=0.0,
        default_presence_penalty=0.0,
        llama_backend="auto",
        llama_gpu_device_ids=[],
        llama_allow_system_ram=False,
    )
    local_cfg = AgentFactoryConfig.from_user_settings(
        settings_without_local_default,
        AgentConfigRequest(agent_type="local", model="Qwen/Qwen3-4B"),
    )
    assert local_cfg.model == "Qwen/Qwen3-4B"
    assert local_cfg.device_config.get("artifact_id") != "stale-artifact"

    # Under strict_zdr with OpenRouter as workspace default, an explicit non-OpenRouter
    # endpoint override (known or unknown) must be blocked by policy.
    monkeypatch.setattr(
        UserSettingsService,
        "get_or_create_workspace_settings_by_id",
        staticmethod(lambda workspace_id: settings_without_local_default),
    )
    created_endpoints = []
    monkeypatch.setattr(
        "app.services.user_settings_service.AgentFactory.create_agent",
        lambda **kwargs: created_endpoints.append(kwargs["endpoint"]) or SimpleNamespace(),
    )

    for blocked_endpoint in (
        "https://api.openai.com/v1/chat/completions",
        "https://unverified.example.com/v1/chat/completions",
    ):
        with pytest.raises(PrivacyPolicyError):
            UserSettingsService.create_agent_from_workspace_settings(
                42,
                SimpleNamespace(),
                AgentConfigRequest(
                    agent_type="online",
                    model="gpt-4o-mini",
                    endpoint=blocked_endpoint,
                ),
            )

    UserSettingsService.create_agent_from_workspace_settings(
        42,
        SimpleNamespace(),
        AgentConfigRequest(
            agent_type="online",
            model="openai/gpt-4o-mini",
            endpoint="https://openrouter.ai/api/v1/chat/completions",
        ),
    )
    assert created_endpoints == ["https://openrouter.ai/api/v1/chat/completions"]


def test_pause_between_claims_and_resume_without_duplicate_worker(monkeypatch):
    ran = []
    claim_ids = []

    def run(routine, cancellation):
        ran.append(routine.routine_id)
        scheduler.pause()
        assert not cancellation.is_set()

    def claim(routine):
        claim_ids.append(routine.routine_id)
        return True

    scheduler = RoutineScheduler(
        runner=run,
        due_loader=lambda: [_routine(1), _routine(2)] if not ran else [_routine(2)],
        routine_claimer=claim,
    )
    assert scheduler.run_due_once() == 1
    assert scheduler.run_due_once() == 0
    assert ran == claim_ids == [1]
    scheduler.resume()
    assert scheduler.run_due_once() == 1
    assert ran == claim_ids == [1, 2]


def test_drain_allows_current_result_then_prevents_claims_until_resume(monkeypatch):
    entered = threading.Event()
    release = threading.Event()
    finalized = []
    successful = []
    item = _routine()
    item.active_run_id = 71

    def runner(routine, cancellation):
        entered.set()
        release.wait(timeout=3)
        if not cancellation.is_set():
            successful.append(routine.active_run_id)

    monkeypatch.setattr(
        "app.services.routine_scheduler.next_due_at", lambda user_id: item.next_run_at
    )
    monkeypatch.setattr(
        "app.services.routine_scheduler.finish_routine_run", lambda *args, **kwargs: True
    )
    scheduler = RoutineScheduler(
        runner=runner,
        poll_interval_seconds=3600,
        due_loader=lambda: [item],
        routine_claimer=lambda routine: True,
        on_finalized=finalized.append,
    )
    try:
        scheduler.start()
        assert entered.wait(timeout=2)
        first_thread = scheduler._thread
        scheduler.start()
        assert scheduler._thread is first_thread
        assert scheduler.drain(timeout=0) is False
        status = scheduler.health(1)
        assert status["active_run_id"] == 71 and status["paused"] and status["healthy"]
        assert status["next_due_at"] == item.next_run_at and status["last_poll_at"]
        release.set()
        assert scheduler.drain(timeout=2) is True
        assert successful == finalized == [71]
        assert scheduler.health(1)["active_run_id"] is None
        assert scheduler.run_due_once() == 0
    finally:
        release.set()
        scheduler.stop(timeout=2)


def test_cancel_active_records_once_even_when_provider_exits_immediately(monkeypatch):
    entered = threading.Event()
    recorded = []
    callbacks = []
    item = _routine()
    item.active_run_id = 35

    def runner(routine, cancellation):
        entered.set()
        cancellation.wait(timeout=3)
        return 11

    def finish(routine, status, error, *, chat_id):
        recorded.append((routine.active_run_id, status))
        return True

    monkeypatch.setattr("app.services.routine_scheduler.finish_routine_run", finish)
    scheduler = RoutineScheduler(
        runner=runner,
        due_loader=lambda: [item],
        routine_claimer=lambda routine: True,
        on_finalized=callbacks.append,
        poll_interval_seconds=3600,
    )
    try:
        scheduler.start()
        assert entered.wait(timeout=2)
        assert not scheduler.cancel_active(run_id=36)
        assert scheduler.cancel_active(run_id=35)
        assert scheduler.drain(timeout=2)
        assert recorded == [(35, "cancelled")] and callbacks == [35]
        assert not scheduler.cancel_active()
    finally:
        scheduler.stop(timeout=2)


@pytest.mark.parametrize("during_finish", [False, True])
def test_task_deadline_is_tighter_than_global_and_late_success_cannot_replace_it(
    monkeypatch, during_finish
):
    release = threading.Event()
    outcomes = []
    callbacks = []
    linked = []
    item = _routine()
    item.active_run_id = 39
    item.timeout_seconds = 0.025

    def worker(routine, cancellation):
        release.wait(timeout=3)
        return 17

    def finish(routine, status, error, *, chat_id):
        outcomes.append((status, error, chat_id))
        if during_finish:
            release.set()
            scheduler._active_run.join(timeout=2)
            assert not scheduler._active_run.is_alive()
        return True

    monkeypatch.setattr("app.services.routine_scheduler.finish_routine_run", finish)
    monkeypatch.setattr(
        "app.services.routine_scheduler.attach_interrupted_chat",
        lambda routine, chat_id: linked.append((routine.active_run_id, chat_id)),
    )
    scheduler = RoutineScheduler(
        runner=worker,
        run_timeout_seconds=60,
        due_loader=lambda: [item],
        routine_claimer=lambda routine: True,
        on_finalized=callbacks.append,
    )
    try:
        assert scheduler.run_due_once() == 0
        assert scheduler.blocked is not during_finish
        assert scheduler.drain(timeout=0) is during_finish
        assert outcomes[0][0] == "timed_out" and "already" in outcomes[0][1]
        assert outcomes[0][2] is None and callbacks == [39]
    finally:
        release.set()
        assert scheduler.drain(timeout=2)
    assert not scheduler.blocked and len(outcomes) == 1 and callbacks == [39]
    assert linked == [(39, 17)]


def test_revocation_after_claim_does_not_start_runner(monkeypatch):
    item = _routine()
    item.active_run_id = 40
    item.skill_id = "0" * 32
    item.skill_revision = 2
    outcomes = []

    def revoked(routine):
        raise ValueError("Pinned skill unavailable")

    def finish(routine, status, error, *, chat_id):
        outcomes.append((status, error))
        return True

    monkeypatch.setattr("app.services.routine_scheduler.resolve_routine_skill", revoked)
    monkeypatch.setattr("app.services.routine_scheduler.finish_routine_run", finish)
    scheduler = RoutineScheduler(
        runner=lambda *args: pytest.fail("Revoked skill executed"),
        due_loader=lambda: [item],
        routine_claimer=lambda routine: True,
    )
    assert scheduler.run_due_once() == 0
    assert outcomes == [("paused", "Pinned skill unavailable")]


def test_unconfirmed_skill_after_provider_return_preserves_the_chat(monkeypatch):
    item = _routine()
    item.active_run_id = 41
    item.skill_id = "a" * 32
    item.skill_revision = 1
    outcomes = []

    def unavailable(routine):
        raise RuntimeError("Database unavailable")

    def finish(routine, status, error, *, chat_id):
        outcomes.append((status, chat_id))
        return True

    monkeypatch.setattr("app.services.routine_scheduler.resolve_routine_skill", lambda _: "Task")
    monkeypatch.setattr("app.services.routine_scheduler.check_routine_access", unavailable)
    monkeypatch.setattr("app.services.routine_scheduler.finish_routine_run", finish)
    scheduler = RoutineScheduler(
        runner=lambda *_: 91,
        due_loader=lambda: [item],
        routine_claimer=lambda routine: True,
    )
    assert scheduler.run_due_once() == 0
    assert outcomes == [("outcome_unknown", 91)]
