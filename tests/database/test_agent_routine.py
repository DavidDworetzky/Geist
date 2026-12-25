import datetime
import importlib

import pytest

from app.models.database.agent_routine import (
    AgentRoutine,
    AgentRoutineRun,
    claim_routine_run,
    create_routine,
    delete_routine,
    finish_routine_run,
    get_due_routines,
    get_routine,
    list_routine_runs,
    schedule_routine_once,
    update_routine,
)
from app.models.database.chat_session import ChatSession
from app.models.database.database import (
    DATABASE_CONFIG,
    Base,
    Session,
    SessionLocal,
    configure_database,
)
from app.models.database.database_config import DatabaseConfig
from app.models.database.geist_user import GeistUser


@pytest.fixture()
def sqlite_database(tmp_path):
    original_config = DATABASE_CONFIG
    engine = configure_database(
        DatabaseConfig(
            provider="sqlite",
            database_url=f"sqlite:///{tmp_path / 'routines.sqlite3'}",
        )
    )
    importlib.import_module("app.models.database")
    Base.metadata.create_all(bind=engine)
    try:
        with SessionLocal() as session:
            session.add(GeistUser(user_id=41, username="owner", email="owner@example.com"))
            session.commit()
        yield
    finally:
        Session.remove()
        Base.metadata.drop_all(bind=engine)
        configure_database(original_config)


def test_claim_routine_run_allows_only_one_scheduler(sqlite_database):
    routine = create_routine(
        user_id=41,
        name="digest",
        prompt="Summarize the week",
        interval_minutes=60,
    )
    due_at = datetime.datetime(2026, 8, 18, 12, 0, 0)
    with SessionLocal() as session:
        stored = session.query(AgentRoutine).filter_by(routine_id=routine.routine_id).one()
        stored.next_run_at = due_at
        session.commit()
    routine.next_run_at = due_at
    claimed_at = due_at + datetime.timedelta(seconds=1)

    assert claim_routine_run(routine, now=claimed_at) is True
    assert claim_routine_run(routine, now=claimed_at) is False

    with SessionLocal() as session:
        stored = session.query(AgentRoutine).filter_by(routine_id=routine.routine_id).one()
        assert stored.last_run_at == claimed_at
        assert stored.next_run_at == claimed_at + datetime.timedelta(minutes=60)


def test_disabled_routine_one_off_does_not_enable_recurrence(sqlite_database):
    routine = create_routine(41, "once", "hello", 60, enabled=False)
    assert routine.next_run_at is None
    assert get_due_routines() == []
    scheduled = schedule_routine_once(routine.routine_id)
    assert not scheduled.enabled and scheduled.run_once_requested
    assert [r.routine_id for r in get_due_routines()] == [routine.routine_id]
    assert claim_routine_run(scheduled)
    stored = get_routine(routine.routine_id)
    assert not stored.enabled and not stored.run_once_requested
    assert stored.next_run_at is None
    assert get_due_routines() == []


def test_legacy_disabled_timestamp_is_not_authorization_to_run(sqlite_database):
    routine = create_routine(41, "disabled", "hello", 60, enabled=False)
    with SessionLocal() as session:
        session.query(AgentRoutine).filter_by(routine_id=routine.routine_id).update(
            {
                "next_run_at": datetime.datetime(2000, 1, 1),
            }
        )
        session.commit()
    assert get_due_routines() == []
    assert not claim_routine_run(get_routine(routine.routine_id))


def test_outcomes_are_bound_to_claim_and_timeout_cannot_be_overwritten(sqlite_database):
    routine = create_routine(41, "outcome", "hello", 60, enabled=False)
    claimed = schedule_routine_once(routine.routine_id)
    assert claim_routine_run(claimed)
    assert get_routine(routine.routine_id).last_status == "running"
    finish_routine_run(claimed, "timed_out", "Execution budget exhausted")
    finish_routine_run(claimed, "succeeded")
    assert get_routine(routine.routine_id).last_status == "timed_out"
    newer = schedule_routine_once(routine.routine_id)
    assert claim_routine_run(newer)
    finish_routine_run(claimed, "failed", "Old failure")
    assert get_routine(routine.routine_id).last_status == "running"
    finish_routine_run(newer, "succeeded")
    stored = get_routine(routine.routine_id)
    assert stored.last_status == "succeeded" and stored.last_error is None


def test_interval_edit_reschedules_before_first_run_and_rejects_internal_fields(sqlite_database):
    routine = create_routine(41, "interval", "hello", 60)
    updated = update_routine(routine.routine_id, {"interval_minutes": 10})
    assert updated.last_run_at is None
    assert updated.next_run_at < routine.next_run_at - datetime.timedelta(minutes=40)
    for update in ({"user_id": 9}, {"next_run_at": None}, {"enabled": None}):
        with pytest.raises(ValueError):
            update_routine(routine.routine_id, update)


def test_interval_edit_preserves_queued_one_off(sqlite_database):
    routine = create_routine(41, "queued", "hello", 60)
    queued = schedule_routine_once(routine.routine_id)
    updated = update_routine(routine.routine_id, {"interval_minutes": 120})
    assert updated.run_once_requested
    assert updated.next_run_at == queued.next_run_at


def test_cron_routine_scheduling_editing_and_validation(sqlite_database):
    now = datetime.datetime(2026, 1, 5, 14, 30, 0)
    routine = create_routine(
        user_id=41,
        name="Morning brief",
        prompt="Summarize updates",
        cron_expression="0 9 * * *",
        timezone="America/Chicago",
        agent_type="online",
        model="gpt-4o-mini",
        now=now,
    )
    assert routine.cron_expression == "0 9 * * *"
    assert routine.timezone == "America/Chicago"
    assert routine.agent_type == "online"
    assert routine.model == "gpt-4o-mini"
    assert routine.next_run_at == datetime.datetime(2026, 1, 5, 15, 0, 0)

    claimed_at = datetime.datetime(2026, 1, 5, 15, 0, 5)
    assert claim_routine_run(routine, now=claimed_at) is True
    stored = get_routine(routine.routine_id)
    assert stored is not None
    assert stored.next_run_at == datetime.datetime(2026, 1, 6, 15, 0, 0)

    # Switching back to interval clears cron_expression and optional model overrides.
    switched = update_routine(
        routine.routine_id,
        {"cron_expression": None, "interval_minutes": 30, "agent_type": None, "model": None},
    )
    assert switched is not None
    assert switched.cron_expression is None
    assert switched.interval_minutes == 30
    assert switched.agent_type is None
    assert switched.model is None

    for bad_kwargs in (
        {"cron_expression": "0 9 30 2 *"},
        {"cron_expression": "0 9 * * *", "timezone": "Mars/Phobos"},
        {"agent_type": "invalid"},
    ):
        with pytest.raises(ValueError):
            create_routine(user_id=41, name="Bad", prompt="Nope", **bad_kwargs)


def test_run_history_records_trigger_chat_id_unique_occurrence_and_cascades_delete(sqlite_database):
    with SessionLocal() as session:
        session.add(ChatSession(chat_session_id=77, user_id=41, chat_history="[]"))
        session.commit()

    routine = create_routine(user_id=41, name="digest", prompt="Summarize", interval_minutes=60)
    due_at = datetime.datetime(2026, 8, 18, 12, 0, 0)
    with SessionLocal() as session:
        stored = session.query(AgentRoutine).filter_by(routine_id=routine.routine_id).one()
        stored.next_run_at = due_at
        session.commit()
    routine.next_run_at = due_at

    assert claim_routine_run(routine, now=due_at + datetime.timedelta(seconds=1)) is True
    finish_routine_run(routine, "succeeded", chat_id=77)

    # Attempting to claim the exact same (routine_id, scheduled_for) again is blocked by the
    # unique constraint even if next_run_at were reset in the DB.
    with SessionLocal() as session:
        stored = session.query(AgentRoutine).filter_by(routine_id=routine.routine_id).one()
        stored.next_run_at = due_at
        session.commit()
    duplicate = get_routine(routine.routine_id)
    assert duplicate is not None
    assert claim_routine_run(duplicate, now=due_at + datetime.timedelta(seconds=2)) is False

    manual = schedule_routine_once(routine.routine_id)
    assert manual is not None
    assert claim_routine_run(manual) is True
    finish_routine_run(manual, "failed", "Backend unavailable")

    runs = list_routine_runs(routine.routine_id, user_id=41)
    assert len(runs) == 2
    assert runs[0].trigger_type == "manual"
    assert runs[0].status == "failed"
    assert runs[0].error == "Backend unavailable"
    assert runs[0].finished_at is not None
    assert runs[1].trigger_type == "schedule"
    assert runs[1].scheduled_for == due_at
    assert runs[1].status == "succeeded"
    assert runs[1].chat_id == 77
    assert runs[1].finished_at is not None

    assert delete_routine(routine.routine_id) is True
    with SessionLocal() as session:
        assert session.query(AgentRoutineRun).filter_by(routine_id=routine.routine_id).count() == 0


def test_rename_preserves_next_run_at_and_model_and_disabled_cron_are_validated(
    sqlite_database, monkeypatch
):
    from agents.model_catalog import default_local_model_id

    routine = create_routine(
        user_id=41,
        name="Daily summary",
        prompt="Summarize updates",
        interval_minutes=1440,
        now=datetime.datetime(2026, 6, 1, 9, 0, 0),
    )
    original_next_run = routine.next_run_at
    assert original_next_run == datetime.datetime(2026, 6, 2, 9, 0, 0)

    # Resending identical timing fields alongside a rename must NOT push next_run_at out.
    renamed = update_routine(
        routine.routine_id,
        {
            "name": "Renamed daily summary",
            "interval_minutes": 1440,
            "cron_expression": None,
            "timezone": "UTC",
        },
    )
    assert renamed is not None
    assert renamed.name == "Renamed daily summary"
    assert renamed.next_run_at == original_next_run

    # Actually changing timing recomputes next_run_at.
    rescheduled = update_routine(routine.routine_id, {"interval_minutes": 120})
    assert rescheduled is not None
    assert rescheduled.next_run_at != original_next_run

    # Whitespace-only cron_expression normalizes to None instead of raising.
    cleared = create_routine(
        user_id=41,
        name="Blank cron",
        prompt="Work",
        interval_minutes=30,
        cron_expression="   ",
    )
    assert cleared.cron_expression is None

    # Incompatible agent_type/model and unknown/non-active local models are rejected.
    for bad_kwargs in (
        {"agent_type": "local", "model": "gpt-4o-mini"},
        {"agent_type": "online", "model": default_local_model_id()},
        {"agent_type": "online", "model": "unknown-online-model-xyz"},
        {"agent_type": "local", "model": "some-other-local-model"},
        {"cron_expression": "* * * * *"},
    ):
        with pytest.raises(ValueError):
            create_routine(user_id=41, name="Invalid", prompt="Nope", **bad_kwargs)

    # Updating agent_type on an existing online-model routine into a mismatch is rejected.
    online_routine = create_routine(
        user_id=41,
        name="Online",
        prompt="Work",
        agent_type="online",
        model="gpt-4o-mini",
    )
    with pytest.raises(ValueError):
        update_routine(online_routine.routine_id, {"agent_type": "local"})

    # Disabled routines still validate cron feasibility via next_fire_after on create and update.
    validation_calls = []

    def failing_next_fire(expr, after, tz):
        validation_calls.append((expr, tz))
        raise ValueError("No valid fire time in timezone")

    monkeypatch.setattr("app.models.database.agent_routine.next_fire_after", failing_next_fire)
    with pytest.raises(ValueError, match="No valid fire time"):
        create_routine(
            user_id=41,
            name="Disabled cron",
            prompt="Work",
            cron_expression="0 9 * * *",
            timezone="UTC",
            enabled=False,
        )
    assert validation_calls == [("0 9 * * *", "UTC")]

    disabled_interval = create_routine(
        user_id=41, name="Disabled interval", prompt="Work", interval_minutes=60, enabled=False
    )
    with pytest.raises(ValueError, match="No valid fire time"):
        update_routine(disabled_interval.routine_id, {"cron_expression": "0 9 * * *"})


def test_manual_runs_never_collide_with_scheduled_run_at_same_timestamp(sqlite_database):
    routine = create_routine(user_id=41, name="digest", prompt="Summarize", interval_minutes=60)
    exact_minute = datetime.datetime(2026, 8, 18, 12, 0, 0)
    with SessionLocal() as session:
        stored = session.query(AgentRoutine).filter_by(routine_id=routine.routine_id).one()
        stored.next_run_at = exact_minute
        session.commit()
    routine.next_run_at = exact_minute

    assert claim_routine_run(routine, now=exact_minute + datetime.timedelta(seconds=1)) is True
    finish_routine_run(routine, "succeeded")

    # Even if a manual run has the exact same whole-second scheduled_for as an existing
    # scheduled run, claiming it assigns a distinct non-zero-microsecond timestamp.
    with SessionLocal() as session:
        stored = session.query(AgentRoutine).filter_by(routine_id=routine.routine_id).one()
        stored.next_run_at = exact_minute
        stored.run_once_requested = True
        session.commit()
    manual = get_routine(routine.routine_id)
    assert manual is not None
    assert claim_routine_run(manual, now=exact_minute + datetime.timedelta(seconds=2)) is True
    finish_routine_run(manual, "succeeded")

    # Triggering another manual run immediately afterward also succeeds without collision.
    manual_two = schedule_routine_once(routine.routine_id)
    assert manual_two is not None
    assert manual_two.next_run_at is not None
    assert manual_two.next_run_at.microsecond != 0
    assert claim_routine_run(manual_two, now=manual_two.next_run_at + datetime.timedelta(seconds=1))
    finish_routine_run(manual_two, "succeeded")

    runs = list_routine_runs(routine.routine_id, user_id=41)
    assert len(runs) == 3
    assert [run.trigger_type for run in runs] == ["manual", "manual", "schedule"]
