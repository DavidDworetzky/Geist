import datetime
import importlib

import pytest

from app.models.database.agent_routine import (
    AgentRoutine,
    AgentRoutineRun,
    attach_interrupted_chat,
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


def test_late_chat_only_fills_an_empty_owned_interrupted_occurrence(sqlite_database):
    with SessionLocal() as session:
        session.add(GeistUser(user_id=42, username="other", email="other@example.com"))
        session.flush()
        for chat_id, owner in [(77, 41), (78, 42), (79, 41)]:
            session.add(ChatSession(chat_session_id=chat_id, user_id=owner, chat_history="[]"))
        session.commit()

    routine = create_routine(41, "outcome", "hello", 60, enabled=False)
    claimed = schedule_routine_once(routine.routine_id)
    assert claim_routine_run(claimed)
    assert not attach_interrupted_chat(claimed, 77)
    assert finish_routine_run(claimed, "timed_out", "Deadline reached")
    newer = schedule_routine_once(routine.routine_id)
    assert claim_routine_run(newer)
    assert finish_routine_run(newer, "succeeded")
    assert not attach_interrupted_chat(newer, 77)
    assert not attach_interrupted_chat(claimed, 78)
    assert not attach_interrupted_chat(claimed, 999)
    assert attach_interrupted_chat(claimed, 77)
    assert not attach_interrupted_chat(claimed, 79)
    latest, previous = list_routine_runs(routine.routine_id, user_id=41)
    assert latest.status == "succeeded" and latest.chat_id is None
    assert previous.status == "timed_out" and previous.chat_id == 77
    assert previous.error == "Deadline reached"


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


def test_manual_claim_preserves_future_one_shot_and_exhaustion_survives_restart(sqlite_database):
    now = datetime.datetime(2027, 2, 4, 18)
    run_at = datetime.datetime(
        2027, 2, 4, 14, tzinfo=datetime.timezone(datetime.timedelta(hours=-6))
    )
    routine = create_routine(41, "One shot", "Check reports", run_at=run_at, now=now)
    assert routine.next_run_at == datetime.datetime(2027, 2, 4, 20)
    assert routine.repeat_count == 1

    queued = schedule_routine_once(routine.routine_id, now=now)
    duplicate = schedule_routine_once(routine.routine_id, now=now + datetime.timedelta(minutes=1))
    assert duplicate.next_run_at == queued.next_run_at
    assert queued.scheduled_resume_at == routine.next_run_at
    assert claim_routine_run(queued, now=now + datetime.timedelta(seconds=1))
    assert finish_routine_run(queued, "succeeded")
    restored = get_routine(routine.routine_id)
    assert restored.next_run_at == routine.next_run_at and restored.scheduled_count == 0
    assert not claim_routine_run(restored, now=now)
    assert claim_routine_run(restored, now=restored.next_run_at)
    assert finish_routine_run(restored, "failed", "Stopped")
    assert not finish_routine_run(restored, "succeeded")
    ended = get_routine(routine.routine_id)
    assert not ended.enabled and ended.next_run_at is None and ended.scheduled_count == 1
    assert get_due_routines(now + datetime.timedelta(days=90)) == []
    with pytest.raises(ValueError, match="complete"):
        update_routine(routine.routine_id, {"enabled": True}, now=now)
    assert [row.trigger_type for row in list_routine_runs(routine.routine_id, 41)] == [
        "schedule",
        "manual",
    ]


@pytest.mark.parametrize("schedule", [{"interval_minutes": 60}, {"cron_expression": "0 9 * * *"}])
def test_convert_one_shot_to_single_repeat_preserves_manual_test_and_limit(
    sqlite_database, schedule
):
    now = datetime.datetime(2028, 1, 1)
    item = create_routine(41, "Review", "Check", run_at="2028-03-04T13:00Z", now=now)
    schedule_routine_once(item.routine_id, now=now)
    manual = update_routine(
        item.routine_id, {"run_at": None, "repeat_count": 1, **schedule}, now=now
    )
    assert manual.repeat_count == 1 and manual.scheduled_count == 0
    assert claim_routine_run(manual, now=now + datetime.timedelta(seconds=1))
    assert finish_routine_run(manual, "succeeded")
    scheduled = get_routine(item.routine_id)
    assert scheduled.next_run_at == manual.scheduled_resume_at
    assert claim_routine_run(scheduled, now=scheduled.next_run_at)
    assert finish_routine_run(scheduled, "succeeded")
    ended = get_routine(item.routine_id)
    assert ended.scheduled_count == 1 and not ended.enabled
    assert get_due_routines(now + datetime.timedelta(days=365)) == []


def test_two_scheduled_runs_across_dst_have_distinct_results_and_no_third_claim(sqlite_database):
    from app.models.database.agent_routine import preview_routine
    from app.schemas.routine import RoutineSchedule

    current = datetime.datetime(2027, 3, 13, 14, 59)
    opts = {"cron_expression": "0 9 * * *", "timezone": "America/Chicago", "repeat_count": 2}
    expected = [datetime.datetime(2027, 3, 13, 15), datetime.datetime(2027, 3, 14, 14)]
    assert preview_routine(RoutineSchedule(**opts), now=current) == expected
    routine = create_routine(41, "Morning", "Review", **opts, now=current)
    for index, scheduled_for in enumerate(expected):
        with SessionLocal() as session:
            session.add(ChatSession(chat_session_id=10 + index, user_id=41, chat_history="[]"))
            session.commit()
        [due] = get_due_routines(scheduled_for)
        stale = get_routine(routine.routine_id)
        assert claim_routine_run(due, now=scheduled_for)
        assert not claim_routine_run(stale, now=scheduled_for)
        finish_routine_run(due, "succeeded", chat_id=10 + index)
    assert not get_due_routines(expected[-1] + datetime.timedelta(weeks=3))
    assert get_routine(routine.routine_id).scheduled_count == 2
    runs = list_routine_runs(routine.routine_id, 41)
    assert [(run.scheduled_for, run.chat_id) for run in runs] == [
        (expected[1], 11),
        (expected[0], 10),
    ]


def test_claim_coalesces_long_absence_and_records_missed_range(sqlite_database):
    current = datetime.datetime(2027, 1, 1)
    routine = create_routine(41, "Digest", "Review", 5, now=current, repeat_count=2)
    wake = current + datetime.timedelta(days=200, minutes=12)
    assert claim_routine_run(routine, now=wake)
    assert not get_due_routines(wake)
    [run] = list_routine_runs(routine.routine_id, 41)
    assert run.scheduled_for == wake - datetime.timedelta(minutes=2)
    assert run.missed_from == current + datetime.timedelta(minutes=5)
    assert run.missed_through == wake - datetime.timedelta(minutes=7)
    assert get_routine(routine.routine_id).scheduled_count == 1


def test_skip_records_expiry_and_still_honors_latest_in_grace_period(sqlite_database):
    now = datetime.datetime(2027, 1, 1, 8)
    cron = create_routine(
        41,
        "Daily",
        "Review",
        now=now,
        cron_expression="0 9 * * *",
        missed_policy="skip",
        repeat_count=1,
    )
    one_shot = create_routine(
        41, "Once", "Review", now=now, run_at="2027-01-01T09:00Z", missed_policy="skip"
    )
    wake = datetime.datetime(2027, 1, 3, 10)
    for routine in (cron, one_shot):
        assert not claim_routine_run(routine, now=wake)
        assert not claim_routine_run(routine, now=wake)
        [run] = list_routine_runs(routine.routine_id, 41)
        assert run.status == "skipped" and run.finished_at == wake
        assert run.missed_from == routine.next_run_at and run.missed_through == run.scheduled_for
    assert not get_routine(one_shot.routine_id).enabled
    remaining = get_routine(cron.routine_id)
    assert remaining.scheduled_count == 0
    assert remaining.next_run_at == datetime.datetime(2027, 1, 4, 9)
    wake = datetime.datetime(2027, 1, 6, 9, 1)
    assert claim_routine_run(remaining, now=wake)
    latest = list_routine_runs(cron.routine_id, 41)[0]
    assert latest.scheduled_for == datetime.datetime(2027, 1, 6, 9)
    assert latest.missed_from == datetime.datetime(2027, 1, 4, 9)
    assert latest.missed_through == datetime.datetime(2027, 1, 5, 9)
    assert not get_routine(cron.routine_id).enabled


def test_pin_is_resolved_exactly_and_revocation_pauses_before_spending_a_slot(
    sqlite_database, monkeypatch
):
    import sys
    from types import SimpleNamespace

    skill_id = "e" * 32
    available = {1: "Approved revision", 2: "Updated instructions"}

    def resolve(owner, requested_id, revision):
        assert (owner, requested_id) == (41, skill_id)
        if revision not in available:
            raise ValueError("Skill disabled")
        return available[revision]

    monkeypatch.setitem(
        sys.modules, "app.services.user_skills", SimpleNamespace(resolve_skill=resolve)
    )
    routine = create_routine(
        41, "Digest", "Review", skill_id=skill_id, skill_revision=1, repeat_count=2
    )
    assert claim_routine_run(routine, now=routine.next_run_at)
    assert routine.skill_instructions == "Approved revision"
    [run] = list_routine_runs(routine.routine_id, 41)
    assert (run.skill_id, run.skill_revision) == (skill_id, 1)
    finish_routine_run(routine, "succeeded")
    del available[1]
    due = get_routine(routine.routine_id)
    assert not claim_routine_run(due, now=due.next_run_at)
    paused = get_routine(routine.routine_id)
    assert not paused.enabled and paused.last_status == "paused"
    assert paused.scheduled_count == 1 and paused.skill_revision == 1
    with pytest.raises(ValueError, match="Pinned skill"):
        update_routine(routine.routine_id, {"enabled": True})
    with pytest.raises(ValueError, match="Pinned skill"):
        schedule_routine_once(routine.routine_id)
    resumed = update_routine(
        routine.routine_id, {"skill_id": skill_id, "skill_revision": 2, "enabled": True}
    )
    assert resumed.enabled and resumed.skill_revision == 2 and resumed.last_error is None


@pytest.fixture
def pinned_skill(sqlite_database, monkeypatch):
    from types import SimpleNamespace

    from app.schemas.user_skill import SkillCreate
    from app.services.user_skills import create_skill

    monkeypatch.setattr(
        "app.services.user_skills.get_plugin_registry",
        lambda: SimpleNamespace(skills=lambda: ()),
    )
    skill = create_skill(
        41, SkillCreate(name="Digest", instructions="List decisions first.", approved=True)
    )
    return {"skill_id": skill.skill_id, "skill_revision": 1}


@pytest.mark.parametrize("delete", [False, True])
def test_skill_revocation_pauses_queued_and_enabled_routines_without_spending_a_slot(
    pinned_skill, delete
):
    from app.services.user_skills import delete_skill, set_enabled

    now = datetime.datetime(2028, 1, 1)
    recurring = create_routine(41, "Daily", "Review", now=now, repeat_count=2, **pinned_skill)
    disabled = create_routine(41, "Test", "Review", now=now, enabled=False, **pinned_skill)
    manual = schedule_routine_once(disabled.routine_id, now=now)
    other = create_routine(41, "Unrelated", "Review", now=now)
    if delete:
        delete_skill(41, pinned_skill["skill_id"])
    else:
        set_enabled(41, pinned_skill["skill_id"], False)
        set_enabled(41, pinned_skill["skill_id"], True)
    for snapshot in (recurring, manual):
        stored = get_routine(snapshot.routine_id)
        assert not stored.enabled and not stored.run_once_requested
        assert stored.next_run_at is None and stored.scheduled_resume_at is None
        assert stored.last_status == "paused" and stored.scheduled_count == 0
        assert not claim_routine_run(snapshot, now=other.next_run_at)
        assert list_routine_runs(snapshot.routine_id, 41) == []
    assert [row.routine_id for row in get_due_routines(other.next_run_at)] == [other.routine_id]


@pytest.mark.parametrize("provider_failed", [False, True])
def test_skill_reenable_cannot_restore_an_in_flight_grant(pinned_skill, provider_failed):
    from app.services.routine_access import RoutineSkillRevokedError, check_routine_access
    from app.services.routine_scheduler import RoutineExecutionError, RoutineScheduler
    from app.services.user_skills import set_enabled

    now = datetime.datetime.utcnow()
    item = create_routine(
        41,
        "Daily",
        "Review",
        5,
        now=now - datetime.timedelta(minutes=6),
        repeat_count=2,
        **pinned_skill,
    )
    blocked = []
    finalized = []

    def runner(row, cancellation):
        check_routine_access(row)
        set_enabled(41, row.skill_id, False)
        set_enabled(41, row.skill_id, True)
        try:
            check_routine_access(row)
        except RoutineSkillRevokedError:
            blocked.append(row.active_run_id)
        if provider_failed:
            raise RoutineExecutionError("Generic provider error")

    scheduler = RoutineScheduler(runner, enabled=True, on_finalized=finalized.append)
    assert scheduler.run_due_once() == 0
    [run] = list_routine_runs(item.routine_id, 41)
    assert blocked == finalized == [run.run_id]
    assert run.status == "paused" and run.finished_at
    stored = get_routine(item.routine_id)
    assert stored.last_status == "paused" and stored.scheduled_count == 1
    assert not stored.enabled and not get_due_routines(now + datetime.timedelta(days=1))
    resumed = update_routine(item.routine_id, {"enabled": True})
    assert resumed.enabled and resumed.scheduled_count == 1
    assert claim_routine_run(resumed, now=resumed.next_run_at)
    check_routine_access(resumed)
    assert finish_routine_run(resumed, "succeeded")
    assert get_routine(item.routine_id).scheduled_count == 2


def test_concurrent_policy_edit_wins_before_claim_and_finite_progress_survives_edits(
    sqlite_database,
):
    created = create_routine(41, "Daily", "Review", repeat_count=2)
    revised = update_routine(created.routine_id, {"allowed_tools": [], "max_tool_calls": 0})
    assert not claim_routine_run(created, now=created.next_run_at)
    assert claim_routine_run(revised, now=revised.next_run_at)
    finish_routine_run(revised, "timed_out")
    updated = update_routine(created.routine_id, {"interval_minutes": 30, "name": "Renamed"})
    assert updated.allowed_tools == [] and updated.max_tool_calls == 0
    assert updated.scheduled_count == 1 and updated.repeat_count == 2
    assert claim_routine_run(updated, now=updated.next_run_at)
    assert get_routine(created.routine_id).next_run_at is None


def test_pending_suggestions_are_not_schedulable_or_mutable_before_acceptance(sqlite_database):
    from app.models.database.agent_routine import (
        accept_suggestion,
        dismiss_suggestion,
        list_routines,
    )

    now = datetime.datetime(2027, 5, 8, 8)
    proposed = create_routine(41, "Idea", "Review", suggestion=True, now=now)
    assert proposed.approval_status == "pending" and not proposed.enabled
    assert list_routines(41) == [] and list_routines(41, suggestions=True) == [proposed]
    assert get_due_routines(now + datetime.timedelta(weeks=8)) == []
    assert update_routine(proposed.routine_id, {"enabled": True}) is None
    assert schedule_routine_once(proposed.routine_id) is None
    assert accept_suggestion(99, proposed.routine_id) is None
    assert not dismiss_suggestion(99, proposed.routine_id)
    accepted_at = now + datetime.timedelta(days=1)
    accepted = accept_suggestion(41, proposed.routine_id, now=accepted_at)
    assert accepted.enabled and accepted.next_run_at == accepted_at + datetime.timedelta(hours=1)
    assert not dismiss_suggestion(41, proposed.routine_id)
    assert accept_suggestion(41, proposed.routine_id) is None

    expired = create_routine(
        41, "Expired proposal", "Review", suggestion=True, now=now, run_at="2027-05-08T09:00Z"
    )
    with pytest.raises(ValueError, match="future"):
        accept_suggestion(41, expired.routine_id, now=accepted_at)
    assert dismiss_suggestion(41, expired.routine_id)
    assert accept_suggestion(41, expired.routine_id) is None
    assert list_routines(41, suggestions=True) == []


def test_source_review_does_not_apply_to_a_different_receiving_model(sqlite_database):
    original = create_routine(41, "Original", "Check")
    updated = update_routine(original.routine_id, {"agent_type": "local"})
    assert updated.source_revision > original.source_revision
    with pytest.raises(ValueError, match="sources or model changed"):
        update_routine(
            original.routine_id,
            {
                "page_url": "https://example.org/",
                "page_approved": True,
                "expected_source_revision": original.source_revision,
            },
        )
    assert get_routine(original.routine_id).page_url is None


def test_deleted_run_cannot_be_reused_by_a_stale_cancel_button(sqlite_database):
    def new_run():
        item = create_routine(41, "digest", "Report", 60)
        run = schedule_routine_once(item.routine_id)
        assert run is not None and claim_routine_run(run)
        return run

    old = new_run()
    finish_routine_run(old, "succeeded")
    assert delete_routine(old.routine_id)
    assert new_run().active_run_id > old.active_run_id


def test_deleted_routine_id_cannot_be_reused_by_a_new_proposal(sqlite_database):
    from app.models.database.agent_routine import accept_suggestion

    original = create_routine(41, "Original", "Confidential text", suggestion=True)
    assert accept_suggestion(41, original.routine_id)
    assert delete_routine(original.routine_id)
    assert get_routine(original.routine_id) is None
    other = create_routine(41, "Another", "Other", suggestion=True)
    assert other.routine_id != original.routine_id
    assert accept_suggestion(41, original.routine_id) is None
    with SessionLocal() as db:
        stored = db.get(AgentRoutine, original.routine_id)
        assert not stored.name and not stored.prompt and not stored.enabled


def test_simultaneous_claims_leave_one_durable_occurrence(sqlite_database):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    routine = create_routine(41, "Once", "Review", repeat_count=1)
    barrier = Barrier(2)

    def compete():
        snapshot = get_routine(routine.routine_id)
        barrier.wait(timeout=3)
        return claim_routine_run(snapshot, now=routine.next_run_at)

    with ThreadPoolExecutor(max_workers=2) as pool:
        attempts = [pool.submit(compete) for _ in range(2)]
    assert sorted(attempt.result() for attempt in attempts) == [False, True]
    assert len(list_routine_runs(routine.routine_id, 41)) == 1


@pytest.mark.parametrize("microsecond", [1, 123456, 999999])
def test_manual_at_latest_missed_interval_does_not_steal_the_occurrence(
    sqlite_database, microsecond
):
    current = datetime.datetime(2028, 9, 5, 8, microsecond=microsecond)
    routine = create_routine(41, "Review", "Check", 15, now=current, repeat_count=1)
    latest = current + datetime.timedelta(hours=1)
    wake = latest + datetime.timedelta(seconds=1)
    manual = schedule_routine_once(routine.routine_id, now=latest)
    assert claim_routine_run(manual, now=wake)
    assert finish_routine_run(manual, "succeeded")
    [due] = get_due_routines(wake)
    assert due.scheduled_count == 0 and due.next_run_at == routine.next_run_at
    assert claim_routine_run(due, now=wake)
    assert finish_routine_run(due, "succeeded")
    scheduled, test = list_routine_runs(routine.routine_id, 41)
    assert test.trigger_type == "manual" and test.scheduled_for != latest
    assert scheduled.trigger_type == "schedule" and scheduled.scheduled_for == latest
    assert scheduled.missed_through == latest - datetime.timedelta(minutes=15)
    assert get_routine(routine.routine_id).scheduled_count == 1
    assert not get_due_routines(wake + datetime.timedelta(days=1))


def test_total_can_be_extended_but_cannot_drop_below_spent_runs(sqlite_database):
    now = datetime.datetime(2028, 9, 5, 8)
    routine = create_routine(41, "Review", "Check", 15, now=now, repeat_count=2)
    for _ in range(2):
        now += datetime.timedelta(minutes=15)
        [due] = get_due_routines(now)
        assert claim_routine_run(due, now=now)
        finish_routine_run(due, "succeeded")
    with pytest.raises(ValueError, match="already claimed"):
        update_routine(routine.routine_id, {"repeat_count": 1}, now=now)
    extended = update_routine(routine.routine_id, {"repeat_count": 3, "enabled": True}, now=now)
    assert extended.scheduled_count == 2 and extended.next_run_at == now + datetime.timedelta(
        minutes=15
    )
    assert claim_routine_run(extended, now=extended.next_run_at)
    assert not get_routine(routine.routine_id).enabled


def test_finalization_callback_reads_committed_run_history_once(sqlite_database):
    from app.services.routine_scheduler import RoutineScheduler

    routine = create_routine(41, "Once", "Check", enabled=False)
    queued = schedule_routine_once(routine.routine_id)
    dispatched = []
    notifications = []

    def runner(item, cancellation):
        dispatched.append(item.active_run_id)

    def finalized(run_id):
        [run] = list_routine_runs(routine.routine_id, 41)
        notifications.append((run_id, run.run_id, run.status))

    scheduler = RoutineScheduler(
        runner, enabled=True, due_loader=lambda: [queued], on_finalized=finalized
    )
    assert scheduler.run_due_once() == 1
    assert scheduler.run_due_once() == 0
    [claimed] = dispatched
    assert notifications == [(claimed, claimed, "succeeded")]
