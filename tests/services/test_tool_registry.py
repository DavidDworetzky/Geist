import json
import threading
from unittest.mock import Mock

import pytest

from agents.architectures.chat_template_tools import build_tool_payload, parse_tool_response
from agents.models.tool_calling import (
    InvocationApproval,
    ToolCall,
    ToolContext,
    ToolDefinition,
    ToolExecutionOutput,
)
from app.services.tool_registry import (
    ToolRegistry,
    WebSearchArguments,
    build_default_tool_registry,
)


def _context(approved_call: ToolCall | None = None) -> ToolContext:
    return ToolContext(
        workspace_id=42,
        chat_id=7,
        run_id="run-test",
        invocation_approval=InvocationApproval(approved_call) if approved_call else None,
    )


def _definition(
    name: str,
    handler: Mock,
    *,
    enabled_by_default: bool = True,
    requires_approval: bool = False,
    timeout_seconds: float = 1.0,
) -> ToolDefinition:
    return ToolDefinition(
        name=name,
        description=f"Test definition for {name}",
        arguments_model=WebSearchArguments,
        handler=handler,
        enabled_by_default=enabled_by_default,
        requires_approval=requires_approval,
        timeout_seconds=timeout_seconds,
    )


def test_default_catalog_and_context_definitions(monkeypatch, tmp_path):
    monkeypatch.setenv("GEIST_EXEC_BACKEND", "off")
    monkeypatch.setenv("GEIST_WORKSPACE_ROOT", str(tmp_path))
    monkeypatch.delenv("GEIST_ENABLED_CHAT_TOOLS", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("GEIST_MARKDOWN_ROOT", str(tmp_path))

    registry = build_default_tool_registry()
    catalog = {definition.name: definition for definition in registry.catalog()}

    assert set(catalog) == {
        "web.search",
        "documents.search",
        "history.search",
        "image.generate",
        "image.generate_local",
        "video.generate_local",
        "workspace.list_markdown",
        "workspace.read_markdown",
        "workspace.list_files",
        "workspace.read_file",
        "workspace.search",
        "workspace.write_file",
        "workspace.edit_file",
        "routines.create",
        "workspace.git_status",
        "workspace.git_diff",
        "adapter.JobStatusAdapter.check_async_tool",
    }
    assert catalog["web.search"].enabled_by_default is True
    assert catalog["routines.create"].enabled_by_default is False
    assert catalog["routines.create"].requires_approval is True
    assert catalog["routines.create"].allows_standing_grant is False
    assert catalog["adapter.JobStatusAdapter.check_async_tool"].enabled_by_default is False
    assert catalog["adapter.JobStatusAdapter.check_async_tool"].allows_standing_grant is False
    assert catalog["documents.search"].enabled_by_default is True
    assert catalog["image.generate"].enabled_by_default is True
    assert catalog["workspace.read_markdown"].enabled_by_default is True
    assert catalog["workspace.read_file"].enabled_by_default is True
    assert catalog["workspace.search"].requires_approval is False
    assert catalog["workspace.write_file"].requires_approval is True
    assert catalog["workspace.edit_file"].requires_approval is True
    assert catalog["workspace.edit_file"].requires_per_call_approval is True

    available_names = {
        definition.name for definition in registry.definitions_for_context(_context())
    }
    assert available_names == {
        "web.search",
        "documents.search",
        "history.search",
        "workspace.list_markdown",
        "workspace.read_markdown",
        "workspace.list_files",
        "workspace.read_file",
        "workspace.search",
        "workspace.write_file",
        "workspace.edit_file",
        "workspace.git_status",
        "workspace.git_diff",
    }


def test_markdown_tools_default_to_the_private_data_workspace(monkeypatch, tmp_path):
    data_dir = tmp_path / "geist-data"
    monkeypatch.delenv("GEIST_MARKDOWN_ROOT", raising=False)
    monkeypatch.setenv("GEIST_DATA_DIR", str(data_dir))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    registry = build_default_tool_registry()
    workspace = data_dir / "workspace"
    assert workspace.is_dir()
    (workspace / "note.md").write_text("# Private workspace note", encoding="utf-8")

    listed = registry.execute(
        ToolCall.create("workspace.list_markdown", {}),
        _context(),
    )
    read = registry.execute(
        ToolCall.create("workspace.read_markdown", {"path": "note.md"}),
        _context(),
    )

    assert listed.status == "succeeded"
    assert '"note.md"' in listed.content
    assert read.status == "succeeded"
    assert read.content == "# Private workspace note"


def test_markdown_list_paths_can_be_passed_directly_to_read(monkeypatch, tmp_path):
    workspace = tmp_path / "workspace"
    notes = workspace / "notes"
    notes.mkdir(parents=True)
    (notes / "a.md").write_text("# Nested note", encoding="utf-8")
    monkeypatch.setenv("GEIST_MARKDOWN_ROOT", str(workspace))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    registry = build_default_tool_registry()
    listed = registry.execute(
        ToolCall.create("workspace.list_markdown", {"path": "notes"}),
        _context(),
    )
    listed_path = json.loads(listed.content)["files"][0]
    read = registry.execute(
        ToolCall.create("workspace.read_markdown", {"path": listed_path}),
        _context(),
    )

    assert listed.status == "succeeded"
    assert listed_path == "notes/a.md"
    assert read.status == "succeeded"
    assert read.content == "# Nested note"


def test_environment_can_explicitly_enable_catalog_tools(monkeypatch, tmp_path):
    monkeypatch.setenv("GEIST_EXEC_BACKEND", "off")
    monkeypatch.setenv("GEIST_WORKSPACE_ROOT", str(tmp_path))
    monkeypatch.setenv(
        "GEIST_ENABLED_CHAT_TOOLS",
        "adapter.JobStatusAdapter.check_async_tool",
    )
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("GEIST_MARKDOWN_ROOT", str(tmp_path))

    registry = build_default_tool_registry()
    available_names = {
        definition.name for definition in registry.definitions_for_context(_context())
    }

    assert available_names == {
        "web.search",
        "documents.search",
        "history.search",
        "workspace.list_markdown",
        "workspace.read_markdown",
        "adapter.JobStatusAdapter.check_async_tool",
        "workspace.list_files",
        "workspace.read_file",
        "workspace.search",
        "workspace.write_file",
        "workspace.edit_file",
        "workspace.git_status",
        "workspace.git_diff",
    }


def test_intent_filtering_uses_retrieval_scope_and_keeps_answer_as_superset(monkeypatch, tmp_path):
    monkeypatch.delenv("GEIST_ENABLED_CHAT_TOOLS", raising=False)
    monkeypatch.setattr("app.services.media.selected", lambda workspace, kind: "online")
    monkeypatch.setenv("OPENAI_API_KEY", "configured-for-catalog-only")
    monkeypatch.setenv("GEIST_MARKDOWN_ROOT", str(tmp_path))
    registry = build_default_tool_registry()

    answer = {
        definition.name for definition in registry.definitions_for_intent(_context(), "answer")
    }
    sensitive = {
        definition.name
        for definition in registry.definitions_for_intent(_context(), "sensitive_answer")
    }
    action = {
        definition.name for definition in registry.definitions_for_intent(_context(), "action")
    }
    image = {
        definition.name
        for definition in registry.definitions_for_intent(_context(), "image_generation")
    }

    assert answer == {
        "web.search",
        "documents.search",
        "history.search",
        "workspace.list_markdown",
        "workspace.read_markdown",
    }
    assert sensitive == {
        "documents.search",
        "history.search",
        "workspace.list_markdown",
        "workspace.read_markdown",
    }
    assert sensitive < answer
    assert image == {"image.generate"}
    assert "image.generate" not in action
    assert {"web.search", "documents.search"} <= action

    assert registry.definitions_for_intent(_context(), "answer", include_retrieval=False) == []


def test_unfinished_side_effect_mappings_are_not_registered(monkeypatch, tmp_path):
    monkeypatch.setenv(
        "GEIST_ENABLED_CHAT_TOOLS",
        "workspace.write_markdown,communication.email.send,communication.sms.send",
    )
    monkeypatch.setenv("GEIST_MARKDOWN_ROOT", str(tmp_path))

    registry = build_default_tool_registry()
    catalog_names = {definition.name for definition in registry.catalog()}

    assert "workspace.write_markdown" not in catalog_names
    assert "communication.email.send" not in catalog_names
    assert "communication.sms.send" not in catalog_names


def test_workspace_write_and_edit_tools_use_existing_approval_flow(monkeypatch, tmp_path):
    monkeypatch.setenv("GEIST_EXEC_BACKEND", "off")
    monkeypatch.setenv("GEIST_WORKSPACE_ROOT", str(tmp_path))
    registry = build_default_tool_registry()

    write_call = ToolCall.create(
        "workspace.write_file",
        {"path": "src/app.py", "content": "value = 1\n"},
    )
    assert registry.execute(write_call, _context()).status == "awaiting_approval"
    assert registry.execute(write_call, _context(write_call)).status == "succeeded"

    edit_call = ToolCall.create(
        "workspace.edit_file",
        {
            "path": "src/app.py",
            "old_text": "value = 1",
            "new_text": "value = 2",
        },
    )
    assert registry.execute(edit_call, _context()).status == "awaiting_approval"
    assert registry.execute(edit_call, _context(edit_call)).status == "succeeded"
    assert (tmp_path / "src" / "app.py").read_text(encoding="utf-8") == "value = 2\n"


@pytest.mark.parametrize(
    "arguments",
    [
        {"query": "valid query", "unexpected": True},
        {"query": ""},
        {"query": "valid query", "max_results": 11},
        {"max_results": 3},
    ],
)
@pytest.mark.parametrize("protocol", ["json", "xml"])
def test_execute_rejects_invalid_or_extra_model_arguments(arguments, protocol):
    handler = Mock(return_value=ToolExecutionOutput(content="should not run"))
    registry = ToolRegistry()
    definition = _definition("strict.search", handler)
    registry.register(definition)
    payload = build_tool_payload([], [definition])
    name = next(iter(payload.provider_to_internal))
    if protocol == "json":
        body = json.dumps({"name": name, "arguments": arguments})
    else:
        parameters = "".join(
            f"<parameter={key}>\n{value if isinstance(value, str) else json.dumps(value)}\n"
            "</parameter>\n"
            for key, value in arguments.items()
        )
        body = f"<function={name}>\n{parameters}</function>"
    turn = parse_tool_response(
        f"<tool_call>{body}</tool_call>",
        provider_to_internal=payload.provider_to_internal,
        tools=payload.tools,
    )

    result = registry.execute(turn.tool_calls[0], _context())

    assert result.status == "failed"
    assert result.error == "invalid_arguments"
    handler.assert_not_called()


def test_execute_rejects_unknown_and_disabled_tools():
    handler = Mock(return_value=ToolExecutionOutput(content="should not run"))
    registry = ToolRegistry()
    registry.register(_definition("disabled.search", handler, enabled_by_default=False))

    unknown = registry.execute(ToolCall.create("missing.search", {"query": "x"}), _context())
    disabled = registry.execute(
        ToolCall.create("disabled.search", {"query": "x"}),
        _context(),
    )

    assert unknown.status == "failed"
    assert unknown.error == "unknown_tool"
    assert disabled.status == "failed"
    assert disabled.error == "tool_disabled"
    handler.assert_not_called()


def test_execute_requires_matching_call_approval_before_running_handler():
    handler = Mock(return_value=ToolExecutionOutput(content="sent", summary="sent"))
    registry = ToolRegistry()
    registry.register(_definition("approved.search", handler, requires_approval=True))
    call = ToolCall.create("approved.search", {"query": "approved query"})

    awaiting = registry.execute(call, _context())
    succeeded = registry.execute(call, _context(call))

    assert awaiting.status == "awaiting_approval"
    assert awaiting.error == "approval_required"
    assert succeeded.status == "succeeded"
    assert succeeded.content == "sent"
    handler.assert_called_once()
    validated_arguments = handler.call_args.args[1]
    assert validated_arguments.query == "approved query"


def test_execute_returns_timeout_without_waiting_for_handler_completion():
    release_handler = threading.Event()

    def blocked_handler(context, arguments):
        release_handler.wait(timeout=1)
        return ToolExecutionOutput(content="late result")

    registry = ToolRegistry()
    registry.register(
        ToolDefinition(
            name="slow.search",
            description="A deliberately blocked test tool",
            arguments_model=WebSearchArguments,
            handler=blocked_handler,
            timeout_seconds=0.01,
        )
    )

    try:
        result = registry.execute(
            ToolCall.create("slow.search", {"query": "wait"}),
            _context(),
        )
    finally:
        release_handler.set()

    assert result.status == "failed"
    assert result.error == "tool_timeout"
    assert "timed out" in result.content


def test_execute_hides_handler_exception_details(caplog):
    def failing_handler(context, arguments):
        raise RuntimeError("provider secret response")

    registry = ToolRegistry()
    registry.register(_definition("failing.search", failing_handler))

    result = registry.execute(
        ToolCall.create("failing.search", {"query": "anything"}),
        _context(),
    )

    assert result.status == "failed"
    assert result.error == "tool_execution_failed"
    assert result.content == "Tool failed: failing.search"
    assert "provider secret response" not in result.content
    assert "provider secret response" in caplog.text


class StaticSource:
    """Minimal ToolSource for tests."""

    name = "static-source"

    def __init__(self, definitions, fail=False):
        self._definitions = definitions
        self.fail = fail

    def definitions(self, context=None):
        if self.fail:
            raise RuntimeError("source exploded")
        return list(self._definitions)


def _schema_definition(name: str, handler) -> ToolDefinition:
    return ToolDefinition(
        name=name,
        description=f"Schema definition for {name}",
        arguments_schema={
            "type": "object",
            "properties": {"text": {"type": "string"}, "count": {"type": "integer"}},
            "required": ["text"],
        },
        handler=handler,
    )


def test_source_tools_merge_into_catalog_and_dispatch():
    def handler(context, arguments):
        assert isinstance(arguments, dict)
        return ToolExecutionOutput(content=f"got {arguments['text']}")

    registry = ToolRegistry()
    registry.add_source(StaticSource([_schema_definition("source.echo", handler)]))

    assert registry.get("source.echo") is not None
    assert "source.echo" in [definition.name for definition in registry.catalog()]
    assert "source.echo" in [
        definition.name for definition in registry.definitions_for_context(_context())
    ]

    result = registry.execute(ToolCall.create("source.echo", {"text": "hi"}), _context())
    assert result.status == "succeeded"
    assert result.content == "got hi"


def test_schema_validation_rejects_missing_and_mistyped_arguments():
    handler = Mock()
    registry = ToolRegistry()
    registry.add_source(StaticSource([_schema_definition("source.echo", handler)]))

    missing = registry.execute(ToolCall.create("source.echo", {}), _context())
    assert missing.status == "failed"
    assert missing.error == "invalid_arguments"

    mistyped = registry.execute(
        ToolCall.create("source.echo", {"text": "ok", "count": "three"}), _context()
    )
    assert mistyped.status == "failed"
    assert mistyped.error == "invalid_arguments"
    handler.assert_not_called()


def test_static_registration_wins_source_collisions():
    static_handler = Mock(return_value=ToolExecutionOutput(content="static"))
    registry = ToolRegistry()
    registry.register(_definition("web.search", static_handler))
    registry.add_source(StaticSource([_schema_definition("web.search", Mock())]))

    definition = registry.get("web.search")
    assert definition.arguments_model is WebSearchArguments
    assert len([d for d in registry.catalog() if d.name == "web.search"]) == 1


def test_failing_source_does_not_break_catalog():
    registry = ToolRegistry()
    registry.register(_definition("web.search", Mock()))
    registry.add_source(StaticSource([], fail=True))

    assert [definition.name for definition in registry.catalog()] == ["web.search"]
    assert registry.get("missing.tool") is None


def test_duplicate_source_names_rejected():
    registry = ToolRegistry()
    registry.add_source(StaticSource([]))
    with pytest.raises(ValueError, match="already registered"):
        registry.add_source(StaticSource([]))
    registry.remove_source("static-source")
    registry.add_source(StaticSource([]))


def test_tool_definition_requires_exactly_one_argument_contract():
    with pytest.raises(ValueError, match="exactly one"):
        ToolDefinition(name="broken", description="broken", handler=Mock())
    with pytest.raises(ValueError, match="exactly one"):
        ToolDefinition(
            name="broken",
            description="broken",
            handler=Mock(),
            arguments_model=WebSearchArguments,
            arguments_schema={"type": "object"},
        )
    with pytest.raises(ValueError, match="requires a handler"):
        ToolDefinition(name="broken", description="broken", arguments_model=WebSearchArguments)


def test_routines_create_tool_requires_opt_in_capability_and_approval(monkeypatch, tmp_path):
    import importlib

    from app.models.database.agent_routine import list_routines
    from app.models.database.database import (
        DATABASE_CONFIG,
        Base,
        Session,
        SessionLocal,
        configure_database,
    )
    from app.models.database.database_config import DatabaseConfig
    from app.models.database.geist_user import GeistUser
    from app.security.operator import OperatorCapability

    original_config = DATABASE_CONFIG
    engine = configure_database(
        DatabaseConfig(
            provider="sqlite",
            database_url=f"sqlite:///{tmp_path / 'routine-tool.sqlite3'}",
        )
    )
    importlib.import_module("app.models.database")
    Base.metadata.create_all(bind=engine)
    try:
        with SessionLocal() as session:
            session.add(GeistUser(user_id=42, workspace_key="default"))
            session.commit()

        monkeypatch.delenv("GEIST_ENABLED_CHAT_TOOLS", raising=False)
        default_registry = build_default_tool_registry()
        call = ToolCall.create(
            "routines.create",
            {
                "name": "Weekday briefing",
                "prompt": "Summarize updates",
                "cron_expression": "0 9 * * 1-5",
                "timezone": "America/Chicago",
            },
        )
        capable_context = ToolContext(
            workspace_id=42,
            chat_id=7,
            run_id="run-test",
            operator_capabilities=frozenset({OperatorCapability.TOOLS_EXECUTE.value}),
        )
        disabled = default_registry.execute(call, capable_context)
        assert disabled.status == "failed"
        assert disabled.error == "tool_disabled"

        monkeypatch.setenv("GEIST_ENABLED_CHAT_TOOLS", "routines.create")
        enabled_registry = build_default_tool_registry()

        # Without OperatorCapability.TOOLS_EXECUTE, the tool is unavailable.
        uncapable_context = ToolContext(workspace_id=42, chat_id=7, run_id="run-test")
        assert "routines.create" not in {
            d.name for d in enabled_registry.definitions_for_context(uncapable_context)
        }
        blocked = enabled_registry.execute(call, uncapable_context)
        assert blocked.status == "failed"
        assert blocked.error == "tool_unavailable"

        # With capability, it is visible but requires explicit approval before saving.
        assert "routines.create" in {
            d.name for d in enabled_registry.definitions_for_context(capable_context)
        }
        unapproved = enabled_registry.execute(call, capable_context)
        assert unapproved.status == "awaiting_approval"
        assert unapproved.error == "approval_required"
        assert list_routines(42) == []

        # Impossible cron date (Feb 30), sub-5-minute cron, ambiguous both-schedules,
        # and missing schedule are all rejected even when approved.
        for bad_args in (
            {"name": "Bad", "prompt": "Nope", "cron_expression": "0 9 30 2 *"},
            {"name": "TooFast", "prompt": "Nope", "cron_expression": "* * * * *"},
            {
                "name": "Both",
                "prompt": "Nope",
                "interval_minutes": 30,
                "cron_expression": "0 9 * * *",
            },
            {"name": "Neither", "prompt": "Nope"},
        ):
            bad_call = ToolCall.create("routines.create", bad_args)
            bad_context = ToolContext(
                workspace_id=42,
                chat_id=7,
                run_id="run-test",
                operator_capabilities=frozenset({OperatorCapability.TOOLS_EXECUTE.value}),
                invocation_approval=InvocationApproval(bad_call),
            )
            invalid = enabled_registry.execute(bad_call, bad_context)
            assert invalid.status == "failed"
            assert invalid.error == "invalid_arguments"

        approved_context = ToolContext(
            workspace_id=42,
            chat_id=7,
            run_id="run-test",
            operator_capabilities=frozenset({OperatorCapability.TOOLS_EXECUTE.value}),
            invocation_approval=InvocationApproval(call),
        )
        created = enabled_registry.execute(call, approved_context)
        assert created.status == "succeeded"
        payload = json.loads(created.content)
        assert payload["name"] == "Weekday briefing"
        assert payload["cron_expression"] == "0 9 * * 1-5"
        assert payload["timezone"] == "America/Chicago"
        assert payload["approval_status"] == "pending"
        assert not payload["enabled"]
        assert list_routines(42) == []
        stored = list_routines(42, suggestions=True)
        assert len(stored) == 1
        assert stored[0].cron_expression == "0 9 * * 1-5"
    finally:
        Session.remove()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()
        configure_database(original_config)
