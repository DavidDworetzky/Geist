"""Guard that executable ToolContexts always carry the user's disabled tools.

``ToolContext.disabled_tools`` defaults to empty, so a new entrypoint that
builds a context by hand would silently re-enable tools the user turned off.
Executable contexts must come from ``build_tool_context``; direct construction
is only allowed for read-only catalogue listings.
"""

import ast
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
CATALOG_RUN_IDS = {"catalog", "mcp-catalog"}
BUILDER_FILE = Path("app/services/agent_permissions.py")


def _tool_context_constructions() -> list[tuple[Path, ast.Call]]:
    calls = []
    for root in ("app", "agents"):
        for path in (REPO_ROOT / root).rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "ToolContext"
                ):
                    calls.append((path.relative_to(REPO_ROOT), node))
    return calls


def _run_id(call: ast.Call) -> object:
    for keyword in call.keywords:
        if keyword.arg == "run_id" and isinstance(keyword.value, ast.Constant):
            return keyword.value.value
    return None


def test_executable_tool_contexts_are_built_with_permissions():
    offenders = [
        f"{path}:{call.lineno}"
        for path, call in _tool_context_constructions()
        if path != BUILDER_FILE and _run_id(call) not in CATALOG_RUN_IDS
    ]

    assert offenders == [], (
        "Construct executable ToolContexts with "
        "app.services.agent_permissions.build_tool_context so disabled tools are enforced"
    )


def test_build_tool_context_populates_disabled_tools():
    from app.services.agent_permissions import AgentPermissions, build_tool_context

    context = build_tool_context(
        7,
        chat_id=None,
        run_id="run",
        permissions=AgentPermissions(
            mode="require_approval",
            always_allow=frozenset(),
            disabled_tools=frozenset({"terminal.run"}),
        ),
    )

    assert context.disabled_tools == frozenset({"terminal.run"})
