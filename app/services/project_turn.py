"""Pin local project context to one interactive turn and recheck before effects."""

from __future__ import annotations

from dataclasses import dataclass

from agents.models.tool_calling import ToolContext
from app.services import project_checkpoints
from app.services.project_guidance import current_guidance
from app.services.project_scope import Project, ProjectError, project_lock


@dataclass(frozen=True)
class ProjectTurn:
    project: Project
    revision: str | None
    prompt: str

    def check_access(self) -> None:
        self.project.check_current()
        current_guidance(self.project, self.revision)

    def context(self) -> str:
        self.project.check_current()
        guidance = current_guidance(self.project, self.revision)
        if not guidance:
            return ""
        with project_lock:
            prefs = self.project.preferences()
            paths = [item.path for item in guidance.relevant(self.prompt)]
            if prefs.last_used != paths:
                prefs.last_used = paths
                self.project.save(prefs)
        return guidance.context(self.prompt)


def begin_project_turn(context: ToolContext, prompt: str, *, editing: bool) -> ProjectTurn | None:
    if (
        not context.local_operator
        or not context.chat_id
        or not context.workspace_root
        or "tools.manage" not in context.operator_capabilities
    ):
        return None
    with project_lock:
        project = Project.current(context.workspace_id, context.chat_id)
        if project.root != context.workspace_root:
            raise ProjectError("The active project changed.")
        prefs = project.preferences()
        revision = prefs.trusted_revision
        try:
            current_guidance(project, revision)
        except ProjectError:
            # Continue without guidance when the reviewed version has gone stale.
            prefs.trusted_revision = revision = None
            prefs.last_used = []
            project.save(prefs)
        if editing:
            project_checkpoints.begin(project, context.run_id, prefs.covered)
        return ProjectTurn(project, revision, prompt)
