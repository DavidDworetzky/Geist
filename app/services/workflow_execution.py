"""Workflow execution engine and step processors."""

import json
from abc import ABC, abstractmethod
from typing import Any

from app.models.database.workflow import (
    Workflow,
    WorkflowRun,
    WorkflowRunStatus,
    WorkflowStep,
    WorkflowStepType,
    create_workflow_run,
    create_workflow_step_result,
    update_workflow_run_status,
    update_workflow_step_result,
)


class StepProcessor(ABC):
    """Abstract base class for workflow step processors."""

    @abstractmethod
    def process(self, step: WorkflowStep, input_data: dict[str, Any]) -> dict[str, Any]:
        """Process a workflow step.

        Args:
            step: The workflow step to process
            input_data: Input data for the step

        Returns:
            Dict containing the output data from the step

        Raises:
            Exception: If step processing fails
        """
        pass


class TriggerProcessor(StepProcessor):
    """Processes TRIGGER steps that start workflows."""

    def process(self, step: WorkflowStep, input_data: dict[str, Any]) -> dict[str, Any]:
        """Process a trigger step."""
        try:
            command_config = {}
            if step.command_str:
                try:
                    command_config = json.loads(step.command_str)
                except json.JSONDecodeError:
                    command_config = {"instruction": step.command_str}

            return {
                "data": input_data,
                "trigger_config": command_config,
                "step_name": step.step_name
            }
        except Exception as e:
            raise Exception(f"Trigger step '{step.step_name}' failed: {str(e)}") from e


class FunctionalProcessor(StepProcessor):
    """Processes MAP, FILTER, REDUCE, and EXPAND steps using functional operations."""

    def process(self, step: WorkflowStep, input_data: dict[str, Any]) -> dict[str, Any]:
        """Process a functional step (map, filter, reduce, expand)."""
        try:
            command_config = {}
            if step.command_str:
                try:
                    command_config = json.loads(step.command_str)
                except json.JSONDecodeError:
                    # If not JSON, treat as lambda expression
                    command_config = {"expression": step.command_str}

            data = input_data.get("data", input_data)

            try:
                step_type = WorkflowStepType(step.step_type)
            except ValueError:
                raise Exception(f"Unsupported functional step type: {step.step_type}") from None

            if step_type == WorkflowStepType.MAP:
                result = self._process_map(data, command_config)
            elif step_type == WorkflowStepType.FILTER:
                result = self._process_filter(data, command_config)
            elif step_type == WorkflowStepType.REDUCE:
                result = self._process_reduce(data, command_config)
            elif step_type == WorkflowStepType.EXPAND:
                result = self._process_expand(data, command_config)
            else:
                raise Exception(f"Unsupported functional step type: {step.step_type}")

            return {
                "data": result,
                "step_name": step.step_name,
                "operation_applied": command_config
            }
        except Exception as e:
            raise Exception(f"Functional step '{step.step_name}' failed: {str(e)}") from e

    def _process_map(self, data: Any, config: dict[str, Any]) -> Any:
        """Process map operation."""
        if not isinstance(data, list):
            return data

        # Simple field mapping
        if "field_mapping" in config:
            return [
                {config["field_mapping"].get(k, k): v for k, v in item.items()}
                if isinstance(item, dict) else item
                for item in data
            ]

        # Lambda-style expression (simplified)
        if "expression" in config:
            expr = config["expression"]
            # For safety, only allow simple field access
            if expr.startswith("x."):
                field = expr[2:]
                return [item.get(field) if isinstance(item, dict) else item for item in data]

        return data

    def _process_filter(self, data: Any, config: dict[str, Any]) -> Any:
        """Process filter operation."""
        if not isinstance(data, list):
            return data

        if "condition" in config:
            condition = config["condition"]
            if "field" in condition and "value" in condition:
                return [
                    item for item in data
                    if isinstance(item, dict) and item.get(condition["field"]) == condition["value"]
                ]

        # Lambda-style expression (simplified)
        if "expression" in config:
            expr = config["expression"]
            # For safety, only allow simple comparisons
            if "==" in expr:
                field, value = expr.split("==")
                field = field.strip().replace("x.", "")
                value = value.strip().strip("'\"")
                return [
                    item for item in data
                    if isinstance(item, dict) and str(item.get(field)) == value
                ]

        return data

    def _process_reduce(self, data: Any, config: dict[str, Any]) -> Any:
        """Process reduce operation."""
        if not isinstance(data, list):
            return data

        if "operation" in config:
            op = config["operation"]
            if op == "count":
                return len(data)
            elif op == "sum" and "field" in config:
                field = config["field"]
                return sum(
                    item.get(field, 0) for item in data
                    if isinstance(item, dict) and isinstance(item.get(field), int | float)
                )
            elif op == "max" and "field" in config:
                field = config["field"]
                values = [value for item in data if isinstance(item, dict)
                          if (value := item.get(field)) is not None]
                return max(values) if values else None
            elif op == "min" and "field" in config:
                field = config["field"]
                values = [value for item in data if isinstance(item, dict)
                          if (value := item.get(field)) is not None]
                return min(values) if values else None

        # Default to count
        return len(data)

    def _process_expand(self, data: Any, config: dict[str, Any]) -> Any:
        """Process expand operation."""
        if not isinstance(data, dict):
            return data

        if "field" in config:
            field = config["field"]
            if field in data and isinstance(data[field], list):
                return [
                    {**data, field: item} for item in data[field]
                ]

        return data


class CustomProcessor(StepProcessor):
    """Processes CUSTOM steps that execute custom code."""

    def process(self, step: WorkflowStep, input_data: dict[str, Any]) -> dict[str, Any]:
        """Process a custom step."""
        try:
            command_config = {}
            if step.command_str:
                try:
                    command_config = json.loads(step.command_str)
                except json.JSONDecodeError:
                    command_config = {"code": step.command_str}

            data = input_data.get("data", input_data)

            # Simple example: if the command is a basic transformation
            if "message" in command_config:
                result = {
                    "original_data": data,
                    "custom_message": command_config["message"],
                    "processed_at": "custom_step"
                }
            else:
                result = data

            return {
                "data": result,
                "step_name": step.step_name,
                "custom_config": command_config
            }
        except Exception as e:
            raise Exception(f"Custom step '{step.step_name}' failed: {str(e)}") from e


class UnsupportedWorkflowError(ValueError):
    """A draft that must be edited before a run can be started."""


class WorkflowExecutor:
    """Synchronous workflow execution engine."""

    def __init__(self):
        functional_processor = FunctionalProcessor()
        self.processors = {
            WorkflowStepType.TRIGGER: TriggerProcessor(),
            WorkflowStepType.MAP: functional_processor,
            WorkflowStepType.FILTER: functional_processor,
            WorkflowStepType.REDUCE: functional_processor,
            WorkflowStepType.EXPAND: functional_processor,
            WorkflowStepType.CUSTOM: CustomProcessor(),
        }

    def validate(self, workflow: Workflow) -> None:
        """Check every step before queue admission or any processor side effects."""
        if not workflow.steps:
            raise UnsupportedWorkflowError("Workflow has no steps to execute")
        supported = {kind.value for kind in self.processors}
        blocked = [
            f"{step.step_name} ({step.step_type})"
            for step in workflow.steps
            if step.step_type not in supported
        ]
        if blocked:
            raise UnsupportedWorkflowError(
                "Execution is unavailable for " + ", ".join(blocked)
                + ". Change or remove these steps before running."
            )

    def execute_workflow(self, workflow: Workflow, user_id: int, input_data: dict[str, Any] | None = None) -> WorkflowRun:
        """Execute a workflow synchronously."""
        self.validate(workflow)
        run = create_workflow_run(workflow.workflow_id, user_id, input_data)

        try:
            # Sort steps by display position (simple ordering for now)
            sorted_steps = sorted(workflow.steps, key=lambda s: (s.display_y or 0, s.display_x or 0, s.step_id))

            # Execute each step in sequence
            current_data = input_data or {}

            for step in sorted_steps:
                step_result = create_workflow_step_result(run.run_id, step.step_id, current_data)
                try:
                    processor = self.processors[WorkflowStepType(step.step_type)]
                    current_data = processor.process(step, current_data)
                    update_workflow_step_result(
                        step_result.result_id, WorkflowRunStatus.COMPLETED, current_data
                    )
                except Exception as e:
                    # Update step result with error
                    update_workflow_step_result(
                        step_result.result_id,
                        WorkflowRunStatus.FAILED,
                        error_message=str(e)
                    )
                    raise

            completed = update_workflow_run_status(
                run.run_id,
                WorkflowRunStatus.COMPLETED,
                output_data=current_data
            )

            if completed is None:
                raise RuntimeError('Workflow run disappeared before completion')
            return completed

        except Exception as e:
            # Update workflow run as failed
            update_workflow_run_status(
                run.run_id,
                WorkflowRunStatus.FAILED,
                error_message=str(e)
            )
            raise
