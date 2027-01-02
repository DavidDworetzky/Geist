"""
LocalAgent implementation for running local inference models.
"""

import logging
from collections.abc import Iterator
from threading import Event
from typing import Any, Literal

from agents.agent_context import AgentContext
from agents.architectures import get_runner
from agents.architectures.base_runner import BaseRunner, GenerationConfig
from agents.architectures.registry import ensure_runners_registered
from agents.base_agent import BaseAgent
from agents.model_load_errors import ModelMemoryError
from agents.model_load_status import model_load_status_registry
from agents.models.llama_completion import LlamaCompletion
from agents.models.tool_calling import (
    ChatMessage,
    ModelEvent,
    ModelRequestConfig,
    ModelTurn,
    ToolDefinition,
)
from agents.tool_calling import ToolCompletion, run_prompt_tool_call


logger = logging.getLogger(__name__)

SYSTEM_PROMPT = "You are an agent looking to complete tasks for individuals. You will be given context about the world, the task and functions you can call. Take the most direct and thorough way of satisfying these constraints."


class LocalAgent(BaseAgent):
    """
    Local agent implementation that uses pluggable runners for inference.
    """

    # Local runners have different chat templates. Until a runner explicitly
    # implements native tools, the orchestrator deliberately advertises none.
    supports_native_tool_calling = False
    supports_cancellation = True

    def __init__(
        self,
        agent_context: AgentContext,
        model_id: str,
        runner_type: str = "mlx_llama",
        device_config: dict[str, Any] | None = None,
        generation_config: dict[str, Any] | None = None,
        as_subprocess: bool = False,
    ):
        """
        Initialize LocalAgent with specified runner.

        Args:
            agent_context: Agent context object
            model_id: Model identifier to load
            runner_type: Type of runner to use (default: "mlx_llama")
            device_config: Optional device configuration
            generation_config: Optional default generation parameters
            as_subprocess: Whether to run as subprocess
        """
        super().__init__(agent_context, as_subprocess)

        self.model_id = model_id
        self.runner_type = runner_type
        self.device_config = device_config or {}
        self.generation_config = generation_config or {}
        self.runner: BaseRunner | None = None
        # Initialize the runner
        self._initialize_runner()

    def _initialize_runner(self) -> None:
        """Initialize the specified runner."""
        # Ensure runners are registered before trying to use them
        ensure_runners_registered()

        runner_class = get_runner(self.runner_type)
        if not runner_class:
            raise ValueError(f"Unknown runner type: {self.runner_type}")

        self.logger.info(f"Initializing {self.runner_type} runner with model: {self.model_id}")
        runner = runner_class()
        model_load_status_registry.mark_loading(
            self.model_id,
            f"Loading model with the {self.runner_type} runtime.",
        )
        try:
            runner.load(self.model_id, self.device_config)
        except Exception as error:
            model_load_status_registry.mark_failed(
                self.model_id,
                f"Model failed to load: {error}",
                error_code=error.code if isinstance(error, ModelMemoryError) else None,
                can_offload_to_system_ram=(
                    isinstance(error, ModelMemoryError) and error.can_offload_to_system_ram
                ),
            )
            raise
        self.runner = runner
        self.supports_native_tool_calling = bool(
            getattr(runner, "supports_native_tool_calling", False)
        )
        model_load_status_registry.mark_ready(self.model_id)

    def runtime_selection(
        self,
    ) -> tuple[Literal["cpu", "gpu"], tuple[str, ...]] | None:
        """Return a managed llama.cpp selection suitable for workspace-wide persistence."""

        if self.runner_type != "llama_server" or self.runner is None:
            return None
        if getattr(self.runner, "model_specific_placement", False) is True:
            return None
        backend = getattr(self.runner, "effective_backend", None)
        if backend not in {"cpu", "gpu"}:
            return None
        device_ids = tuple(getattr(self.runner, "effective_device_ids", ()))
        return backend, device_ids

    def runtime_selection_detection_error(self) -> str | None:
        """Return the discovery error attached to this exact runtime selection."""

        if self.runner_type != "llama_server" or self.runner is None:
            return None
        error = getattr(self.runner, "selection_detection_error", None)
        return error if isinstance(error, str) else None

    def _create_generation_config(
        self,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        frequency_penalty: float | None = None,
        presence_penalty: float | None = None,
        stop: str | list[str] | None = None,
    ) -> GenerationConfig:
        """Create generation config with defaults from agent context."""
        params = self._resolve_generation_params(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            frequency_penalty=frequency_penalty,
            presence_penalty=presence_penalty,
        )
        return GenerationConfig(
            max_tokens=params.max_tokens,
            temperature=params.temperature,
            top_p=params.top_p,
            frequency_penalty=params.frequency_penalty,
            presence_penalty=params.presence_penalty,
            stop=stop,
        )

    def complete_text(
        self,
        prompt: str,
        max_tokens: int | None = None,
        n: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        frequency_penalty: float | None = None,
        presence_penalty: float | None = None,
        stop: str | list[str] | None = None,
        echo: bool = False,
        best_of: int | None = None,
        prompt_tokens: list[int] | None = None,
        response_format: str = "text",
        system_prompt: str | None = None,
        chat_id: int | None = None,
    ):
        """Complete text using the local runner."""
        if not self.runner:
            raise RuntimeError("Runner not initialized")

        if not system_prompt:
            system_prompt = SYSTEM_PROMPT

        # Create generation config
        gen_config = self._create_generation_config(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            frequency_penalty=frequency_penalty,
            presence_penalty=presence_penalty,
            stop=stop,
        )

        # Generate completion using runner
        completion_result = self.runner.complete(
            system_prompt=system_prompt, user_prompt=prompt, generation_config=gen_config
        )

        # Convert to LlamaCompletion format for compatibility
        completion = LlamaCompletion.from_dict(completion_result)

        # Add to chat history
        ai_message = completion.get_assistant_content()
        chat_history = self._agent_context._add_to_chat_history(
            user_message=prompt, ai_message=ai_message, chat_id=chat_id
        )

        completion.chat_id = chat_history.chat_session_id
        return completion

    def _complete_raw(
        self,
        prompt: str,
        system_prompt: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> str:
        """
        Single completion returning plain text, without chat-history side effects.
        Used for tool-call loops so intermediate attempts don't pollute history.
        """
        if not self.runner:
            raise RuntimeError("Runner not initialized")
        gen_config = self._create_generation_config(max_tokens=max_tokens, temperature=temperature)
        completion_result = self.runner.complete(
            system_prompt=system_prompt or SYSTEM_PROMPT,
            user_prompt=prompt,
            generation_config=gen_config,
        )
        completion = LlamaCompletion.from_dict(completion_result)
        return next((msg.content for msg in completion.messages if msg.role == "assistant"), "")

    def complete_with_tools(
        self,
        prompt: str,
        system_prompt: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        max_tool_iterations: int = 3,
        chat_id: int | None = None,
    ) -> ToolCompletion:
        """
        Tool-augmented completion for local models via schema-grounded prompting.

        Local models keep the reflection-based function visibility: adapter
        actions are reflected into JSON schemas and rendered into the prompt.
        Robustness comes from tolerant JSON extraction, schema validation with
        type coercion, and validation-error feedback on retries.
        """
        result = run_prompt_tool_call(
            complete_fn=lambda task, system: self._complete_raw(
                task, system_prompt or system, max_tokens=max_tokens, temperature=temperature
            ),
            schemas=self._agent_context.get_tool_schemas(),
            dispatcher=self._agent_context.get_tool_dispatcher(),
            task_prompt=prompt,
            max_attempts=max_tool_iterations,
        )
        if chat_id is not None:
            try:
                self._agent_context._add_to_chat_history(
                    user_message=prompt, ai_message=result.to_content(), chat_id=chat_id
                )
            except Exception as e:
                self.logger.warning(f"Failed to record tool completion in chat history: {e}")
        return ToolCompletion(
            content=result.to_content(),
            tool_results=[result],
            iterations=1,
            used_native_tools=False,
        )

    def stream_complete_text(
        self,
        prompt: str,
        max_tokens: int | None = None,
        n: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        frequency_penalty: float | None = None,
        presence_penalty: float | None = None,
        stop: str | list[str] | None = None,
        echo: bool = False,
        best_of: int | None = None,
        prompt_tokens: list[int] | None = None,
        response_format: str = "text",
        system_prompt: str | None = None,
        chat_id: int | None = None,
    ):
        """Stream text completion - delegates to complete_text for now."""
        return self.complete_text(
            prompt=prompt,
            max_tokens=max_tokens,
            n=n,
            temperature=temperature,
            top_p=top_p,
            frequency_penalty=frequency_penalty,
            presence_penalty=presence_penalty,
            stop=stop,
            echo=echo,
            best_of=best_of,
            prompt_tokens=prompt_tokens,
            response_format=response_format,
            system_prompt=system_prompt,
            chat_id=chat_id,
        )

    def vision_ready(self) -> bool:
        """Check the loaded implementation, including the selected artifact."""
        return getattr(self.runner, "supports_vision", False) is True

    def stream_model_turn(
        self,
        messages: list[ChatMessage],
        tools: list[ToolDefinition],
        config: ModelRequestConfig,
        *,
        cancellation: Event | None = None,
    ) -> Iterator[ModelEvent]:
        """Run a persistence-free local turn through the selected runner."""
        if cancellation is not None and cancellation.is_set():
            return
        if not self.runner:
            raise RuntimeError("Runner not initialized")
        for message in messages:
            images = message.images
            if not images:
                continue
            if not self.vision_ready():
                raise ValueError("Select an installed vision-capable chat model for screenshots")
            if message.role != "user" or any(
                not data.startswith(("data:image/png;base64,", "data:image/jpeg;base64,"))
                for data in images
            ):
                raise ValueError("Screenshots require inline PNG or JPEG user images")
        if tools and not self.supports_native_tool_calling:
            raise ValueError(f"Runner {self.runner_type} does not support native tool calling")
        native_stream = getattr(self.runner, "stream_model_turn", None)
        if callable(native_stream):
            if (
                cancellation is not None
                and getattr(self.runner, "supports_cancellation", False) is True
            ):
                yield from native_stream(messages, tools, config, cancellation=cancellation)
            else:
                yield from native_stream(messages, tools, config)
            return

        generation_config = GenerationConfig(
            max_tokens=config.max_tokens,
            temperature=config.temperature,
            top_p=config.top_p,
            frequency_penalty=config.frequency_penalty,
            presence_penalty=config.presence_penalty,
            stop=config.stop,
        )
        structured_messages = [
            {"role": message.role, "content": message.content} for message in messages
        ]
        complete_messages = getattr(self.runner, "complete_messages", None)
        if complete_messages is None:
            result = BaseRunner.complete_messages(
                self.runner,
                structured_messages,
                generation_config,
            )
        else:
            result = complete_messages(structured_messages, generation_config)
        completion = LlamaCompletion.from_dict(result)
        text = next(
            (message.content for message in completion.messages if message.role == "assistant"),
            "",
        )
        if text:
            yield ModelEvent.text_delta(text)
        yield ModelEvent.turn_complete(ModelTurn(text=text, finish_reason="stop"))

    def complete_audio(
        self,
        audio_file,
        max_tokens: int | None = 16,
        n: int | None = 1,
        temperature: float | None = 1.0,
        top_p: float | None = 1,
        frequency_penalty: float | None = 0,
        presence_penalty: float | None = 0,
        stop: str | list[str] | None = None,
        echo: bool = False,
        best_of: int | None = None,
        prompt_tokens: list[int] | None = None,
        response_format: str = "text",
        system_prompt: str | None = None,
        chat_id: int | None = None,
    ):
        """Audio completion not implemented for LocalAgent."""
        self.logger.warning("Audio completion not implemented for LocalAgent")
        raise NotImplementedError("Audio completion not supported for LocalAgent")

    def connect_realtime_audio(self):
        """Real-time audio not implemented for LocalAgent."""
        self.logger.warning("Real-time audio not implemented for LocalAgent")
        raise NotImplementedError("Real-time audio not supported for LocalAgent")

    def _cleanup_resources(self):
        """Release the model runner."""
        if self.runner:
            self.runner.cleanup()
