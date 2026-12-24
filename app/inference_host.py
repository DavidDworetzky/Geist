"""Inference-only ASGI application. This module must work without the Geist database."""

from __future__ import annotations

import dataclasses
import json
import logging
import secrets
import threading
from collections.abc import Callable
from contextlib import aclosing, asynccontextmanager
from typing import TYPE_CHECKING, Any, Literal

import anyio
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from agents.models.tool_calling import ChatMessage, ModelEvent, ModelRequestConfig, ToolCall


logger = logging.getLogger(__name__)


if TYPE_CHECKING:
    from agents.architectures.llama_server_runner import LlamaServerRunner
    from agents.architectures.mlx_llama_runner import MLXLlamaRunner


class FunctionSchema(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    description: str = ""
    parameters: dict[str, Any] = Field(default_factory=dict)


class WireTool(BaseModel):
    type: Literal["function"]
    function: FunctionSchema

    @property
    def name(self) -> str:
        return self.function.name

    def to_openai(self, provider_name: str | None = None) -> dict:
        function = self.function.model_dump()
        function["name"] = provider_name or self.name
        return {"type": "function", "function": function}


class FunctionCall(BaseModel):
    name: str
    arguments: str


class WireCall(BaseModel):
    id: str
    type: Literal["function"]
    function: FunctionCall


class WireMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = None
    name: str | None = None
    tool_calls: list[WireCall] = Field(default_factory=list)
    tool_call_id: str | None = None

    def message(self) -> ChatMessage:
        calls = []
        for call in self.tool_calls:
            raw_arguments = call.function.arguments.strip()
            arguments = json.loads(raw_arguments) if raw_arguments else {}
            if not isinstance(arguments, dict):
                raise ValueError("Invalid tool arguments")
            calls.append(ToolCall(call.id, call.function.name, arguments))
        return ChatMessage(self.role, self.content, calls, self.tool_call_id, self.name)


class Completion(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    model: str
    messages: list[WireMessage] = Field(min_length=1, max_length=2048)
    tools: list[WireTool] = Field(default_factory=list, max_length=256)
    tool_choice: Literal["auto"] = "auto"
    n: Literal[1] = 1
    stream: bool = False
    max_tokens: int = Field(default=1024, ge=1, le=131072)
    temperature: float = Field(default=1, ge=0, le=2)
    top_p: float = Field(default=1, ge=0, le=1)
    frequency_penalty: float = 0
    presence_penalty: float = 0
    stop: list[str] | str | None = None


class InferenceModel:
    def __init__(self, reference: str, hardware: dict | None = None):
        from app.services.local_models import get_local_model_manager

        self.hardware = hardware or {}
        self.manager = get_local_model_manager()
        self.artifact, self.path = self.manager.require_installed(reference)
        self.model_id = self.artifact.model_id
        self.runner: LlamaServerRunner | MLXLlamaRunner | None = None
        self.load()

    def load(self) -> None:
        if self.runner is not None:
            return
        runner: LlamaServerRunner | MLXLlamaRunner
        if self.artifact.backend == "llama_server":
            from agents.architectures.llama_server_process import LlamaServerManager
            from agents.architectures.llama_server_runner import LlamaServerRunner

            runner = LlamaServerRunner(
                model_manager=self.manager, server_manager=LlamaServerManager(private_output=True)
            )
            config = {"artifact_id": self.artifact.id, **self.hardware}
        elif self.artifact.backend == "mlx_llama":
            from agents.architectures.mlx_llama_runner import MLXLlamaRunner

            runner = MLXLlamaRunner()
            config = {"weights_dir": str(self.path), "implementation": "mlx_lm"}
        else:
            raise ValueError("This installed model does not support hosting")
        try:
            runner.load(self.model_id, config)
        except BaseException:
            try:
                runner.cleanup()
            except Exception:
                logger.exception("Runner cleanup failed after load error")
            raise
        self.runner = runner
        self.supports_tools = runner.supports_native_tool_calling

    def events(self, messages, tools, config):
        self.load()
        assert self.runner is not None
        try:
            yield from self.runner.stream_model_turn(messages, tools, config)
        finally:
            # Tear down native KV caches before another client's request.
            self.close()

    def close(self) -> None:
        runner, self.runner = self.runner, None
        if runner is not None:
            try:
                runner.cleanup()
            except Exception:
                logger.exception("Runner cleanup failed")


def create_inference_app(model, authorized: Callable[[str], bool]) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            model.close()

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    busy = threading.Lock()

    app.state.generating = busy.locked

    def authenticate(request: Request):
        scheme, _, token = request.headers.get("authorization", "").partition(" ")
        if scheme.lower() != "bearer" or not token or not authorized(token):
            raise HTTPException(401, "Pairing required or revoked")

    @app.get("/v1/models")
    async def models(request: Request):
        authenticate(request)
        return {
            "object": "list",
            "data": [
                {
                    "id": model.model_id,
                    "object": "model",
                    "capabilities": {"tools": model.supports_tools},
                }
            ],
        }

    @app.post("/v1/chat/completions")
    async def complete(request: Request):
        authenticate(request)
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > 4 * 1024 * 1024:
                raise HTTPException(413, "Request too large")
            body.extend(chunk)
        try:
            spec = Completion.model_validate_json(body)
            messages = [item.message() for item in spec.messages]
        except (ValueError, ValidationError, RecursionError):
            raise HTTPException(400, "Invalid chat completion request") from None
        if spec.model != model.model_id:
            raise HTTPException(404, "Model unavailable")
        if spec.tools and not model.supports_tools:
            raise HTTPException(422, "Model does not support tool calls")
        try:
            config = ModelRequestConfig(
                **spec.model_dump(include=set(ModelRequestConfig.__dataclass_fields__))
            )
            if isinstance(config.stop, str):
                config = dataclasses.replace(config, stop=[config.stop])
        except (TypeError, ValueError):
            raise HTTPException(400, "Invalid chat completion request") from None
        if not busy.acquire(blocking=False):
            raise HTTPException(429, "Host busy")

        try:
            source = model.events(messages, spec.tools, config)
        except BaseException:
            busy.release()
            raise
        request_id = "chatcmpl-" + secrets.token_hex(12)
        end = None

        async def choices():
            try:
                while True:
                    event = await anyio.to_thread.run_sync(next, source, end)
                    if not isinstance(event, ModelEvent):
                        raise RuntimeError("Missing terminal event")
                    if event.kind == "text_delta":
                        yield {"content": event.text}, None
                    elif event.turn is not None:
                        turn = event.turn
                        delta = {}
                        if turn.tool_calls:
                            delta["tool_calls"] = [
                                dict(index=i, **c.to_openai())
                                for i, c in enumerate(turn.tool_calls)
                            ]
                        yield (
                            delta,
                            turn.finish_reason or ("tool_calls" if turn.tool_calls else "stop"),
                        )
                        return
            finally:
                with anyio.CancelScope(shield=True):
                    await anyio.to_thread.run_sync(source.close)

        def envelope(field, content, reason):
            return {
                "id": request_id,
                "model": model.model_id,
                "object": "chat.completion.chunk" if spec.stream else "chat.completion",
                "choices": [{"index": 0, field: content, "finish_reason": reason}],
            }

        if spec.stream:

            async def stream():
                try:
                    async with aclosing(choices()) as events:
                        async for delta, reason in events:
                            yield "data: " + json.dumps(envelope("delta", delta, reason)) + "\n\n"
                except Exception:
                    yield 'data: {"error":{"message":"Generation failed"}}\n\n'
                    return
                yield "data: [DONE]\n\n"

            class TurnStream(StreamingResponse):
                async def __call__(self, scope, receive, send):
                    try:
                        await super().__call__(scope, receive, send)
                    finally:
                        with anyio.CancelScope(shield=True):
                            try:
                                await response_body.aclose()
                            finally:
                                busy.release()

            response_body = stream()
            return TurnStream(response_body, media_type="text/event-stream")

        message: dict[str, Any] = {"role": "assistant", "content": ""}
        reason = None
        try:
            async with aclosing(choices()) as events:
                async for delta, finish_reason in events:
                    reason = finish_reason
                    if await request.is_disconnected():
                        break
                    message["content"] += delta.get("content", "")
                    if "tool_calls" in delta:
                        message["tool_calls"] = [
                            {k: v for k, v in c.items() if k != "index"}
                            for c in delta["tool_calls"]
                        ]
        except Exception:
            raise HTTPException(503, "Generation failed") from None
        finally:
            busy.release()
        return JSONResponse(envelope("message", message, reason))

    return app
