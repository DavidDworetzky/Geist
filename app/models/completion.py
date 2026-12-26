from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator

from agents.agent_type import AgentType
from app.schemas.run_options import RunOptions
from app.schemas.user_skill import SkillPin


class VisionPreflight(BaseModel):
    agent_type: AgentType | None = AgentType.LLAMA
    chat_id: int | None = Field(default=None, gt=0, le=2**63 - 1)
    image_ids: list[str] = Field(default_factory=list)
    temporary_images: bool = False


class CompleteTextParams(BaseModel):
    # Set by the authenticated request boundary. Never accept locality from JSON.
    _local_operator: bool = PrivateAttr(default=False)
    _vision_operator: str = PrivateAttr(default="")
    _attachments: tuple = PrivateAttr(default=())
    prompt: str
    images: list[str] = Field(default_factory=list, repr=False)
    image_ids: list[str] = Field(default_factory=list)
    image_consent: str | None = Field(default=None, repr=False)
    temporary_images: bool = False
    max_tokens: int = 16
    n: int = 1
    stop: list[str] | None = None
    temperature: float = 1.0
    top_p: float = 1
    frequency_penalty: float = 0
    presence_penalty: float = 0
    echo: bool = False
    best_of: int | None = None
    prompt_tokens: list[int] | None = None
    response_format: str = "text"
    # more completion params for LLMs
    agent_type: AgentType | None = AgentType.LLAMA
    # Existing non-streaming API clients retain text-only behavior unless they
    # explicitly opt into the native model/tool loop.
    enable_tools: bool = False
    # Agentic mode lets the executor plan, act, wait for input, and complete.
    agentic_mode: bool | None = None
    memory_enabled: bool = True
    memory_mode: str = "public"
    folder_id: int | None = None
    workspace_root: str | None = None
    run_options: RunOptions = Field(default_factory=RunOptions)
    skills: list[SkillPin] = Field(default_factory=list, max_length=8)


class SideConversationTurn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user: str = Field(max_length=2048)
    ai: str = Field(max_length=2048)


class SideConversationParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(min_length=1, max_length=20_000)
    context: list[SideConversationTurn] = Field(default_factory=list, max_length=8)
    local_only: bool = False
    source_chat_id: int | None = Field(default=None, gt=0, le=2**63 - 1, strict=True)

    @field_validator("prompt")
    @classmethod
    def nonempty_prompt(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Side question must not be blank")
        return value.strip()


class InitializeAgentParams(BaseModel):
    prompt: str
    agent_type: str | None = None


class ToolApprovalParams(BaseModel):
    call_id: str
    decision: Literal["approve", "session", "always", "deny"]


class ToolToggleParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool


class FileRevertParams(BaseModel):
    call_id: str | None = None
    force: bool = False


class RunInstructionParams(BaseModel):
    instruction_id: str = Field(min_length=1, max_length=80)
    text: str = Field(min_length=1, max_length=20_000)

    @field_validator("text")
    @classmethod
    def nonempty_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Instruction must not be blank")
        return value.strip()
