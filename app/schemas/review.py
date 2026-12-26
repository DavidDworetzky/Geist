"""A review contains selected visible excerpts and no executable conversation state."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)


Identifier = Annotated[str, StringConstraints(pattern="^[a-f0-9]{32}$")]
Question = Annotated[str, StringConstraints(min_length=1, max_length=800)]
Quote = Annotated[str, StringConstraints(min_length=4, max_length=400)]


class ReviewSource(StrictModel):
    key: Identifier
    label: str
    text: str
    truncated: bool


class ReviewRoute(StrictModel):
    key: Identifier
    mode: Literal["local", "online"]
    provider: str
    model: str


class ReviewOptions(StrictModel):
    sources: list[ReviewSource]
    routes: list[ReviewRoute]
    tools: list[str]
    root: str | None


class ReviewRequest(StrictModel):
    sources: list[Identifier] = Field(min_length=1, max_length=8)
    route: Identifier
    confirm_online: bool = False
    questions: list[Question] = Field(min_length=1, max_length=3)
    tools: list[str] = Field(default_factory=list, max_length=6)
    root: str | None = Field(default=None, max_length=4096)
    timeout_seconds: int = Field(default=120, ge=5, le=600)
    parallel: bool = False

    @model_validator(mode="after")
    def unique_items(self) -> "ReviewRequest":
        for values in (self.questions, self.sources, self.tools):
            if len(set(values)) != len(values):
                raise ValueError("Review selections must be unique.")
        return self


class Finding(StrictModel):
    severity: Literal["low", "medium", "high"]
    detail: str = Field(min_length=1, max_length=600)
    quote: Quote
    recommendation: str = Field(min_length=1, max_length=600)


class ReviewReply(StrictModel):
    summary: str = Field(min_length=1, max_length=1000)
    evidence: Quote
    findings: list[Finding] = Field(max_length=6)


class ReviewedFinding(Finding):
    source: str


class ReviewReport(StrictModel):
    question: str
    summary: str
    evidence: str
    source: str
    findings: list[ReviewedFinding]
