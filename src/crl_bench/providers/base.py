"""Provider protocol, request/response models, and typed errors."""

from __future__ import annotations

from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict


class ProviderError(Exception):
    """A model call failed (bad request, auth, server error, unreachable, bad response)."""


class ProviderTimeout(ProviderError):  # noqa: N818 - named in the plan
    """A model call timed out after all retries."""


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ChatRequest(_Frozen):
    system: str
    user: str
    json_schema: dict[str, Any] | None = None
    params: dict[str, Any] = {}


class ChatResponse(_Frozen):
    text: str
    input_tokens: int
    output_tokens: int
    model_version: str
    latency_s: float
    finish_reason: str | None
    refusal: str | None = None


class Provider(Protocol):
    def resolve_model_version(self) -> str:
        """Pin the served model's identity (e.g. ``model@sha256:<digest>``); raise if unable."""
        ...

    def complete(self, req: ChatRequest) -> ChatResponse: ...
