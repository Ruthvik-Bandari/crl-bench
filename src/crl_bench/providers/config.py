"""Validated model configuration (``configs/models.yaml``).

Only the *name* of the API-key environment variable is stored, never its value.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Final, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from crl_bench.providers.base import ProviderError

DEFAULT_MODELS_PATH: Final = Path("configs/models.yaml")


class ModelParams(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    temperature: float = 0.0
    max_tokens: int = Field(default=4096, gt=0)
    seed: int | None = None


class ModelConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    name: str = Field(min_length=1)
    provider: Literal["openai_compatible"]
    base_url: str = Field(min_length=1)
    model: str = Field(min_length=1)
    api_key_env: str | None = None
    params: ModelParams = ModelParams()
    timeout_s: float = Field(default=300.0, gt=0)
    max_retries: int = Field(default=2, ge=0)
    supports_json_schema: bool = False
    # How to pin the weights' identity: "ollama_digest" reads the digest from /api/tags.
    version_probe: Literal["ollama_digest"] | None = None
    # Explicit revision (e.g. a HF commit on vLLM); used when there is no probe.
    revision: str | None = None
    # Server-side context window in tokens (e.g. the Ollama num_ctx); None means unchecked.
    context_window: int | None = Field(default=None, gt=0)
    # Output budget per task (keys T1, T2: T2 covers the T2+T3 call); a missing key falls back to
    # params.max_tokens. Input limit = context_window - the task's budget.
    task_max_tokens: dict[str, int] = Field(default_factory=dict)
    # USD per million tokens; None means a local model, costing 0.0.
    price_in_per_mtok: float | None = Field(default=None, ge=0)
    price_out_per_mtok: float | None = Field(default=None, ge=0)

    def resolve_api_key(self) -> str | None:
        """Read the key from the named env var. Raises without echoing any value."""
        if self.api_key_env is None:
            return None
        value = os.environ.get(self.api_key_env)
        if not value:
            raise ProviderError(
                f"model {self.name!r}: environment variable {self.api_key_env} is not set"
            )
        return value


def load_models(path: Path) -> dict[str, ModelConfig]:
    """Load ``models.yaml`` (a mapping of alias -> entry) with ``yaml.safe_load`` only."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:  # one line, never the offending value
        raise ProviderError(
            f"{path}: invalid YAML ({getattr(exc, 'problem', None) or 'syntax'})"
        ) from None
    if not isinstance(raw, dict):
        raise ProviderError(f"{path}: expected a mapping of model aliases")
    models: dict[str, ModelConfig] = {}
    for alias, entry in raw.items():
        if not isinstance(entry, dict):
            raise ProviderError(f"{path}: entry {alias!r} must be a mapping")
        try:
            models[str(alias)] = ModelConfig.model_validate({"name": alias, **entry})
        except ValidationError as exc:
            # Never echo input values: a misplaced secret must not reach an error message.
            problems = "; ".join(
                f"{'.'.join(map(str, e['loc']))}: {e['msg']}"
                for e in exc.errors(include_input=False, include_url=False)
            )
            raise ProviderError(f"{path}: invalid entry {alias!r}: {problems}") from exc
    return models
