"""OpenAI-compatible chat provider (Ollama, vLLM, hosted APIs) on the official SDK.

Retries (429, 5xx, timeouts, connection errors, with backoff) are delegated to the SDK's
``max_retries``; other 4xx responses raise immediately.
"""

from __future__ import annotations

import time
from typing import Any

import httpx2 as httpx
import openai

from crl_bench.providers.base import ChatRequest, ChatResponse, ProviderError, ProviderTimeout
from crl_bench.providers.config import ModelConfig

_NO_KEY = "not-needed"  # the SDK requires a non-empty key; local servers ignore it


class OpenAICompatibleProvider:
    def __init__(self, config: ModelConfig, *, http_client: httpx.Client | None = None) -> None:
        self._config = config
        self._key = config.resolve_api_key()
        self._client = openai.OpenAI(
            base_url=config.base_url,
            api_key=self._key or _NO_KEY,
            http_client=http_client,
            timeout=config.timeout_s,
            max_retries=config.max_retries,
        )
        self.served_model_id: str | None = None

    def __repr__(self) -> str:
        return f"OpenAICompatibleProvider(name={self._config.name!r})"

    def _scrub(self, text: str) -> str:
        return text.replace(self._key, "***") if self._key else text

    def _body(self, req: ChatRequest) -> dict[str, Any]:
        params = {**self._config.params.model_dump(exclude_none=True), **req.params}
        response_format: dict[str, Any]
        if req.json_schema is not None and self._config.supports_json_schema:
            response_format = {
                "type": "json_schema",
                "json_schema": {"name": "response", "schema": req.json_schema, "strict": True},
            }
        else:
            response_format = {"type": "json_object"}
        return {
            "model": self._config.model,
            "messages": [
                {"role": "system", "content": req.system},
                {"role": "user", "content": req.user},
            ],
            "response_format": response_format,
            **params,
        }

    def complete(self, req: ChatRequest) -> ChatResponse:
        started = time.monotonic()
        try:
            resp = self._client.chat.completions.create(**self._body(req))
        except openai.APITimeoutError as exc:
            raise ProviderTimeout(
                f"{self._config.name}: timed out after {self._config.timeout_s}s"
            ) from exc
        except openai.APIStatusError as exc:
            raise ProviderError(
                self._scrub(f"{self._config.name}: HTTP {exc.status_code}: {exc.message}")
            ) from exc
        except openai.APIError as exc:
            raise ProviderError(self._scrub(f"{self._config.name}: {exc.message}")) from exc
        latency = time.monotonic() - started
        if not resp.choices:
            raise ProviderError(f"{self._config.name}: response has no choices")
        choice = resp.choices[0]
        version = resp.model
        if resp.system_fingerprint:
            version = f"{version}@{resp.system_fingerprint}"
        usage = resp.usage
        return ChatResponse(
            text=choice.message.content or "",
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
            model_version=version,
            latency_s=latency,
            finish_reason=choice.finish_reason,
        )

    def resolve_model_version(self) -> str:
        """Query ``GET {base_url}/models`` once and record the served model id."""
        if self.served_model_id is not None:
            return self.served_model_id
        try:
            ids = [m.id for m in self._client.models.list()]
        except openai.APITimeoutError as exc:
            raise ProviderTimeout(f"{self._config.name}: /models timed out") from exc
        except openai.APIError as exc:
            raise ProviderError(
                self._scrub(f"{self._config.name}: /models: {exc.message}")
            ) from exc
        if self._config.model not in ids:
            raise ProviderError(
                f"{self._config.name}: server does not serve {self._config.model!r} (has {ids})"
            )
        self.served_model_id = self._config.model
        return self.served_model_id
