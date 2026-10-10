"""OpenAI-compatible chat provider (Ollama, vLLM, hosted APIs) on the official SDK.

Retries (429, 5xx, timeouts, connection errors, with backoff) are delegated to the SDK's
``max_retries``; other 4xx responses raise immediately.

Errors wrapping SDK exceptions use ``from None`` so request headers (the Authorization
key) are unreachable through ``__cause__``.
"""

from __future__ import annotations

import time
from typing import Any

import httpx2
import openai

from crl_bench.providers.base import ChatRequest, ChatResponse, ProviderError, ProviderTimeout
from crl_bench.providers.config import ModelConfig

_NO_KEY = "not-needed"  # the SDK requires a non-empty key; local servers ignore it
_DIGEST_CHARS = 12


class OpenAICompatibleProvider:
    def __init__(self, config: ModelConfig, *, http_client: httpx2.Client | None = None) -> None:
        self._config = config
        self._key = config.resolve_api_key()
        self._owns_http = http_client is None
        self._http = http_client or httpx2.Client(timeout=config.timeout_s)
        self._client = openai.OpenAI(
            base_url=config.base_url,
            api_key=self._key or _NO_KEY,
            http_client=self._http,
            timeout=config.timeout_s,
            max_retries=config.max_retries,
        )
        self.served_model_id: str | None = None
        self.pinned_version: str | None = None  # digest/revision version, when available
        self.model_digest_full: str | None = None  # full sha256 from /api/tags (Ollama)
        self.server_version: str | None = None  # Ollama /api/version, vLLM /version

    def __repr__(self) -> str:
        return f"OpenAICompatibleProvider(name={self._config.name!r})"

    def __enter__(self) -> OpenAICompatibleProvider:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the http client only if this provider created it (never an injected one)."""
        if self._owns_http:
            self._client.close()  # the SDK closes the http client it was handed
            self._http.close()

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
        if self.served_model_id is None:
            self.resolve_model_version()
        started = time.monotonic()
        try:
            resp = self._client.chat.completions.create(**self._body(req))
        except openai.APITimeoutError:
            raise ProviderTimeout(
                f"{self._config.name}: timed out after {self._config.timeout_s}s"
            ) from None
        except openai.APIStatusError as exc:
            raise ProviderError(
                self._scrub(f"{self._config.name}: HTTP {exc.status_code}: {exc.message}")
            ) from None
        except openai.APIError as exc:
            raise ProviderError(self._scrub(f"{self._config.name}: {exc.message}")) from None
        latency = time.monotonic() - started
        if not resp.choices:
            raise ProviderError(f"{self._config.name}: response has no choices")
        choice = resp.choices[0]
        usage = resp.usage
        return ChatResponse(
            text=choice.message.content or "",
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
            model_version=self._version_for(resp),
            latency_s=latency,
            finish_reason=choice.finish_reason,
            refusal=getattr(choice.message, "refusal", None),
        )

    def _version_for(self, resp: Any) -> str:
        if self.pinned_version is not None:
            return self.pinned_version
        version = str(resp.model)
        if resp.system_fingerprint:
            version = f"{version}@{resp.system_fingerprint}"
        return version

    def resolve_model_version(self) -> str:
        """Pin the model identity once: query the server and record the version.

        ``version_probe="ollama_digest"`` -> ``<model>@sha256:<12 hex>`` from ``/api/tags``.
        Otherwise ``<model>@<revision>`` if configured. With neither, the version is
        ``<response model>@<system_fingerprint>`` (when present), taken per response.
        """
        if self.served_model_id is not None:
            return self.pinned_version or self.served_model_id
        try:
            ids = [m.id for m in self._client.models.list()]
        except openai.APITimeoutError:
            raise ProviderTimeout(f"{self._config.name}: /models timed out") from None
        except openai.APIError as exc:
            raise ProviderError(
                self._scrub(f"{self._config.name}: /models: {exc.message}")
            ) from None
        if self._config.model not in ids:
            raise ProviderError(
                f"{self._config.name}: server does not serve {self._config.model!r} (has {ids})"
            )
        if self._config.version_probe == "ollama_digest":
            self.model_digest_full = self._ollama_digest()
            self.pinned_version = (
                f"{self._config.model}@sha256:{self.model_digest_full[:_DIGEST_CHARS]}"
            )
        elif self._config.revision:
            self.pinned_version = f"{self._config.model}@{self._config.revision}"
        self.server_version = self._server_version()
        self.served_model_id = self._config.model
        return self.pinned_version or self.served_model_id

    def _server_version(self) -> str | None:
        """Best effort: Ollama ``/api/version``, else vLLM ``/version``; None if unavailable."""
        root = self._config.base_url.rstrip("/").removesuffix("/v1")
        headers = {"Authorization": f"Bearer {self._key}"} if self._key else {}
        path = "/api/version" if self._config.version_probe == "ollama_digest" else "/version"
        try:
            r = self._http.get(f"{root}{path}", headers=headers)
            r.raise_for_status()
            version = r.json()["version"]
        except (httpx2.HTTPError, ValueError, KeyError, TypeError):
            return None
        return version if isinstance(version, str) and version else None

    def _ollama_digest(self) -> str:
        root = self._config.base_url.rstrip("/")
        root = root.removesuffix("/v1")
        headers = {"Authorization": f"Bearer {self._key}"} if self._key else {}
        try:
            r = self._http.get(f"{root}/api/tags", headers=headers)
            r.raise_for_status()
            entries = r.json()["models"]
        except httpx2.TimeoutException:
            raise ProviderTimeout(f"{self._config.name}: /api/tags timed out") from None
        except (httpx2.HTTPError, ValueError, KeyError, TypeError):
            raise ProviderError(f"{self._config.name}: /api/tags failed or malformed") from None
        if not isinstance(entries, list):
            raise ProviderError(f"{self._config.name}: /api/tags failed or malformed")
        for entry in entries:
            if not isinstance(entry, dict):
                raise ProviderError(f"{self._config.name}: /api/tags failed or malformed")
            if self._config.model in (entry.get("name"), entry.get("model")):
                digest = entry.get("digest")
                if isinstance(digest, str) and digest.removeprefix("sha256:"):
                    return digest.removeprefix("sha256:")
                raise ProviderError(f"{self._config.name}: /api/tags has no valid digest")
        raise ProviderError(f"{self._config.name}: {self._config.model!r} not in /api/tags")
