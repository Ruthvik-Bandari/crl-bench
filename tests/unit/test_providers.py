from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx2 as httpx
import pytest
from pydantic import ValidationError

from crl_bench.providers.base import ChatRequest, ProviderError, ProviderTimeout
from crl_bench.providers.config import ModelConfig, load_models
from crl_bench.providers.openai_compatible import OpenAICompatibleProvider

SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
REQ = ChatRequest(system="sys", user="usr", json_schema=SCHEMA)


def _config(**over: Any) -> ModelConfig:
    base: dict[str, Any] = {
        "name": "t",
        "provider": "openai_compatible",
        "base_url": "http://test.invalid/v1",
        "model": "m1",
        "supports_json_schema": True,
        "max_retries": 2,
        "timeout_s": 5,
    }
    return ModelConfig(**{**base, **over})


def _ok(**over: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "id": "x",
        "object": "chat.completion",
        "created": 1,
        "model": "m1",
        "system_fingerprint": "fp_abc",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": '{"ok": true}'},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 11, "completion_tokens": 5, "total_tokens": 16},
    }
    return {**body, **over}


def _provider(
    handler: Callable[[httpx.Request], httpx.Response], **over: Any
) -> OpenAICompatibleProvider:
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return OpenAICompatibleProvider(_config(**over), http_client=client)


def test_json_schema_request_body_and_parsing() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=_ok())

    resp = _provider(handler, params={"temperature": 0.0, "max_tokens": 77, "seed": 3}).complete(
        REQ
    )
    assert len(seen) == 1
    assert seen[0].url.path == "/v1/chat/completions"
    body = json.loads(seen[0].content)
    assert body["model"] == "m1"
    assert body["messages"] == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "usr"},
    ]
    assert body["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "response", "schema": SCHEMA, "strict": True},
    }
    assert (body["temperature"], body["max_tokens"], body["seed"]) == (0.0, 77, 3)
    assert resp.text == '{"ok": true}'
    assert (resp.input_tokens, resp.output_tokens) == (11, 5)
    assert resp.model_version == "m1@fp_abc"
    assert resp.finish_reason == "stop"
    assert resp.latency_s >= 0


def test_json_object_mode_and_request_param_override() -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json=_ok(system_fingerprint=None))

    resp = _provider(handler, supports_json_schema=False).complete(
        ChatRequest(system="s", user="u", json_schema=SCHEMA, params={"max_tokens": 9})
    )
    assert bodies[0]["response_format"] == {"type": "json_object"}
    assert bodies[0]["max_tokens"] == 9
    assert resp.model_version == "m1"


def test_missing_usage_defaults_to_zero() -> None:
    p = _provider(lambda _r: httpx.Response(200, json=_ok(usage=None)))
    resp = p.complete(REQ)
    assert (resp.input_tokens, resp.output_tokens) == (0, 0)


def test_retries_500_then_succeeds() -> None:
    calls: list[int] = []

    def handler(_r: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(500, json={"error": {"message": "boom"}})
        return httpx.Response(200, json=_ok())

    assert _provider(handler).complete(REQ).text == '{"ok": true}'
    assert len(calls) == 2


def test_400_raises_without_retry() -> None:
    calls: list[int] = []

    def handler(_r: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(400, json={"error": {"message": "bad schema"}})

    with pytest.raises(ProviderError, match="HTTP 400") as info:
        _provider(handler).complete(REQ)
    assert not isinstance(info.value, ProviderTimeout)
    assert len(calls) == 1


def test_timeout_raises_provider_timeout() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(ProviderTimeout):
        _provider(handler, max_retries=0).complete(REQ)


def test_persistent_500_raises_provider_error() -> None:
    p = _provider(lambda _r: httpx.Response(503, json={}), max_retries=0)
    with pytest.raises(ProviderError, match="HTTP 503"):
        p.complete(REQ)


def test_api_key_read_from_env_and_never_leaked(monkeypatch: pytest.MonkeyPatch) -> None:
    secret = "sk-test-SECRET-123"  # noqa: S105
    monkeypatch.setenv("CRL_TEST_KEY", secret)
    auth: list[str] = []

    def ok(request: httpx.Request) -> httpx.Response:
        auth.append(request.headers["authorization"])
        return httpx.Response(200, json=_ok())

    provider = _provider(ok, api_key_env="CRL_TEST_KEY")
    provider.complete(REQ)
    assert auth == [f"Bearer {secret}"]
    cfg = _config(api_key_env="CRL_TEST_KEY")
    assert "CRL_TEST_KEY" in repr(cfg)
    assert secret not in repr(cfg)
    assert secret not in repr(provider)

    # An upstream error that echoes the key must be scrubbed from the ProviderError.
    def echo(_r: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": f"bad key {secret}"}})

    with pytest.raises(ProviderError) as info:
        _provider(echo, api_key_env="CRL_TEST_KEY").complete(REQ)
    assert secret not in str(info.value)
    assert "HTTP 401" in str(info.value)


def test_missing_env_var_error_names_variable_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CRL_TEST_KEY", raising=False)
    with pytest.raises(ProviderError, match="CRL_TEST_KEY is not set"):
        OpenAICompatibleProvider(_config(api_key_env="CRL_TEST_KEY"))


def test_no_key_sends_placeholder() -> None:
    auth: list[str] = []

    def ok(request: httpx.Request) -> httpx.Response:
        auth.append(request.headers["authorization"])
        return httpx.Response(200, json=_ok())

    _provider(ok).complete(REQ)
    assert auth == ["Bearer not-needed"]


def test_resolve_model_version_queries_models_once() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        data = [{"id": "other", "object": "model"}, {"id": "m1", "object": "model"}]
        return httpx.Response(200, json={"object": "list", "data": data})

    p = _provider(handler)
    assert p.resolve_model_version() == "m1"
    assert p.resolve_model_version() == "m1"
    assert calls == ["/v1/models"]
    assert p.served_model_id == "m1"


def test_resolve_model_version_rejects_unserved_model() -> None:
    p = _provider(lambda _r: httpx.Response(200, json={"object": "list", "data": []}))
    with pytest.raises(ProviderError, match="does not serve"):
        p.resolve_model_version()


def test_shipped_models_yaml_loads() -> None:
    models = load_models(Path("configs/models.yaml"))
    assert set(models) == {"ollama-qwen2.5-14b", "ollama-llama3.1-8b"}
    for cfg in models.values():
        assert cfg.base_url == "http://localhost:11434/v1"
        assert cfg.api_key_env is None
        assert cfg.price_in_per_mtok is None


def test_load_models_rejects_unknown_field(tmp_path: Path) -> None:
    path = tmp_path / "m.yaml"
    path.write_text(
        "a: {provider: openai_compatible, base_url: http://x/v1, model: m, api_key: sk-1}\n"
    )
    with pytest.raises(ProviderError, match="invalid entry 'a'") as info:
        load_models(path)
    assert "sk-1" not in str(info.value)


def test_model_config_rejects_bad_provider() -> None:
    with pytest.raises(ValidationError):
        ModelConfig(name="a", provider="nope", base_url="u", model="m")  # type: ignore[arg-type]


@pytest.mark.live
@pytest.mark.skipif(os.environ.get("CRL_BENCH_LIVE") != "1", reason="set CRL_BENCH_LIVE=1")
def test_live_ollama_json_schema() -> None:
    cfg = load_models(Path("configs/models.yaml"))["ollama-qwen2.5-14b"]
    provider = OpenAICompatibleProvider(cfg)
    assert provider.resolve_model_version() == "qwen2.5:14b"
    resp = provider.complete(
        ChatRequest(
            system="Reply with JSON only.",
            user='Return {"ok": true}.',
            json_schema=SCHEMA,
            params={"max_tokens": 64},
        )
    )
    assert json.loads(resp.text) == {"ok": True}
    assert resp.output_tokens > 0
    assert resp.model_version.startswith("qwen2.5:14b")
