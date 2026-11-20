from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx2
import pytest
from pydantic import ValidationError

from crl_bench.providers.base import ChatRequest, ProviderError, ProviderTimeout
from crl_bench.providers.config import ModelConfig, load_models
from crl_bench.providers.openai_compatible import OpenAICompatibleProvider

SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
MODELS_YAML = Path(__file__).resolve().parents[2] / "configs" / "models.yaml"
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


DIGEST = "7cdf5a0187d5" + "0" * 52


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("openai._base_client.time.sleep", lambda _s: None)


def _provider(
    handler: Callable[[httpx2.Request], httpx2.Response], *, raw: bool = False, **over: Any
) -> OpenAICompatibleProvider:
    """Build a provider. Unless ``raw``, /models and /api/tags get default answers."""

    def routed(request: httpx2.Request) -> httpx2.Response:
        if not raw and request.url.path.endswith("/models"):
            return httpx2.Response(200, json={"object": "list", "data": [{"id": "m1"}]})
        if not raw and request.url.path == "/api/tags":
            return httpx2.Response(200, json={"models": [{"name": "m1", "digest": DIGEST}]})
        if not raw and request.url.path in ("/version", "/api/version"):
            return httpx2.Response(200, json={"version": "9.9.9"})
        return handler(request)

    client = httpx2.Client(transport=httpx2.MockTransport(routed))
    return OpenAICompatibleProvider(_config(**over), http_client=client)


def test_json_schema_request_body_and_parsing() -> None:
    seen: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return httpx2.Response(200, json=_ok())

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

    def handler(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        return httpx2.Response(200, json=_ok(system_fingerprint=None))

    resp = _provider(handler, supports_json_schema=False).complete(
        ChatRequest(system="s", user="u", json_schema=SCHEMA, params={"max_tokens": 9})
    )
    assert bodies[0]["response_format"] == {"type": "json_object"}
    assert bodies[0]["max_tokens"] == 9
    assert resp.model_version == "m1"


def test_missing_usage_defaults_to_zero() -> None:
    p = _provider(lambda _r: httpx2.Response(200, json=_ok(usage=None)))
    resp = p.complete(REQ)
    assert (resp.input_tokens, resp.output_tokens) == (0, 0)


def test_retries_500_then_succeeds() -> None:
    calls: list[int] = []

    def handler(_r: httpx2.Request) -> httpx2.Response:
        calls.append(1)
        if len(calls) == 1:
            return httpx2.Response(500, json={"error": {"message": "boom"}})
        return httpx2.Response(200, json=_ok())

    assert _provider(handler).complete(REQ).text == '{"ok": true}'
    assert len(calls) == 2


def test_400_raises_without_retry() -> None:
    calls: list[int] = []

    def handler(_r: httpx2.Request) -> httpx2.Response:
        calls.append(1)
        return httpx2.Response(400, json={"error": {"message": "bad schema"}})

    with pytest.raises(ProviderError, match="HTTP 400") as info:
        _provider(handler).complete(REQ)
    assert not isinstance(info.value, ProviderTimeout)
    assert len(calls) == 1


def test_timeout_raises_provider_timeout() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ReadTimeout("slow", request=request)

    with pytest.raises(ProviderTimeout):
        _provider(handler, max_retries=0).complete(REQ)


def test_persistent_500_raises_provider_error() -> None:
    p = _provider(lambda _r: httpx2.Response(503, json={}), max_retries=0)
    with pytest.raises(ProviderError, match="HTTP 503"):
        p.complete(REQ)


def test_api_key_read_from_env_and_never_leaked(monkeypatch: pytest.MonkeyPatch) -> None:
    secret = "sk-test-SECRET-123"  # noqa: S105
    monkeypatch.setenv("CRL_TEST_KEY", secret)
    auth: list[str] = []

    def ok(request: httpx2.Request) -> httpx2.Response:
        auth.append(request.headers["authorization"])
        return httpx2.Response(200, json=_ok())

    provider = _provider(ok, api_key_env="CRL_TEST_KEY")
    provider.complete(REQ)
    assert auth == [f"Bearer {secret}"]
    cfg = _config(api_key_env="CRL_TEST_KEY")
    assert "CRL_TEST_KEY" in repr(cfg)
    assert secret not in repr(cfg)
    assert secret not in repr(provider)

    # An upstream error that echoes the key must be scrubbed from the ProviderError.
    def echo(_r: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(401, json={"error": {"message": f"bad key {secret}"}})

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

    def ok(request: httpx2.Request) -> httpx2.Response:
        auth.append(request.headers["authorization"])
        return httpx2.Response(200, json=_ok())

    _provider(ok).complete(REQ)
    assert auth == ["Bearer not-needed"]


def test_resolve_model_version_queries_models_once() -> None:
    calls: list[str] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        calls.append(request.url.path)
        data = [{"id": "other", "object": "model"}, {"id": "m1", "object": "model"}]
        return httpx2.Response(200, json={"object": "list", "data": data})

    p = _provider(handler, raw=True)
    assert p.resolve_model_version() == "m1"
    assert p.resolve_model_version() == "m1"
    assert calls == ["/v1/models", "/version"]  # models once, then the best-effort version probe
    assert p.served_model_id == "m1"


def test_resolve_model_version_rejects_unserved_model() -> None:
    p = _provider(lambda _r: httpx2.Response(200, json={"object": "list", "data": []}), raw=True)
    with pytest.raises(ProviderError, match="does not serve"):
        p.resolve_model_version()


def test_ollama_digest_probe_happy_path() -> None:
    paths: list[str] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        paths.append(request.url.path)
        if request.url.path == "/api/tags":
            models = [
                {"name": "other:1b", "model": "other:1b", "digest": "f" * 64},
                {"name": "m1", "model": "m1", "digest": DIGEST},
            ]
            return httpx2.Response(200, json={"models": models})
        if request.url.path.endswith("/models"):
            return httpx2.Response(200, json={"object": "list", "data": [{"id": "m1"}]})
        return httpx2.Response(200, json=_ok())

    p = _provider(handler, raw=True, version_probe="ollama_digest")
    assert p.resolve_model_version() == "m1@sha256:7cdf5a0187d5"
    resp = p.complete(REQ)
    assert resp.model_version == "m1@sha256:7cdf5a0187d5"  # not the fp_abc fingerprint
    assert paths.count("/api/tags") == 1  # resolved once, reused by complete()


def test_complete_resolves_lazily_with_digest() -> None:
    p = _provider(lambda _r: httpx2.Response(200, json=_ok()), version_probe="ollama_digest")
    assert p.served_model_id is None
    assert p.complete(REQ).model_version == "m1@sha256:7cdf5a0187d5"
    assert p.served_model_id == "m1"


def test_ollama_digest_probe_missing_model() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/tags":
            return httpx2.Response(200, json={"models": [{"name": "zzz", "digest": "a" * 64}]})
        return httpx2.Response(200, json={"object": "list", "data": [{"id": "m1"}]})

    p = _provider(handler, raw=True, version_probe="ollama_digest")
    with pytest.raises(ProviderError, match="not in /api/tags"):
        p.resolve_model_version()
    assert p.served_model_id is None  # a failed probe is not "resolved"


def test_ollama_digest_probe_http_failure() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/tags":
            return httpx2.Response(500, json={})
        return httpx2.Response(200, json={"object": "list", "data": [{"id": "m1"}]})

    p = _provider(handler, raw=True, version_probe="ollama_digest")
    with pytest.raises(ProviderError, match="/api/tags failed"):
        p.resolve_model_version()


def test_revision_pins_version_without_probe() -> None:
    p = _provider(lambda _r: httpx2.Response(200, json=_ok()), revision="abc123")
    assert p.complete(REQ).model_version == "m1@abc123"


def test_models_failures_are_provider_errors_and_scrubbed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "sk-test-SECRET-123"  # noqa: S105
    monkeypatch.setenv("CRL_TEST_KEY", secret)

    def http_500(_r: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(500, json={"error": {"message": f"echo {secret}"}})

    def slow(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ReadTimeout("slow", request=request)

    with pytest.raises(ProviderError) as e1:
        _provider(http_500, raw=True, api_key_env="CRL_TEST_KEY", max_retries=0).complete(REQ)
    assert secret not in str(e1.value)
    assert e1.value.__cause__ is None
    with pytest.raises(ProviderTimeout) as e2:
        _provider(slow, raw=True, api_key_env="CRL_TEST_KEY", max_retries=0).complete(REQ)
    assert secret not in str(e2.value)


def test_429_then_200_retries() -> None:
    calls: list[int] = []

    def handler(_r: httpx2.Request) -> httpx2.Response:
        calls.append(1)
        if len(calls) == 1:
            return httpx2.Response(429, json={"error": {"message": "slow down"}})
        return httpx2.Response(200, json=_ok())

    assert _provider(handler).complete(REQ).text == '{"ok": true}'
    assert len(calls) == 2


def test_timeout_then_success() -> None:
    calls: list[int] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        calls.append(1)
        if len(calls) == 1:
            raise httpx2.ReadTimeout("slow", request=request)
        return httpx2.Response(200, json=_ok())

    assert _provider(handler, max_retries=1).complete(REQ).text == '{"ok": true}'
    assert len(calls) == 2


def test_connection_error_is_provider_error_and_scrubbed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "sk-test-SECRET-123"  # noqa: S105
    monkeypatch.setenv("CRL_TEST_KEY", secret)

    def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError(f"refused {secret}", request=request)

    with pytest.raises(ProviderError) as info:
        _provider(handler, api_key_env="CRL_TEST_KEY", max_retries=0).complete(REQ)
    assert not isinstance(info.value, ProviderTimeout)
    assert secret not in str(info.value)
    assert info.value.__cause__ is None


def test_empty_choices_raises() -> None:
    p = _provider(lambda _r: httpx2.Response(200, json=_ok(choices=[])))
    with pytest.raises(ProviderError, match="no choices"):
        p.complete(REQ)


def test_none_content_becomes_empty_text() -> None:
    choice = {
        "index": 0,
        "message": {"role": "assistant", "content": None},
        "finish_reason": "length",
    }
    resp = _provider(lambda _r: httpx2.Response(200, json=_ok(choices=[choice]))).complete(REQ)
    assert resp.text == ""
    assert resp.finish_reason == "length"


def test_refusal_is_captured() -> None:
    choice = {
        "index": 0,
        "message": {"role": "assistant", "content": None, "refusal": "I can't help"},
        "finish_reason": "stop",
    }
    resp = _provider(lambda _r: httpx2.Response(200, json=_ok(choices=[choice]))).complete(REQ)
    assert resp.refusal == "I can't help"
    assert _provider(lambda _r: httpx2.Response(200, json=_ok())).complete(REQ).refusal is None


def test_shipped_models_yaml_loads() -> None:
    models = load_models(MODELS_YAML)
    assert set(models) == {
        "ollama-qwen2.5-14b",
        "ollama-llama3.1-8b",
        "ollama-crl-qwen2.5-14b-16k",
        "ollama-crl-qwen2.5-14b-32k",
        "vllm-qwen2.5-14b",
        "vllm-mistral-small-24b",
    }
    pilot = models["ollama-crl-qwen2.5-14b-16k"]
    assert (pilot.context_window, pilot.params.temperature, pilot.params.seed) == (16384, 0.7, 0)
    full = models["ollama-crl-qwen2.5-14b-32k"]
    assert (full.context_window, full.task_max_tokens["T1"], full.params.temperature) == (
        32768,
        8192,
        0.7,
    )
    assert full.version_probe == "ollama_digest"
    assert full.params.seed == 0
    for name, cfg in models.items():
        assert cfg.api_key_env is None
        assert cfg.price_in_per_mtok is None
        if name.startswith("ollama-"):
            assert cfg.base_url == "http://localhost:11434/v1"
            assert cfg.version_probe == "ollama_digest"
    second = models["vllm-mistral-small-24b"]  # second open-weight family, same protocol params
    assert (second.revision, second.context_window, second.params.temperature) == (
        "9527884be6e5616bdd54de542f9ae13384489724",
        32768,
        0.7,
    )
    assert second.base_url == "http://localhost:18917/v1"
    hpc = models["vllm-qwen2.5-14b"]  # served on the cluster by vLLM, pinned by HF commit
    assert hpc.base_url == "http://localhost:18917/v1"
    assert hpc.version_probe is None
    assert hpc.revision == "cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8"
    assert (hpc.context_window, hpc.task_max_tokens["T1"]) == (32768, 8192)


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
    cfg = load_models(MODELS_YAML)["ollama-qwen2.5-14b"]
    provider = OpenAICompatibleProvider(cfg)
    try:
        assert provider.resolve_model_version() == "qwen2.5:14b@sha256:7cdf5a0187d5"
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
        assert resp.model_version == "qwen2.5:14b@sha256:7cdf5a0187d5"
        print("live model_version:", resp.model_version)
    finally:
        provider.close()


@pytest.mark.parametrize(
    ("base_url", "expected"),
    [
        ("http://localhost:11434/v1", "http://localhost:11434"),
        ("http://localhost:11434/v1/", "http://localhost:11434"),
        ("http://host/ollama/v1", "http://host/ollama"),
    ],
)
def test_ollama_base_url_derivation(base_url: str, expected: str) -> None:
    seen: list[str] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path.endswith("/api/tags"):
            seen.append(str(request.url))
            return httpx2.Response(200, json={"models": [{"name": "m1", "digest": DIGEST}]})
        return httpx2.Response(200, json={"object": "list", "data": [{"id": "m1"}]})

    p = _provider(handler, raw=True, version_probe="ollama_digest", base_url=base_url)
    p.resolve_model_version()
    assert seen == [f"{expected}/api/tags"]


@pytest.mark.parametrize(
    "models",
    [
        ["not-a-dict"],
        [{"name": "m1"}],
        [{"name": "m1", "digest": ""}],
        [{"name": "m1", "digest": 5}],
        [{"name": "m1", "digest": "sha256:"}],
        {"not": "a list"},
    ],
)
def test_ollama_digest_malformed_entries_raise_provider_error(models: Any) -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/tags":
            return httpx2.Response(200, json={"models": models})
        return httpx2.Response(200, json={"object": "list", "data": [{"id": "m1"}]})

    p = _provider(handler, raw=True, version_probe="ollama_digest")
    with pytest.raises(ProviderError):
        p.resolve_model_version()


def test_failed_probe_is_retried_by_next_complete() -> None:
    state = {"up": False}

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path.endswith("/models"):
            if not state["up"]:
                return httpx2.Response(503, json={"error": "down"})
            return httpx2.Response(200, json={"object": "list", "data": [{"id": "m1"}]})
        return httpx2.Response(200, json=_ok())

    p = _provider(handler, raw=True, max_retries=0)
    with pytest.raises(ProviderError):
        p.complete(REQ)
    assert p.served_model_id is None
    state["up"] = True
    assert p.complete(REQ).text == '{"ok": true}'
    assert p.served_model_id == "m1"


def test_context_manager_closes_owned_client_only() -> None:
    injected = httpx2.Client(transport=httpx2.MockTransport(lambda _r: httpx2.Response(200)))
    with OpenAICompatibleProvider(_config(), http_client=injected) as p:
        assert isinstance(p, OpenAICompatibleProvider)
    assert not injected.is_closed  # injected client survives
    injected.close()
    with OpenAICompatibleProvider(_config()) as owned:
        http = owned._http
    assert http.is_closed


def test_reproducibility_metadata_ollama() -> None:
    p = _provider(lambda _r: httpx2.Response(404), version_probe="ollama_digest")
    p.resolve_model_version()
    assert p.model_digest_full == DIGEST  # the full 64 hex, not the 12-char pin
    assert p.server_version == "9.9.9"
    assert p.pinned_version == "m1@sha256:7cdf5a0187d5"


def test_server_version_paths_and_soft_failure() -> None:
    paths: list[str] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        paths.append(request.url.path)
        if request.url.path.endswith("/models"):
            return httpx2.Response(200, json={"object": "list", "data": [{"id": "m1"}]})
        return httpx2.Response(404)

    p = _provider(handler, raw=True, revision="abc123")  # vLLM style: /version, 404 -> None
    assert p.resolve_model_version() == "m1@abc123"
    assert paths[-1] == "/version"
    assert p.server_version is None
    assert p.model_digest_full is None
