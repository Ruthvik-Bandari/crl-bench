from __future__ import annotations

from pathlib import Path

import pytest

from crl_bench.providers.config import ModelConfig
from crl_bench.providers.guard import PaidProviderError, check_billing, is_local

SECRET = "sk-super-secret-value-123"  # noqa: S105


def _cfg(**over: object) -> ModelConfig:
    base: dict[str, object] = {
        "name": "alias-x",
        "provider": "openai_compatible",
        "base_url": "http://localhost:11434/v1",
        "model": "m",
    }
    return ModelConfig(**{**base, **over})  # type: ignore[arg-type]


def test_local_unpriced_model_is_allowed() -> None:
    check_billing(_cfg(), allow_paid=False, budget_usd=None)
    assert is_local(_cfg(base_url="http://127.0.0.1:8000/v1"))  # an ssh-tunnelled vLLM


@pytest.mark.parametrize(
    "over",
    [
        {"base_url": "https://api.example.com/v1"},
        {"api_key_env": "SOME_KEY"},
        {"price_in_per_mtok": 1.0},
        {"price_out_per_mtok": 1.0},
    ],
)
def test_refuses_paid_signals_without_flag(over: dict[str, object]) -> None:
    with pytest.raises(PaidProviderError, match="alias-x"):
        check_billing(_cfg(**over), allow_paid=False, budget_usd=10.0)


def test_hosted_url_is_not_local() -> None:
    assert not is_local(_cfg(base_url="https://api.openai.com/v1"))
    assert not is_local(_cfg(base_url="http://localhost.evil.example/v1"))


def test_allow_paid_without_key_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PAID_KEY", raising=False)
    cfg = _cfg(
        base_url="https://api.example.com/v1",
        api_key_env="PAID_KEY",
        price_in_per_mtok=1.0,
        price_out_per_mtok=2.0,
    )
    with pytest.raises(PaidProviderError, match="PAID_KEY is not set"):
        check_billing(cfg, allow_paid=True, budget_usd=5.0)


def test_key_and_prices_and_budget_are_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PAID_KEY", SECRET)
    cfg = _cfg(
        base_url="https://api.example.com/v1",
        api_key_env="PAID_KEY",
        price_in_per_mtok=1.0,
        price_out_per_mtok=2.0,
    )
    check_billing(cfg, allow_paid=True, budget_usd=5.0)
    with pytest.raises(PaidProviderError, match="budget"):
        check_billing(cfg, allow_paid=True, budget_usd=None)


def test_remote_without_key_or_prices_is_unknown_billing() -> None:
    cfg = _cfg(base_url="https://api.example.com/v1")
    with pytest.raises(PaidProviderError, match="unknown billing"):
        check_billing(cfg, allow_paid=True, budget_usd=5.0)


def test_missing_prices_are_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PAID_KEY", SECRET)
    cfg = _cfg(base_url="https://api.example.com/v1", api_key_env="PAID_KEY")
    with pytest.raises(PaidProviderError, match="prices"):
        check_billing(cfg, allow_paid=True, budget_usd=5.0)


def test_error_text_never_contains_the_env_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PAID_KEY", SECRET)
    cfg = _cfg(base_url="https://api.example.com/v1", api_key_env="PAID_KEY")
    for allow, budget in ((False, None), (True, None), (True, 5.0)):
        with pytest.raises(PaidProviderError) as info:
            check_billing(cfg, allow_paid=allow, budget_usd=budget)
        assert SECRET not in str(info.value)
        assert "PAID_KEY" in str(info.value)


@pytest.mark.parametrize(
    ("url", "local"),
    [
        ("http://localhost:11434/v1", True),
        ("http://LOCALHOST:11434/v1", True),
        ("http://[::1]:8000/v1", True),
        ("http://127.0.0.1/v1#frag", True),
        ("http://localhost@evil.example/v1", False),  # userinfo
        ("http://user:pw@localhost/v1", False),
        ("http://localhost.evil.example/v1", False),  # suffix domain
        ("http://evil.example/localhost", False),
        ("http://localhost./v1", False),  # trailing dot is not in the allow-list
        ("http://evil.example\\@localhost/v1", False),  # backslash
        ("http://local\nhost/v1", False),  # control char
        ("http://local host/v1", False),  # whitespace
        ("localhost:11434/v1", False),  # no scheme
        ("ftp://localhost/v1", False),
        ("http://[::1/v1", False),  # malformed bracket
    ],
)
def test_is_local_fails_closed(url: str, local: bool) -> None:
    assert is_local(_cfg(base_url=url)) is local


def test_pilot_refuses_a_hosted_model_before_any_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    import crl_bench.cli as cli
    import crl_bench.providers.openai_compatible as oc

    monkeypatch.setattr(
        oc.OpenAICompatibleProvider, "__init__",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("provider constructed")),
    )  # fmt: skip
    models = tmp_path / "models.yaml"
    models.write_text(
        "hosted-x:\n  provider: openai_compatible\n  base_url: https://api.example.invalid/v1\n"
        "  model: m\n  api_key_env: SOME_API_KEY\n"
    )
    res = CliRunner().invoke(
        cli.app, ["pilot", "--model", "hosted-x", "--models-path", str(models)]
    )
    assert res.exit_code == 1
    assert "may bill" in res.output
