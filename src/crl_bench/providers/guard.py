"""Paid-provider guard (C8): no billed call unless the caller opts in and everything is known.

A model is *local* when its base URL points at this machine (an HPC vLLM reached through an ssh
tunnel is ``localhost`` too). A model is *paid* when it is not local, names an API-key
environment variable, or has a price. A paid model runs only with ``allow_paid``, a positive
budget, a key that resolves, and both prices (otherwise the cost is unknown). Messages name the
alias and the variable, never a value.
"""

from __future__ import annotations

import os
from typing import Final
from urllib.parse import urlparse

from crl_bench.providers.base import ProviderError
from crl_bench.providers.config import ModelConfig

_LOCAL_HOSTS: Final = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0"})  # noqa: S104


class PaidProviderError(ProviderError):
    """The model may bill, or its billing is unknown, and the run was not cleared for it."""


def is_local(cfg: ModelConfig) -> bool:
    """True only for an unambiguous http(s) URL whose host is this machine. Anything odd
    (backslash, whitespace, control character, userinfo, no scheme) fails closed, because
    parsers disagree about where the host ends."""
    url = cfg.base_url
    if any(ch == "\\" or ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in url):
        return False
    try:
        parts = urlparse(url)
        host = parts.hostname
        _ = parts.port
    except ValueError:
        return False
    if parts.scheme not in ("http", "https") or "@" in parts.netloc:
        return False
    return host in _LOCAL_HOSTS


def is_paid(cfg: ModelConfig) -> bool:
    return (
        not is_local(cfg)
        or cfg.api_key_env is not None
        or cfg.price_in_per_mtok is not None
        or cfg.price_out_per_mtok is not None
    )


def check_billing(cfg: ModelConfig, *, allow_paid: bool, budget_usd: float | None) -> None:
    """Return if ``cfg`` may run; else raise ``PaidProviderError`` saying what is missing."""
    if not is_paid(cfg):
        return
    why = []
    if not is_local(cfg):
        why.append("a non-local base URL")
    if cfg.api_key_env is not None:
        why.append(f"api_key_env {cfg.api_key_env}")
    if cfg.price_in_per_mtok is not None or cfg.price_out_per_mtok is not None:
        why.append("prices")
    head = f"model {cfg.name!r} may bill ({', '.join(why)})"
    if not allow_paid:
        raise PaidProviderError(f"{head}; refusing without --allow-paid")
    if budget_usd is None or budget_usd <= 0:
        raise PaidProviderError(f"{head}: --allow-paid needs a positive --budget-usd")
    if cfg.api_key_env is None:
        raise PaidProviderError(f"{head}: unknown billing, no api_key_env is configured")
    if not os.environ.get(cfg.api_key_env):
        raise PaidProviderError(f"{head}: environment variable {cfg.api_key_env} is not set")
    if cfg.price_in_per_mtok is None or cfg.price_out_per_mtok is None:
        raise PaidProviderError(f"{head}: unknown billing, both prices must be configured")
