"""The committed smoke-dev run report can be re-rendered offline from the local run cache.

Live-marked: it needs the pilot letters' run cache and data/ of the laptop that made the smoke
run (``runs/cache``, ``data/interim``), so it runs only with CRL_BENCH_LIVE=1. It makes no model
call: ``--offline`` builds no provider, and the test fails if one is constructed.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from typer.testing import CliRunner

import crl_bench.providers.openai_compatible as oc
from crl_bench.cli import app

REPO = Path(__file__).resolve().parents[2]
COMMITTED = REPO / "reports" / "run-smoke-dev-ollama-crl-qwen2.5-14b-16k.md"


@pytest.mark.live
@pytest.mark.skipif(os.environ.get("CRL_BENCH_LIVE") != "1", reason="set CRL_BENCH_LIVE=1")
def test_smoke_dev_offline_rerender_is_byte_identical(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not (REPO / "runs" / "cache").is_dir() or not COMMITTED.is_file():
        pytest.skip("runs/cache or the committed smoke report is absent")
    built: list[object] = []

    def boom(*a: object, **k: object) -> None:
        built.append(a)
        raise AssertionError("a provider was constructed in --offline mode")

    monkeypatch.setattr(oc.OpenAICompatibleProvider, "__init__", boom)
    monkeypatch.chdir(REPO)
    res = CliRunner().invoke(
        app, ["run", "--matrix", "smoke-dev", "--offline", "--reports-dir", str(tmp_path)]
    )
    assert res.exit_code == 0, res.output
    assert "offline: 0 provider calls" in res.output
    assert built == []
    out = tmp_path / COMMITTED.name
    assert out.read_bytes() == COMMITTED.read_bytes()
