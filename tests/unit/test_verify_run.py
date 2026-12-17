"""``verify run`` with the fake verifier: counts only, resumable, never closed-book."""

from __future__ import annotations

import importlib.metadata as metadata
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from crl_bench.cli import app
from crl_bench.retrieval import ChunkStore
from crl_bench.retrieval.dense import DenseUnavailableError
from crl_bench.runs.matrix import MatrixError, ResolvedLetters
from crl_bench.runs.store import RunStore
from crl_bench.schemas import Condition
from crl_bench.verification.base import FakeVerifier
from crl_bench.verification.run import VerifySummary, verify_matrix
from crl_bench.verification.support import VerifierCache
from tests.unit.test_execute import (
    LETTERS,
    Fake,
    _cfg,
    _contexts,
    _go,
    _gold_with_requests,
    _t4_matrix,
)

REPO = Path(__file__).resolve().parents[2]
VERSIONS = {"fake": "fake:1b@sha256:abc123abc123"}


def _t4_reply(passage_id: str, status: str = "supported") -> str:
    if status == "abstain":
        return json.dumps({"status": "abstain", "actions": [], "abstain_reason": "redacted"})
    actions = [
        {"action": "Run it. Submit it.", "basis": "guidance_supported",
         "citation_ids": [passage_id], "addresses_requests": [0]},
        {"action": "No citation here.", "basis": "model_inference",
         "citation_ids": [], "addresses_requests": []},
    ]  # fmt: skip
    return json.dumps({"status": status, "actions": actions})


def _setup(tmp_path: Path, bundle: Any, cs: ChunkStore, reply: str) -> tuple[Any, ...]:
    m = _t4_matrix()
    store = RunStore(tmp_path / "runs")
    golds = [_gold_with_requests("Submit the report.")]
    fake = Fake()
    fake.t4 = reply
    _go(m, fake, store, golds=golds, chunk_store=cs, contexts=_contexts(bundle))
    resolved = ResolvedLetters(LETTERS, golds)
    return m, store, resolved, _contexts(bundle)


def _verify(
    m: Any, resolved: Any, store: Any, ctx: Any, cs: Any, ver: Any, cache: Any, **kw: Any
) -> VerifySummary:
    return verify_matrix(
        m, resolved, store, ctx, cs, ver, cache, conditions=(Condition.RETRIEVAL,),
        versions=VERSIONS, cfgs={"fake": _cfg()}, **kw,
    )  # fmt: skip


def test_verify_scores_each_current_rag_record_resumes_and_prints_counts_only(
    tmp_path: Path, store_and_bundle: tuple[ChunkStore, Any]
) -> None:
    cs, bundle = store_and_bundle
    pid = bundle.passage_ids[0]
    m, store, resolved, ctx = _setup(tmp_path, bundle, cs, _t4_reply(pid))
    cache = VerifierCache(tmp_path / "ver")
    fake = FakeVerifier({}, default=0.777)
    first = _verify(m, resolved, store, ctx, cs, fake, cache)
    # 3 trials of the retrieval cell; the cited action has 2 claims x 1 passage = 2 pairs per
    # record, the uncited action none. Identical pairs repeat across trials: 2 distinct new.
    assert first.records == 3
    assert (first.new, first.cached) == (2, 4)
    assert first.pairs == 6
    assert len(fake.calls) == 2
    text = "\n".join(first.lines())
    assert "0.777" not in text
    assert not re.search(r"score", text)
    second = _verify(m, resolved, store, ctx, cs, FakeVerifier({}, default=0.1), cache)
    assert (second.new, second.cached) == (0, 6)
    assert second.records == 3


def test_abstained_records_are_skipped_and_counted(
    tmp_path: Path, store_and_bundle: tuple[ChunkStore, Any]
) -> None:
    cs, bundle = store_and_bundle
    m, store, resolved, ctx = _setup(
        tmp_path, bundle, cs, _t4_reply(bundle.passage_ids[0], "abstain")
    )
    res = _verify(m, resolved, store, ctx, cs, FakeVerifier({}), VerifierCache(tmp_path / "v"))
    assert (res.records, res.skipped_abstain, res.skipped_not_ok, res.pairs) == (0, 3, 0, 0)


def test_stale_records_are_not_verified(
    tmp_path: Path, store_and_bundle: tuple[ChunkStore, Any]
) -> None:
    cs, bundle = store_and_bundle
    m, store, _resolved, ctx = _setup(tmp_path, bundle, cs, _t4_reply(bundle.passage_ids[0]))
    other = ResolvedLetters(LETTERS, [_gold_with_requests("A different request.")])
    res = _verify(m, other, store, ctx, cs, FakeVerifier({}), VerifierCache(tmp_path / "v"))
    assert res.records == 0


def test_closed_book_is_refused(tmp_path: Path, store_and_bundle: tuple[ChunkStore, Any]) -> None:
    cs, bundle = store_and_bundle
    m, store, resolved, ctx = _setup(tmp_path, bundle, cs, _t4_reply(bundle.passage_ids[0]))
    with pytest.raises(MatrixError, match="C-1"):
        verify_matrix(
            m, resolved, store, ctx, cs, FakeVerifier({}), VerifierCache(tmp_path / "v"),
            conditions=(Condition.CLOSED_BOOK,), versions=VERSIONS, cfgs={"fake": _cfg()}
        )  # fmt: skip
    res = CliRunner().invoke(app, ["verify", "run", "--matrix", "smoke-dev-t4",
                                   "--condition", "closed_book"])  # fmt: skip
    assert res.exit_code != 0
    assert "C-1" in res.output


def test_a_test_matrix_is_refused_before_anything_loads(monkeypatch: pytest.MonkeyPatch) -> None:
    # the real repo is frozen and tagged since D-025: simulate the pre-freeze state
    monkeypatch.setattr("crl_bench.cli.git_tag_exists", lambda _t: False)
    res = CliRunner().invoke(app, ["verify", "run", "--matrix", "test-t4"])
    assert res.exit_code != 0
    assert "refused" in res.output


def test_verify_pin_prints_the_pin_without_loading_anything() -> None:
    res = CliRunner().invoke(app, ["verify", "pin"])
    assert res.exit_code == 0
    assert "96eafd01cee2d16cf81aaa2fb226b14f422a37b3" in res.output
    assert "41291881e13c6235ed47149cec903bee9493e45d9d7325587a9fa2e266c526c0" in res.output
    assert "3132786242 bytes" in res.output


def test_a_missing_extra_is_a_one_line_error(monkeypatch: pytest.MonkeyPatch) -> None:
    from crl_bench.schemas import VerifierConfig
    from crl_bench.verification.base import load_verifier_config
    from crl_bench.verification.minicheck import MiniCheckT5

    def gone(_name: str) -> str:
        raise metadata.PackageNotFoundError

    monkeypatch.setattr(metadata, "version", gone)
    cfg: VerifierConfig = load_verifier_config(REPO / "configs" / "verifier.yaml")[0]
    with pytest.raises(DenseUnavailableError, match="uv sync --extra verify") as exc:
        MiniCheckT5(cfg)
    assert "\n" not in str(exc.value)
    assert str(DenseUnavailableError()) == (
        "dense retrieval needs the extra: install with uv sync --extra dense"
    )


def test_minicheck_and_the_verify_modules_import_without_torch() -> None:
    code = (
        "import sys\n"
        "sys.modules['torch'] = None\n"
        "sys.modules['transformers'] = None\n"
        "import crl_bench.verification.minicheck, crl_bench.verification.run, "
        "crl_bench.verification.cli_support, crl_bench.verification.chunking, crl_bench.cli\n"
        "print('ok')\n"
    )
    res = subprocess.run(  # noqa: S603
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, check=False,
        cwd=REPO, env={"PATH": "", "PYTHONPATH": str(REPO / "src")},
    )  # fmt: skip
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == "ok"


def test_non_ok_records_are_counted_not_hidden(
    tmp_path: Path, store_and_bundle: tuple[ChunkStore, Any]
) -> None:
    cs, bundle = store_and_bundle
    m, store, resolved, ctx = _setup(tmp_path, bundle, cs, "not json at all")
    res = _verify(m, resolved, store, ctx, cs, FakeVerifier({}), VerifierCache(tmp_path / "v"))
    assert (res.records, res.skipped_not_ok, res.pairs) == (0, 3, 0)
    assert "not ok 3" in "\n".join(res.lines())


def test_run_verify_refuses_an_unignored_cache_and_an_unknown_model(tmp_path: Path) -> None:
    from crl_bench.runs.report import UnignoredOutputError
    from crl_bench.verification.cli_support import run_verify

    def go(model: str | None, ignored: bool) -> list[str]:
        return run_verify(
            matrix="smoke-dev-t4", model=model, condition="retrieval",
            verifier_path=REPO / "configs" / "verifier.yaml",
            matrix_path=REPO / "configs" / "runs.yaml", runs_dir=tmp_path / "runs",
            cache_dir=tmp_path / "elsewhere", manifest_dir=REPO / "data" / "manifests",
            gold_dir=REPO / "data" / "gold", contexts_dir=REPO / "data" / "contexts",
            corpus_dir=REPO / "data" / "corpus",
            retrieval_config=REPO / "configs" / "retrieval.yaml", export="2026-10-05",
            tag_exists=lambda _t: True,
            verifier_factory=lambda _c: FakeVerifier({}), is_ignored=lambda _p: ignored,
        )  # fmt: skip

    with pytest.raises(MatrixError, match="not in matrix"):
        go("no-such-model", True)
    with pytest.raises(UnignoredOutputError, match="not git-ignored"):
        go(None, False)
