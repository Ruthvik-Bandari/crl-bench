"""The demo: replay one letter from the cache (no model call), render it, guard blindness.

Synthetic golden world only: two recorded matrices (T1+T2, T1+T4) run once per module through
the real executor with ``RecordedProvider``; the demo then reads that cache.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from crl_bench.cli import app
from crl_bench.demo import (
    Action,
    Citation,
    DemoNotFoundError,
    DemoRefusedError,
    DemoReport,
    DemoSettings,
    Plan,
    Resolver,
    assemble,
    list_letters,
)
from crl_bench.demo_render import NO_TEXT, render_html, render_markdown
from crl_bench.providers.recorded import RecordedProvider
from crl_bench.retrieval.base import ChunkStore
from crl_bench.schemas import RunMatrix
from tests.golden_world import (
    EXPORT,
    GOLDEN,
    MODEL,
    T4_RESPONSES,
    GoldenRun,
    chunk_store,
    golden_cfg,
    golden_matrix,
    golden_t4_matrix,
    load_letters,
    run_golden,
)

HOSTILE = "<script>alert(1)</script>"
World = tuple[GoldenRun, DemoSettings]


def _world(work: Path, responses: Path, matrix: RunMatrix, name: str) -> World:
    """One recorded matrix run into ``work``, plus the yaml files the demo reads."""
    provider = RecordedProvider(responses)
    g = run_golden(work, lambda _a: nullcontext(provider), matrix=matrix)
    entry = {
        "split": "dev", "letters": "gold", "dev_gold": "gold.jsonl", "tasks": matrix.tasks,
        "t23_inputs": ["gold", "model"], "conditions": ["closed_book", "retrieval"],
        "models": [MODEL], "trials": 2, "corpus": "v1", "retriever": "bm25",
    }  # fmt: skip
    (work / "runs.yaml").write_text(yaml.safe_dump({name: entry}), "utf-8")
    cfg = golden_cfg().model_dump(mode="json", exclude={"name"}, exclude_none=True)
    (work / "models.yaml").write_text(yaml.safe_dump({MODEL: cfg}), "utf-8")
    s = DemoSettings(
        runs_dir=work / "runs", matrix_path=work / "runs.yaml", models_path=work / "models.yaml",
        manifest_dir=g.paths.man, interim_dir=g.paths.interim, corpus_dir=work / "no-corpus",
        contexts_dir=g.paths.ctx, export=EXPORT, matrices=(name,), tag_exists=lambda _t: False,
    )  # fmt: skip
    return g, s


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> World:
    """T1 + T4 (plans with citations)."""
    work = tmp_path_factory.mktemp("demo-t4")
    return _world(work, T4_RESPONSES, golden_t4_matrix(), "golden-t4")


@pytest.fixture(scope="module")
def world_t2(tmp_path_factory: pytest.TempPathFactory) -> World:
    """T1 + T2/T3 (category and guidance references)."""
    work = tmp_path_factory.mktemp("demo-t2")
    return _world(work, GOLDEN / "responses.jsonl", golden_matrix(), "golden")


def _letter() -> str:
    return load_letters()[0]["letter_id"]


def _cites(rep: DemoReport) -> list[Citation]:
    return [c for d in rep.deficiencies if d.plan for a in d.plan.actions for c in a.citations]


def test_assemble_joins_t1_and_t4_from_the_cache(world: World) -> None:
    _, s = world
    rep = assemble(_letter(), s)
    assert rep.model == MODEL
    assert rep.model_version
    assert rep.deficiencies
    assert all(d.plan and d.classification is None for d in rep.deficiencies)  # T4 matrix only
    d = rep.deficiencies[0]
    assert d.item_id == f"{_letter()}#d1"
    assert d.location is not None
    assert d.location.start is not None  # the quote is found in the synthetic letter text
    assert _cites(rep)


def test_t2_t3_matrix_shows_category_and_guidance_references(world_t2: World) -> None:
    _, s = world_t2
    rep = assemble(_letter(), s)
    assert all(d.classification and d.plan is None for d in rep.deficiencies)
    md = render_markdown(rep)
    assert "Category: " in md
    assert "Remediation plan: not in the cache." in md
    refs = [r for d in rep.deficiencies if d.classification for r in d.classification.references]
    assert refs
    assert all(c.doc_id for r in refs for c in r.citations)


def test_citations_resolve_to_doc_and_section_even_without_chunk_text(world: World) -> None:
    _, s = world
    rep = assemble(_letter(), s)
    known = [c for c in _cites(rep) if c.title is not None]
    assert known, "the recorded plans cite at least one corpus chunk"
    c = known[0]
    assert c.id.startswith(c.doc_id)
    assert c.section
    assert c.text is None  # no corpus_dir in this world: the chunk text is absent
    assert f"`{c.id}`" in render_markdown(rep)
    assert NO_TEXT in render_markdown(rep)
    assert NO_TEXT in render_html(rep)


def test_citation_text_shows_when_the_chunk_store_loads(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, s = world
    monkeypatch.setattr(ChunkStore, "load", classmethod(lambda *_a, **_k: chunk_store()))
    rep = assemble(_letter(), s, Resolver(s))
    shown = [c for c in _cites(rep) if c.text]
    assert shown
    assert all("SYNTHETIC CORPUS TEXT" in (c.text or "") for c in shown)
    assert "SYNTHETIC CORPUS TEXT" in render_markdown(rep)


def test_html_and_markdown_escape_hostile_text(world: World) -> None:
    _, s = world
    rep = assemble(_letter(), s)
    cite = Citation(
        id=f"{HOSTILE}#body#0", doc_id=HOSTILE, section="body", title=HOSTILE, kind="x",
        source_id=HOSTILE, text=HOSTILE,
    )  # fmt: skip
    plan = Plan(
        status=HOSTILE, abstain_reason=HOSTILE, assumptions=[HOSTILE],
        missing_information=[HOSTILE],
        actions=[Action(action=HOSTILE, basis=HOSTILE, addresses=[HOSTILE], citations=[cite])],
    )  # fmt: skip
    d = rep.deficiencies[0].model_copy(
        update={"quote": HOSTILE, "summary": HOSTILE, "fda_requests": [HOSTILE], "plan": plan}
    )
    bad = rep.model_copy(update={"letter_id": HOSTILE, "deficiencies": [d], "notes": [HOSTILE]})
    page = render_html(bad)
    for text in (page, render_markdown(bad)):
        assert "<script>" not in text
        assert "&lt;script&gt;" in text
    assert "src=" not in page
    assert "http://" not in page
    assert "https://" not in page
    assert "Content-Security-Policy" in page


def test_terminal_control_chars_are_stripped_from_model_output(world: World) -> None:
    _, s = world
    rep = assemble(_letter(), s)
    evil = "s\x1b[2J q\x1b]0;pwned\x07 c\x9b2J keep\ttab"
    d = rep.deficiencies[0].model_copy(update={"summary": evil, "quote": evil})
    bad = rep.model_copy(update={"deficiencies": [d], "notes": [evil]})
    for text in (render_markdown(bad), render_html(bad)):
        assert not any(c in text for c in "\x1b\x07\x9b")
        assert "pwned" in text  # printable remainder is kept
    assert "keep\ttab" in render_markdown(bad).replace("keep tab", "keep\ttab")


def test_a_non_dev_letter_is_refused_until_gold_v1_exists(world: World) -> None:
    _, s = world
    with pytest.raises(DemoRefusedError, match=r"^crl-syn-test-unused: refused.*gold-v1"):
        assemble("crl-syn-test-unused", s)
    with pytest.raises(DemoRefusedError):
        assemble("crl-not-a-letter", s)  # an unknown letter is not a dev letter either
    frozen = replace(s, tag_exists=lambda t: t == "gold-v1")
    with pytest.raises(DemoNotFoundError):  # past the guard, but nothing is cached for it
        assemble("crl-syn-test-unused", frozen)


def test_list_letters_is_dev_letters_with_cached_t1(world: World) -> None:
    _, s = world
    assert list_letters(s) == sorted(r["letter_id"] for r in load_letters())


def _args(s: DemoSettings, letter: str) -> list[str]:
    return [
        "demo", "show", letter, "--matrix", s.matrices[0], "--runs-dir", str(s.runs_dir),
        "--matrix-path", str(s.matrix_path), "--models-path", str(s.models_path),
        "--manifest-dir", str(s.manifest_dir), "--interim-dir", str(s.interim_dir),
        "--corpus-dir", str(s.corpus_dir), "--contexts-dir", str(s.contexts_dir),
    ]  # fmt: skip


def test_cli_show_prints_markdown_writes_html_and_refuses_a_test_letter(
    world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # the real repo is frozen and tagged since D-025: simulate the pre-freeze state
    import crl_bench.runs.matrix as rm

    real_git = rm._git  # type: ignore[attr-defined]
    monkeypatch.setattr(
        rm, "_git", lambda args, cwd: None if "refs/tags/gold-v1" in args else real_git(args, cwd)
    )
    _, s = world
    runner = CliRunner()
    res = runner.invoke(app, _args(s, _letter()))
    assert res.exit_code == 0, res.output
    assert res.output.startswith(f"# CRL demo: {_letter()}")
    out = tmp_path / "page.html"
    res = runner.invoke(app, [*_args(s, _letter()), "--html", "--out", str(out)])
    assert res.exit_code == 0, res.output
    assert out.read_text("utf-8").startswith("<!doctype html>")
    res = runner.invoke(app, _args(s, "crl-syn-test-unused"))
    assert res.exit_code == 1
    assert len(res.output.strip().splitlines()) == 1
    assert "gold-v1" in res.output
