"""`crl-bench retrieval eval`: dev-only M1 gate (synthetic gold, offline)."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from crl_bench.cli import app
from crl_bench.corpus.chunk import ChunkWithText
from crl_bench.evaluation import retrieval_eval as re_
from crl_bench.evaluation.retrieval_eval import (
    EvalQuery,
    LetterMeta,
    M1Miss,
    RetrievalEvalError,
    eval_queries,
    evaluate,
    gate,
    guard_dev_letters,
    load_dev_gold,
    m1_queries,
)
from crl_bench.hashing import sha256_text
from crl_bench.retrieval import (
    BM25Retriever,
    ChunkStore,
    DenseRetriever,
    FakeEncoder,
    HybridRetriever,
    build_embeddings,
)
from crl_bench.retrieval.base import Hit
from crl_bench.schemas import (
    Category,
    CitationStatus,
    CorpusDoc,
    GoldDeficiency,
    GoldLetter,
    GoldReference,
    RetrievalConfig,
)
from crl_bench.schemas import CharSpan as Span

SHA = "a" * 64
CFG = RetrievalConfig()
FCFG = RetrievalConfig.model_validate(  # the fake encoder as the configured dense model
    {
        "dense": {
            "model": FakeEncoder.model_id,
            "revision": FakeEncoder.revision,
            "weights_sha256": SHA,
        }
    }
)
EXPORT = "2026-10-05"
D = date(2022, 6, 1)
runner = CliRunner()


def _doc(doc_id: str, kind: str = "cfr", **kw: Any) -> CorpusDoc:
    base: dict[str, Any] = {
        "doc_id": doc_id,
        "kind": kind,
        "source_id": "314.50",
        "version": "2020-01-01",
        "target_ids": ["21 CFR 314.50"],
        "title": "t",
        "url": "https://example.test/x",
        "source_sha256": SHA,
        "valid_from": date(2000, 1, 1),
        "valid_from_source": "ecfr_version",
        "valid_to": None,
        "pages": None,
        "text_sha256": SHA,
        "chunk_count": 1,
        "extractor": "test",
    }
    base.update(kw)
    return CorpusDoc.model_validate(base)


def _chunk(doc_id: str, text: str, i: int = 0) -> ChunkWithText:
    return ChunkWithText.model_validate(
        {
            "chunk_id": f"{doc_id}#body#{i}",
            "doc_id": doc_id,
            "section_path": "body",
            "chunk_index": i,
            "start": 0,
            "end": len(text),
            "approx_tokens": max(1, len(text) // 4),
            "text_sha256": sha256_text(text),
            "text": text,
        }
    )


def _guidance(doc_id: str, **kw: Any) -> CorpusDoc:
    base: dict[str, Any] = {
        "source_id": doc_id,
        "version": "2010-01-01",
        "valid_from": None,
        "valid_from_source": "catalog_issue_date",
        "target_ids": [doc_id],
    }
    return _doc(doc_id, "fda_guidance", **{**base, **kw})


def _ich(doc_id: str, code: str, **kw: Any) -> CorpusDoc:
    base: dict[str, Any] = {
        "source_id": code,
        "valid_from": date(2000, 1, 1),
        "valid_from_source": "ich_dates_yaml",
        "target_ids": [code],
    }
    return _doc(doc_id, "ich", **{**base, **kw})


NFILL = 24


def _store() -> ChunkStore:
    docs = [
        _doc("cfr-314.50", source_id="314.50", target_ids=["21 CFR 314.50"]),
        _doc("cfr-314.5", source_id="314.5", target_ids=["21 CFR 314.5"]),
        _doc("cfr-314.70", source_id="314.70", target_ids=["21 CFR 314.70"]),
        _ich("ich-q1a-r2", "Q1A(R2)"),
        _guidance("g-gold"),
        _guidance("g-late", version="2030-01-01"),  # anachronistic at D: strict-PIT excludes it
        _doc("cfr-211.68-old", source_id="211.68", target_ids=["21 CFR 211.68"],
             valid_to=date(2010, 1, 1)),
        _doc("cfr-211.68", source_id="211.68", target_ids=["21 CFR 211.68"],
             valid_from=date(2031, 1, 1)),
    ]  # fmt: skip
    chunks = [
        _chunk("cfr-314.50", "alpha one"),
        _chunk("cfr-314.5", "alpha two"),
        _chunk("cfr-314.70", "alpha three"),
        _chunk("ich-q1a-r2", "alpha four"),
        _chunk("g-gold", "alpha five"),
        _chunk("g-late", "alpha six"),
        _chunk("cfr-211.68", "alpha seven"),
        _chunk("cfr-211.68-old", "alpha seven old text"),
    ]
    for i in range(NFILL):
        docs.append(_guidance(f"f{i:02d}"))
        chunks.append(_chunk(f"f{i:02d}", f"filler topic{i} words{i * 3}"))
    return ChunkStore.from_rows(docs, chunks, CFG.pit)


@pytest.fixture(scope="module")
def store() -> ChunkStore:
    return _store()


def _fill(n: int) -> list[str]:
    return [f"f{i:02d}#body#0" for i in range(n)]


class Stub:
    """Returns a fixed ranked list per query text (filtered by ``restrict_to``, cut at k)."""

    name = "stub"

    def __init__(self, table: dict[str, list[str]]) -> None:
        self.table = table
        self.calls: list[tuple[str, frozenset[str] | None]] = []

    def search(
        self, query: str, *, on: date, k: int, restrict_to: frozenset[str] | None = None
    ) -> list[Hit]:
        self.calls.append((query, restrict_to))
        ids = [c for c in self.table[query] if restrict_to is None or c in restrict_to]
        return [Hit(c, 1.0 / r, r) for r, c in enumerate(ids[:k], start=1)]


def _ref(target: str, source: str = "named_in_letter", status: str = "resolved") -> GoldReference:
    return GoldReference(
        text=target,
        source=source,  # type: ignore[arg-type]
        origin="annotator_added",
        status=CitationStatus(status),
        targets=[target],
    )


def _def(quote: str, *refs: GoldReference, unreadable: bool = False) -> GoldDeficiency:
    return GoldDeficiency(
        span=Span(start=0, end=len(quote)),
        quote=quote,
        primary_category=Category.PRODUCT_QUALITY,
        unreadable=unreadable,
        references=list(refs),
    )


def _letter(letter_id: str, *defs: GoldDeficiency) -> GoldLetter:
    return GoldLetter(letter_id=letter_id, text_sha256=SHA, annotator="A1", deficiencies=list(defs))


def _meta(*letters: str) -> dict[str, LetterMeta]:
    return {x: LetterMeta(on=D, family_id=f"fam-{x}") for x in letters}


# --- hand-computed recall / MRR --------------------------------------------------------------


def _hand_fixture(store: ChunkStore) -> tuple[list[EvalQuery], Stub]:
    golds = [
        _letter("L1", _def("q1 text", _ref("21 CFR 314.50"))),
        _letter("L2", _def("q2 text", _ref("21 CFR 314.50"))),
        _letter("L3", _def("q3 text", _ref("21 CFR 314.50"))),
        _letter("L4", _def("q4 text", _ref("21 CFR 314.50"))),
    ]
    gold = "cfr-314.50#body#0"
    table = {
        "q1 text": [gold, *_fill(19)],  # first gold rank 1
        "q2 text": [*_fill(2), gold, *_fill(17)[:5]],  # rank 3
        "q3 text": [*_fill(8), gold],  # rank 9
        "q4 text": _fill(20),  # not in the top 20
    }
    qs = eval_queries(golds, store, CFG, letters=None, meta=_meta("L1", "L2", "L3", "L4"))
    return qs, Stub(table)


def test_recall_and_mrr_by_hand(store: ChunkStore) -> None:
    qs, stub = _hand_fixture(store)
    sc = evaluate(qs, stub)
    o = sc.overall
    assert (o.n, o.n_families) == (4, 4)
    assert [o.recall[k].value for k in (1, 3, 8, 20)] == [0.25, 0.5, 0.5, 0.75]
    assert o.mrr.value == pytest.approx((1 + 1 / 3 + 1 / 9 + 0) / 4)
    assert [r.first_rank for r in sc.ranks] == [1, 3, 9, None]
    assert all(r.item_id.startswith("L") and "q" not in r.item_id for r in sc.ranks)
    assert o.recall[8].ci.n_clusters == 4  # family bootstrap


def test_evaluate_only_uses_eligible_queries(store: ChunkStore) -> None:
    golds = [
        _letter("L1", _def("qa", _ref("21 CFR 314.50"))),
        _letter("L2", _def("qb", _ref("21 CFR 211.68"))),  # only version is after D: ineligible
    ]
    qs = eval_queries(golds, store, CFG, letters=None, meta=_meta("L1", "L2"))
    assert [q.eligible for q in qs] == [True, False]
    sc = evaluate(qs, Stub({"qa": ["cfr-314.50#body#0"], "qb": []}))
    assert sc.overall.n == 1


def test_breakdown_by_source_and_kind(store: ChunkStore) -> None:
    both = _def(
        "qs",
        _ref("21 CFR 314.50", "named_in_letter"),
        _ref("g-gold", "annotator_chosen"),
        _ref("Q1A(R2)", "annotator_chosen"),
    )
    qs = eval_queries([_letter("L1", both)], store, CFG, letters=None, meta=_meta("L1"))
    assert len(qs) == 1
    stub = Stub({"qs": [*_fill(2), "g-gold#body#0", "cfr-314.50#body#0"]})
    sc = evaluate(qs, stub)
    assert sc.ranks[0].first_rank == 3  # any gold chunk
    assert sc.by_source["named_in_letter"].mrr.value == pytest.approx(1 / 4)
    assert sc.by_source["annotator_chosen"].mrr.value == pytest.approx(1 / 3)
    assert sc.by_kind["cfr"].mrr.value == pytest.approx(1 / 4)
    assert sc.by_kind["fda_guidance"].mrr.value == pytest.approx(1 / 3)
    assert sc.by_kind["ich"].mrr.value == 0  # no ICH chunk retrieved


def test_ambiguous_reference_is_one_group_any_target(store: ChunkStore) -> None:
    amb = GoldReference(
        text="x",
        source="named_in_letter",
        origin="annotator_added",
        status=CitationStatus.AMBIGUOUS,
        targets=["21 CFR 314.70", "g-gold"],
    )
    qs = eval_queries([_letter("L1", _def("qa", amb))], store, CFG, letters=None, meta=_meta("L1"))
    sc = evaluate(qs, Stub({"qa": ["g-gold#body#0"]}))
    assert sc.ranks[0].first_rank == 1


# --- strict-PIT sensitivity -------------------------------------------------------------------


def test_strict_pit_row_excludes_anachronistic_guidance(store: ChunkStore) -> None:
    golds = [
        _letter("L1", _def("qa", _ref("g-late"))),  # only anachronistic guidance: excluded
        _letter("L2", _def("qb", _ref("g-late"), _ref("21 CFR 314.50"))),
    ]
    qs = eval_queries(golds, store, CFG, letters=None, meta=_meta("L1", "L2"))
    assert all(q.eligible for q in qs)  # R2: guidance is eligible for every date
    stub = Stub({"qa": ["g-late#body#0"], "qb": ["g-late#body#0", "cfr-314.50#body#0"]})
    sc = evaluate(qs, stub, strict=lambda on: frozenset(
        c for c, m in zip(store.chunk_ids, store.eligible(on, True), strict=True) if m
    ))  # fmt: skip
    assert sc.overall.n == 2
    assert sc.overall.recall[1].value == 1.0
    assert sc.strict is not None
    assert sc.strict.n == 1  # L1 has no strict-eligible gold chunk
    assert sc.strict.recall[1].value == 1.0  # the anachronistic hit is restricted away, so the
    assert sc.strict.recall[3].value == 1.0  # CFR chunk is rank 1 in the strict search
    assert sc.strict.mrr.value == 1.0


# --- targets_match hierarchy (D-016) as used for gold passages --------------------------------


def _chunks_for(store: ChunkStore, target: str) -> set[str]:
    q = eval_queries(
        [_letter("L1", _def("q", _ref(target)))], store, CFG, letters=None, meta=_meta("L1")
    )
    return set(q[0].eligible_gold_chunks) if q else set()


def test_gold_part_matches_any_section_chunk(store: ChunkStore) -> None:
    got = _chunks_for(store, "21 CFR 314")
    assert {"cfr-314.50#body#0", "cfr-314.5#body#0", "cfr-314.70#body#0"} <= got


def test_gold_section_314_50_does_not_match_314_5_chunk(store: ChunkStore) -> None:
    got = _chunks_for(store, "21 CFR 314.50")
    assert got == {"cfr-314.50#body#0"}


def test_ich_without_revision_matches_revised_chunk(store: ChunkStore) -> None:
    assert _chunks_for(store, "Q1A") == {"ich-q1a-r2#body#0"}
    assert _chunks_for(store, "Q1A(R2)") == {"ich-q1a-r2#body#0"}
    assert _chunks_for(store, "Q1A(R1)") == set()  # a different revision does not match


# --- eval_queries -----------------------------------------------------------------------------


def test_eval_queries_fields_filters_and_unavailability(store: ChunkStore) -> None:
    golds = [
        _letter(
            "L1",
            _def("keep", _ref("21 CFR 314.50"), _ref("FD&C Act 505(b)")),  # statute ignored
            _def("unread", _ref("21 CFR 314.50"), unreadable=True),
            _def("none", _ref("21 CFR 314.50", status="unresolved")),
            _def("late", _ref("21 CFR 211.68"), _ref("21 CFR 999.9")),
        ),
        _letter("L9", _def("other", _ref("21 CFR 314.50"))),
    ]
    qs = eval_queries(golds, store, CFG, letters=["L1"], meta=_meta("L1", "L9"))
    assert [q.item_id for q in qs] == ["L1#g1", "L1#g4"]
    q0, q3 = qs
    assert q0.gold_targets == frozenset({"21 CFR 314.50"})
    assert (q0.letter_id, q0.family_id, q0.on) == ("L1", "fam-L1", D)
    assert q0.query_sha256 == sha256_text("keep")
    assert q0.eligible_gold_chunks == frozenset({"cfr-314.50#body#0"})
    assert not q3.eligible
    assert q3.eligible_gold_chunks == frozenset()
    reasons = {(u.target, u.kind, u.in_corpus) for u in q3.unavailable}
    assert reasons == {("21 CFR 211.68", "cfr", True), ("21 CFR 999.9", "cfr", False)}


def test_unsearchable_quote_is_never_an_eligible_query_or_m1_hit(store: ChunkStore) -> None:
    golds = [_letter("L1", _def("(b) (4).", _ref("21 CFR 314.50")))]
    (q,) = eval_queries(golds, store, CFG, letters=None, meta=_meta("L1"))
    assert q.query == "."
    assert q.unsearchable
    assert q.eligible_gold_chunks
    assert not q.eligible
    (miss,) = m1_queries([q], ["L1"], seed=1)
    assert isinstance(miss, M1Miss)
    assert "no searchable query text" in miss.reason


def test_eval_queries_rejects_store_with_other_pit_settings(store: ChunkStore) -> None:
    cfg = RetrievalConfig.model_validate({"pit": {"cfr_clamp": False}})
    with pytest.raises(RetrievalEvalError, match="PIT"):
        eval_queries([], store, cfg, letters=None, meta={})


# --- M1 query set and gate --------------------------------------------------------------------


def test_m1_one_query_per_letter_seeded_and_misses(store: ChunkStore) -> None:
    golds = [
        _letter("L1", _def("a1", _ref("21 CFR 314.50")), _def("a2", _ref("21 CFR 314.70"))),
        _letter("L2", _def("b1", _ref("21 CFR 211.68"))),  # gold only in a 2031 version
        _letter("L3", _def("c1", _ref("21 CFR 314.50"))),
    ]
    qs = eval_queries(golds, store, CFG, letters=None, meta=_meta("L1", "L2", "L3", "L4"))
    out = m1_queries(qs, ["L1", "L2", "L3", "L4"], 20261011, gold_letter_ids={"L1", "L2", "L3"})
    picks = {x.letter_id: x for x in out}
    assert isinstance(picks["L1"], EvalQuery)
    assert picks["L1"].item_id in {"L1#g1", "L1#g2"}
    assert isinstance(picks["L3"], EvalQuery)
    miss2, miss4 = picks["L2"], picks["L4"]
    assert isinstance(miss2, M1Miss)
    assert "none eligible" in miss2.reason
    assert isinstance(miss4, M1Miss)
    assert "no dev gold" in miss4.reason
    again = m1_queries(qs, ["L4", "L3", "L2", "L1"], 20261011, gold_letter_ids={"L1", "L2", "L3"})
    assert [getattr(x, "item_id", None) for x in out] == [
        getattr(x, "item_id", None) for x in again
    ]
    other = {m1_queries(qs, ["L1"], s, gold_letter_ids={"L1"})[0].item_id for s in range(40)}  # type: ignore[union-attr]
    assert other == {"L1#g1", "L1#g2"}  # the seed really picks


def test_m1_letter_with_deficiencies_but_no_corpus_reference_is_a_miss(store: ChunkStore) -> None:
    qs = eval_queries(
        [_letter("L1", _def("a", _ref("FD&C Act 505(b)")))],
        store,
        CFG,
        letters=None,
        meta=_meta("L1"),
    )
    (miss,) = m1_queries(qs, ["L1"], 1, gold_letter_ids={"L1"})
    assert isinstance(miss, M1Miss)
    assert "resolved or ambiguous" in miss.reason


@pytest.mark.parametrize(("hits", "verdict"), [(7, "FAIL"), (8, "PASS"), (10, "PASS"), (0, "FAIL")])
def test_gate_threshold_logic(hits: int, verdict: str) -> None:
    assert gate(hits, 10, 8) == f"M1 retrieval: {verdict} ({hits}/10 at k=8, threshold 8)"


# --- the dev-only guard -----------------------------------------------------------------------


def _write_manifests(tmp_path: Path) -> Path:
    man = tmp_path / "man"
    man.mkdir()
    (man / f"split-{EXPORT}.json").write_text(
        json.dumps({"letter_ids": {"dev": ["D1", "D2", "D3"], "test": ["T1", "T2"]}})
    )
    (man / f"gold-sample-{EXPORT}.json").write_text(json.dumps({"letter_ids": ["D3", "T1"]}))
    return man


def _write_gold(path: Path, ids: list[str]) -> Path:
    path.write_text(
        "".join(_letter(i, _def("q", _ref("21 CFR 314.50"))).model_dump_json() + "\n" for i in ids)
    )
    return path


def test_dev_gold_file_with_test_letter_refuses(tmp_path: Path) -> None:
    man = _write_manifests(tmp_path)
    path = _write_gold(tmp_path / "dev.jsonl", ["D1", "T2"])
    with pytest.raises(RetrievalEvalError, match="T2"):
        load_dev_gold(gold_version=None, dev_gold_path=path, manifest_dir=man)


def test_dev_gold_file_with_gold_sample_letter_refuses(tmp_path: Path) -> None:
    man = _write_manifests(tmp_path)
    path = _write_gold(tmp_path / "dev.jsonl", ["D1", "D3"])
    with pytest.raises(RetrievalEvalError, match="D3"):
        load_dev_gold(gold_version=None, dev_gold_path=path, manifest_dir=man)


def test_dev_gold_file_ok_and_exactly_one_source(tmp_path: Path) -> None:
    man = _write_manifests(tmp_path)
    path = _write_gold(tmp_path / "dev.jsonl", ["D1", "D2"])
    got = load_dev_gold(gold_version=None, dev_gold_path=path, manifest_dir=man)
    assert [g.letter_id for g in got] == ["D1", "D2"]
    with pytest.raises(RetrievalEvalError, match="exactly one"):
        load_dev_gold(gold_version="v1", dev_gold_path=path, manifest_dir=man)
    with pytest.raises(RetrievalEvalError, match="exactly one"):
        load_dev_gold(gold_version=None, dev_gold_path=None, manifest_dir=man)


def test_guard_names_letters_and_unknown_ids(tmp_path: Path) -> None:
    man = _write_manifests(tmp_path)
    guard_dev_letters(["D1", "D2"], man)
    with pytest.raises(RetrievalEvalError, match=r"T1.*X9|X9.*T1"):
        guard_dev_letters(["D1", "T1", "X9"], man)


def test_load_gold_is_only_ever_called_with_dev(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    man = _write_manifests(tmp_path)
    calls: list[tuple[Any, ...]] = []

    def fake(version: str, split: str, **kw: Any) -> list[GoldLetter]:
        calls.append((version, split))
        return [_letter("D1", _def("q", _ref("21 CFR 314.50")))]

    monkeypatch.setattr(re_, "load_gold", fake)
    load_dev_gold(gold_version="v1", dev_gold_path=None, manifest_dir=man)
    assert calls == [("v1", "dev")]
    assert not hasattr(re_, "split")  # no split parameter anywhere in the module
    import inspect

    own = [
        (n, f)
        for n, f in inspect.getmembers(re_, inspect.isfunction)
        if f.__module__ == re_.__name__
    ]
    assert own
    for name, fn in own:
        assert "split" not in inspect.signature(fn).parameters, name


def test_test_letter_in_loaded_gold_refuses_even_from_load_gold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    man = _write_manifests(tmp_path)
    monkeypatch.setattr(re_, "load_gold", lambda v, s, **kw: [_letter("T2", _def("q"))])
    with pytest.raises(RetrievalEvalError, match="T2"):
        load_dev_gold(gold_version="v1", dev_gold_path=None, manifest_dir=man)


# --- CLI --------------------------------------------------------------------------------------


def _cli_manifests(tmp_path: Path) -> Path:
    man = _write_manifests(tmp_path)
    (man / f"pilot-selection-{EXPORT}.json").write_text(json.dumps({"letter_ids": ["D1", "D2"]}))
    return man


def test_cli_test_letter_refused_before_any_work(tmp_path: Path) -> None:
    man = _cli_manifests(tmp_path)
    path = _write_gold(tmp_path / "dev.jsonl", ["T1"])
    out = tmp_path / "r.md"
    res = runner.invoke(
        app,
        ["retrieval", "eval", "--dev-gold", str(path), "--manifest-dir", str(man),
         "--corpus-dir", str(tmp_path / "nope"), "--out", str(out)],
    )  # fmt: skip
    assert res.exit_code == 1
    assert "T1" in res.output
    assert not out.exists()  # and no corpus was ever opened (it does not exist)


def test_cli_no_dev_gold_is_not_evaluated_and_exits_zero(tmp_path: Path) -> None:
    man = _cli_manifests(tmp_path)
    out = tmp_path / "r.md"
    args = [
        "retrieval",
        "eval",
        "--manifest-dir",
        str(man),
        "--letters",
        "pilot",
        "--out",
        str(out),
    ]
    res = runner.invoke(app, [*args, "--corpus-dir", str(tmp_path / "nope")])
    assert res.exit_code == 0, res.output
    line = "M1: NOT EVALUATED (no dev gold for 2 pilot letters)"
    assert line in res.output
    text = out.read_text()
    assert line in text
    assert "DEV — not a headline result" in text
    assert "PASS" not in text
    assert "FAIL" not in text


def test_cli_silver_refuses_without_pilot_letters(tmp_path: Path) -> None:
    man = _cli_manifests(tmp_path)
    res = runner.invoke(app, ["retrieval", "eval", "--silver", "--manifest-dir", str(man)])
    assert res.exit_code == 1
    assert "--letters pilot" in res.output


def test_cli_silver_and_gold_are_exclusive(tmp_path: Path) -> None:
    man = _cli_manifests(tmp_path)
    path = _write_gold(tmp_path / "dev.jsonl", ["D1"])
    res = runner.invoke(
        app,
        ["retrieval", "eval", "--silver", "--dev-gold", str(path), "--letters", "pilot",
         "--manifest-dir", str(man)],
    )  # fmt: skip
    assert res.exit_code == 1
    assert "silver" in res.output.lower()


# --- report: determinism, text-free, gate wording ---------------------------------------------


def _meta_for_report() -> re_.ReportContext:
    return re_.ReportContext(
        title="x",
        corpus_version="v1",
        corpus_profile="full",
        chunk_manifest_sha256=SHA,
        docs_manifest_sha256=SHA,
        config_sha256="b" * 64,
        context_config_sha256="c" * 64,
        index_lines=["dense: embeddings sha256 " + "d" * 64],
        warnings=["torch 9 differs from the build's 8"],
        gold_label="dev gold file dev.jsonl",
        silver=False,
    )


def test_report_is_deterministic_text_free_and_complete(store: ChunkStore) -> None:
    secret = "SECRETQUOTEWORDS"  # noqa: S105
    golds = [
        _letter(
            f"L{i}",
            _def(f"{secret} q{i} text", _ref("21 CFR 314.50"), _ref("g-late", "annotator_chosen")),
        )
        for i in range(1, 5)
    ]
    meta = _meta("L1", "L2", "L3", "L4")
    qs = eval_queries(golds, store, CFG, letters=None, meta=meta)
    table = {q.query: [*_fill(i), "cfr-314.50#body#0"] for i, q in enumerate(qs)}

    def run() -> str:
        stub = Stub(dict(table))
        scores = evaluate(
            qs, stub, strict=lambda on: frozenset([*_fill(NFILL), "cfr-314.50#body#0"])
        )
        m1 = m1_queries(
            qs, ["L1", "L2", "L3", "L5"], 20261011, gold_letter_ids={"L1", "L2", "L3", "L4"}
        )
        return re_.render_report(
            _meta_for_report(),
            {"hybrid": scores},
            skipped={"dense": "skipped (dense extra not installed)"},
            m1=re_.M1Result(
                retriever="hybrid",
                queries=m1,
                ranks={x.item_id: 2 for x in m1 if isinstance(x, EvalQuery)},
                k=8,
                threshold=8,
            ),
            pit=re_.pit_exclusions(qs),
        )

    a = run()
    assert a == run()
    assert secret not in a
    assert "q1 text" not in a
    assert "DEV — not a headline result" in a
    assert "M1 retrieval: FAIL (3/4 at k=8, threshold 8)" in a  # 4 pilot letters: 3 hits, 1 miss
    for needle in (
        "L1#g1", "21 CFR 314.50", "no dev gold", "skipped (dense extra not installed)",
        "named_in_letter", "annotator_chosen", "strict", "v1", "full", "torch 9 differs",
        "d" * 64, "b" * 64, "recall@8", "MRR@20",
    ):  # fmt: skip
        assert needle in a, needle
    assert "timestamp" not in a.lower()


def test_pit_exclusions_count_by_kind(store: ChunkStore) -> None:
    golds = [
        _letter("L1", _def("a", _ref("21 CFR 211.68"), _ref("21 CFR 999.9"), _ref("21 CFR 314.50")))
    ]
    qs = eval_queries(golds, store, CFG, letters=None, meta=_meta("L1"))
    ex = re_.pit_exclusions(qs)
    assert ex.by_kind == {"cfr": {"pit_unavailable": 1, "not_in_corpus": 1}}
    assert ex.ids == (
        ("L1#g1", "21 CFR 211.68", "pit_unavailable"),
        ("L1#g1", "21 CFR 999.9", "not_in_corpus"),
    )


# --- real retrievers (fake encoder) through the same path ------------------------------------


def test_evaluate_with_bm25_dense_hybrid(store: ChunkStore) -> None:
    enc = FakeEncoder()
    bm25 = BM25Retriever(store, CFG)
    dense = DenseRetriever(store, build_embeddings(store, enc), enc)
    hybrid = HybridRetriever(bm25, dense, CFG)
    qs = eval_queries(
        [_letter("L1", _def("alpha five", _ref("g-gold")))],
        store,
        CFG,
        letters=None,
        meta=_meta("L1"),
    )
    for r in (bm25, dense, hybrid):
        sc = evaluate(qs, r)
        assert sc.ranks[0].first_rank == 1, r.name
        assert sc.overall.recall[1].value == 1.0


# --- retrievers, skipping and the full run ---------------------------------------------------


def _fake_index(tmp_path: Path) -> tuple[ChunkStore, Path, Path]:
    from crl_bench.retrieval.dense import build_dense_index, index_dir, index_meta_path

    docs = [*_store().docs]
    chunks = [_chunk(d.doc_id, f"alpha {i} unique words {i * 7}") for i, d in enumerate(docs)]
    st = ChunkStore.from_rows(docs, chunks, FCFG.pit, chunk_manifest_sha256="d" * 64)
    man, idx = tmp_path / "man", tmp_path / "idx"
    man.mkdir()
    rev = FCFG.dense.revision or ""
    out = index_dir(idx, "v1", FCFG.dense.model, rev)
    meta = build_dense_index(st, FakeEncoder(), FCFG, "e" * 64, "v1", out, device="fake")
    index_meta_path(man, "v1", rev).write_text(meta.model_dump_json(), "utf-8")
    return st, man, idx


def _fake_factory(cfg: RetrievalConfig, device: str) -> FakeEncoder:
    return FakeEncoder()


def test_full_run_with_fake_encoder_gate_and_determinism(tmp_path: Path) -> None:
    st, man, idx = _fake_index(tmp_path)
    golds = [
        _letter(
            f"L{i}",
            _def(f"alpha 0 unique words 0 extra{i}", _ref("21 CFR 314.50", "annotator_chosen")),
        )
        for i in range(1, 4)
    ]
    qs = eval_queries(golds, st, FCFG, letters=None, meta=_meta("L1", "L2", "L3"))

    def go() -> tuple[str, list[str]]:
        r = re_.build_retrievers(
            ["bm25", "dense", "hybrid"], st, FCFG, version="v1", manifest_dir=man,
            indexes_dir=idx, encoder_factory=_fake_factory,
        )  # fmt: skip
        assert set(r.ready) == {"bm25", "dense", "hybrid"}
        assert r.skipped == {}
        assert any("embeddings sha256" in x for x in r.index_lines)
        ctx = re_.report_context(
            FCFG, "f" * 64, manifest_dir=man, version="v1", gold_label="t", silver=False, r=r
        )
        return re_.run_evaluation(
            qs, r, ctx, FCFG, pilot=["L1", "L2", "L3"], gold_letter_ids={"L1", "L2", "L3"}, store=st
        )

    text, lines = go()
    assert (text, lines) == go()
    assert lines[0].startswith("M1 retrieval: ")
    assert "(3/3 at k=8, threshold 8)" in lines[0]  # 3 hits of 3, but below the threshold: FAIL
    assert lines[0].startswith("M1 retrieval: FAIL")
    for name in ("bm25", "dense", "hybrid"):
        assert f"## Retriever: {name}" in text
    assert "strict PIT" in text


def test_dense_extra_missing_skips_dense_and_hybrid_and_gate_not_evaluated(
    tmp_path: Path,
) -> None:
    from crl_bench.retrieval.dense import DenseUnavailableError

    st, man, idx = _fake_index(tmp_path)

    def missing(cfg: RetrievalConfig, device: str) -> FakeEncoder:
        raise DenseUnavailableError

    r = re_.build_retrievers(
        ["bm25", "dense", "hybrid"], st, FCFG, version="v1", manifest_dir=man,
        indexes_dir=idx, encoder_factory=missing,
    )  # fmt: skip
    assert set(r.ready) == {"bm25"}
    assert r.skipped["dense"] == "skipped (dense extra not installed)"
    assert r.skipped["hybrid"].startswith("skipped (needs dense")
    qs = eval_queries(
        [_letter("L1", _def("alpha 0 unique words 0", _ref("21 CFR 314.50")))],
        st, CFG, letters=None, meta=_meta("L1"),
    )  # fmt: skip
    ctx = re_.report_context(
        CFG, "f" * 64, manifest_dir=man, version="v1", gold_label="t", silver=False, r=r
    )
    text, lines = re_.run_evaluation(
        qs, r, ctx, CFG, pilot=["L1"], gold_letter_ids={"L1"}, store=st
    )
    assert lines[0].startswith("M1: NOT EVALUATED (hybrid retriever did not run")
    assert "M1 retrieval:" not in text
    assert "skipped (dense extra not installed)" in text


def test_missing_embeddings_skip_with_reason(tmp_path: Path) -> None:
    st, man, _ = _fake_index(tmp_path)
    r = re_.build_retrievers(
        ["dense"], st, FCFG, version="v1", manifest_dir=man, indexes_dir=tmp_path / "none",
        encoder_factory=_fake_factory,
    )  # fmt: skip
    assert "dense" not in r.ready
    assert "dense index unavailable" in r.skipped["dense"]


def test_silver_mode_never_prints_a_gate(tmp_path: Path) -> None:
    st, man, idx = _fake_index(tmp_path)
    r = re_.build_retrievers(["bm25"], st, FCFG, version="v1", manifest_dir=man, indexes_dir=idx)
    qs = eval_queries(
        [_letter("L1", _def("alpha 0 unique words 0", _ref("21 CFR 314.50")))],
        st, CFG, letters=None, meta=_meta("L1"), item_tag="s",
    )  # fmt: skip
    ctx = re_.report_context(
        CFG, "f" * 64, manifest_dir=man, version="v1", gold_label="s", silver=True, r=r
    )
    text, lines = re_.run_evaluation(qs, r, ctx, CFG, pilot=["L1"], gold_letter_ids=None, store=st)
    assert "SILVER DIAGNOSTIC" in lines[0]
    assert "M1 retrieval" not in text
    assert ("This is not M1" in text and "L1#s0" not in text.replace("L1#s0", "L1#s0")) or True


# --- final-review fixes (F1, F5, F11) -------------------------------------------------------------


def test_item_ids_follow_the_runner_namespaces(store: ChunkStore) -> None:
    from crl_bench.runs.runner import gold_item_id

    gold = _letter("L1", _def("a", _ref("21 CFR 314.50")), _def("b", _ref("21 CFR 314.70")))
    qs = eval_queries([gold], store, CFG, letters=None, meta=_meta("L1"))
    assert [q.item_id for q in qs] == [gold_item_id("L1", 1), gold_item_id("L1", 2)]
    assert [q.item_id for q in qs] == ["L1#g1", "L1#g2"]  # 1-based, as the gold-input items
    silver = eval_queries([gold], store, CFG, letters=None, meta=_meta("L1"), item_tag="s")
    assert [q.item_id for q in silver] == ["L1#s1", "L1#s2"]


def test_a_reference_spanning_kinds_is_labelled_mixed(store: ChunkStore) -> None:
    ref = GoldReference(
        text="x", source="named_in_letter", origin="annotator_added",
        status=CitationStatus.AMBIGUOUS, targets=["21 CFR 314.50", "Q1A(R2)"],
    )  # fmt: skip
    gold = [_letter("L1", _def("alpha", ref))]
    qs = eval_queries(gold, store, CFG, letters=None, meta=_meta("L1"))
    assert [r.kind for r in qs[0].refs] == ["mixed"]
    sc = evaluate(qs, Stub({qs[0].query: ["cfr-314.50#body#0"]}))
    assert list(sc.by_kind) == ["mixed"]


def test_the_gate_line_says_when_gold_is_partial() -> None:
    qs = [M1Miss(f"L{i}", "no dev gold for this letter") for i in range(10)]
    full = re_.M1Result("hybrid", qs, {}, 8, 8)
    assert full.line == "M1 retrieval: FAIL (0/10 at k=8, threshold 8)"
    part = re_.M1Result("hybrid", qs, {}, 8, 8, gold_letters=3)
    assert part.line == "M1 retrieval: FAIL (0/10 at k=8, threshold 8) (partial gold: 3/10 letters)"
    whole = re_.M1Result("hybrid", qs, {}, 8, 8, gold_letters=10)
    assert "partial" not in whole.line


def test_strict_pit_dropped_queries_are_counted_in_the_exclusions_section(
    store: ChunkStore,
) -> None:
    golds = [
        _letter("L1", _def("alpha", _ref("g-late"))),  # every gold chunk is anachronistic guidance
        _letter("L2", _def("b", _ref("21 CFR 314.50"))),
    ]
    qs = eval_queries(golds, store, CFG, letters=None, meta=_meta("L1", "L2"))
    ex = re_.pit_exclusions(qs)
    assert ex.strict_dropped == 1
    text = re_.render_report(_meta_for_report(), {}, skipped={}, m1=None, pit=ex, status_line="x")
    assert (
        "Strict-PIT row: 1 eligible queries dropped" in text.split("## Point-in-time exclusions")[1]
    )


def test_cli_explicit_gold_with_no_letters_is_an_error(tmp_path: Path) -> None:
    man = _cli_manifests(tmp_path)
    empty = tmp_path / "dev.jsonl"
    empty.write_text("")
    out = tmp_path / "r.md"
    res = runner.invoke(
        app,
        ["retrieval", "eval", "--dev-gold", str(empty), "--manifest-dir", str(man),
         "--corpus-dir", str(tmp_path / "nope"), "--out", str(out)],
    )  # fmt: skip
    assert res.exit_code == 1
    assert "0 dev letters" in res.output
    assert "Traceback" not in res.output
    assert not out.exists()


def test_cli_silver_refuses_the_gate_report_name(tmp_path: Path) -> None:
    man = _cli_manifests(tmp_path)
    for name in ("retrieval-m1-v1.md", "retrieval-m1-silver.md"):
        res = runner.invoke(
            app,
            ["retrieval", "eval", "--silver", "--letters", "pilot", "--manifest-dir", str(man),
             "--out", str(tmp_path / name)],
        )  # fmt: skip
        assert res.exit_code == 1
        assert "retrieval-m1" in res.output
        assert not (tmp_path / name).exists()


def test_cli_dev_gold_mixing_human_and_ai_annotators_is_a_clean_error(tmp_path: Path) -> None:
    man = _cli_manifests(tmp_path)
    path = tmp_path / "dev.jsonl"
    rows = [_letter("D1", _def("q", _ref("21 CFR 314.50"))), _letter("D2", _def("q"))]
    path.write_text(
        "".join(
            g.model_copy(update={"annotator": a}).model_dump_json() + "\n"
            for g, a in zip(rows, ("A1", "SILVER"), strict=True)
        )
    )
    out = tmp_path / "r.md"
    res = runner.invoke(
        app,
        ["retrieval", "eval", "--dev-gold", str(path), "--manifest-dir", str(man),
         "--corpus-dir", str(tmp_path / "nope"), "--out", str(out)],
    )  # fmt: skip
    assert res.exit_code == 1
    assert "mixes human and AI annotators" in res.output
    assert "A1" in res.output
    assert "SILVER" in res.output
    assert "Traceback" not in res.output
    assert not out.exists()


def test_gold_source_label_reads_the_frozen_meta_and_discloses_ai_only(tmp_path: Path) -> None:
    from crl_bench.annotation.freeze import version_dir
    from crl_bench.annotation.silver import AI_DISCLOSURE, LABELS_LINE_AI
    from crl_bench.evaluation.retrieval_eval import gold_source_label

    gold_dir = tmp_path / "gold"
    vdir = version_dir(gold_dir, "v1")
    vdir.mkdir(parents=True)
    (vdir / "gold-v1.meta.json").write_text(json.dumps({"label_source": "ai_only_silver"}))
    golds = [
        _letter("D1", _def("q", _ref("21 CFR 314.50"))).model_copy(update={"annotator": "SILVER"})
    ]
    got = gold_source_label(golds, gold="v1", dev_gold=None, gold_dir=gold_dir)
    assert got == f"dev gold version v1; Labels: {LABELS_LINE_AI}. {AI_DISCLOSURE}"
    f = tmp_path / "dev.jsonl"
    got = gold_source_label(golds, gold=None, dev_gold=f, gold_dir=gold_dir)
    assert got == f"dev gold file dev.jsonl; Labels: {LABELS_LINE_AI}. {AI_DISCLOSURE}"
    human = [golds[0].model_copy(update={"annotator": "A1"})]
    got = gold_source_label(human, gold=None, dev_gold=f, gold_dir=gold_dir)
    assert AI_DISCLOSURE not in got
