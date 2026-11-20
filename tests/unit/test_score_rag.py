"""Score wiring for the retrieval conditions, dev gold files and the T1 condition fix."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from typer.testing import CliRunner

import crl_bench.evaluation.score as sc
from crl_bench.cli import app
from crl_bench.corpus.chunk import INDEX_VIEW_VERSION
from crl_bench.evaluation.retrieval_eval import LetterMeta
from crl_bench.evaluation.score import (
    DEV_BANNER,
    GoldItem,
    ScoreError,
    gold_cited_rate,
    in_context_rate,
    inserted_cited_rate,
    out_of_context_share,
    rag_sample,
    select_current,
)
from crl_bench.hashing import cache_key, sha256_bytes, sha256_text
from crl_bench.prompts import load_prompt
from crl_bench.references.resolve import Catalogs
from crl_bench.retrieval import BM25Retriever, ChunkStore
from crl_bench.runs.cache import ResponseCache
from crl_bench.runs.contexts import build_bundles, meta_path_for, render_bundles, write_bundles
from crl_bench.runs.runner import gold_items
from crl_bench.schemas import (
    ClassificationMappingOutput,
    Condition,
    ContextsMeta,
    RetrievalConfig,
    RunKey,
    RunRecord,
    Task,
)
from tests.unit.test_contexts_cli import SHA, _chunk, _doc
from tests.unit.test_score import (
    NOW,
    Q1,
    Q2,
    SCHEMA_SHA,
    TEXT,
    VERSION,
    _gold_letter,
    _t23,
)

EXPORT = "2026-10-05"
CFG = RetrievalConfig()
GOLD_CHUNK = "cfr-211.68-v2000#body#0"


@pytest.fixture(scope="module")
def store() -> ChunkStore:
    docs = [_doc("cfr-211.68-v2000", source_id="211.68", target_ids=["21 CFR 211.68"])]
    chunks = [_chunk("cfr-211.68-v2000", f"{Q2} {Q1}")]
    for i in range(30):
        name = f"g-fill{i:02d}"
        docs.append(
            _doc(name, kind="fda_guidance", source_id=name, target_ids=[name],
                 valid_from=None, valid_from_source="catalog_issue_date")
        )  # fmt: skip
        chunks.append(_chunk(name, f"stability facility inspection data t{i}"))
    return ChunkStore.from_rows(docs, chunks, CFG.pit)


def _golds() -> list[Any]:
    return [_gold_letter("crl-a"), _gold_letter("crl-b")]


def _bundles(store: ChunkStore, condition: Condition = Condition.RETRIEVAL) -> list[Any]:
    golds = _golds()
    meta = {
        x: LetterMeta(on=date(2020, 1, 1), family_id=f"fam-{x[-1]}") for x in ("crl-a", "crl-b")
    }
    return build_bundles(
        gold_items(golds), condition, golds=golds, cfg=CFG, store=store,
        retriever=BM25Retriever(store, CFG), corpus_version="v1", letter_meta=meta,
    )  # fmt: skip


def _item(letter: str, idx: int) -> GoldItem:
    g = next(x for x in _golds() if x.letter_id == letter)
    return GoldItem(f"{letter}#g{idx}", letter, f"fam-{letter[-1]}", g.deficiencies[idx - 1])


def _out(*ids: str) -> ClassificationMappingOutput:
    refs = [{"reference": "21 CFR 211.68", "citation_ids": list(ids)}] if ids else []
    return ClassificationMappingOutput.model_validate(_t23("product_quality", 0.9, refs))


def _doc_targets() -> dict[str, tuple[str, ...]]:
    return {"cfr-211.68-v2000": ("21 CFR 211.68",)}


def _scenario(store: ChunkStore) -> list[Any]:
    by = {b.item_id: b for b in _bundles(store)}

    def filler(item_id: str) -> str:
        return str(next(c for c in by[item_id].passage_ids if c != GOLD_CHUNK))

    def outside(item_id: str) -> str:
        return next(c for c in store.chunk_ids if c not in by[item_id].passage_ids)

    for i in by:
        assert GOLD_CHUNK in by[i].passage_ids  # the gold passage is in every context
    return [
        rag_sample(_item("crl-a", 1), _out(GOLD_CHUNK, filler("crl-a#g1"), outside("crl-a#g1")),
                   by["crl-a#g1"], _doc_targets()),
        rag_sample(_item("crl-a", 2), _out(), by["crl-a#g2"], _doc_targets()),
        rag_sample(_item("crl-b", 1), _out(filler("crl-b#g1")), by["crl-b#g1"], _doc_targets()),
        rag_sample(_item("crl-b", 2), _out(GOLD_CHUNK), by["crl-b#g2"], _doc_targets()),
    ]  # fmt: skip


def test_rag_metrics_match_hand_computed_values(store: ChunkStore) -> None:
    """Item crl-a#g1 cites 3 ids (2 in context, 1 out) including the gold passage, crl-a#g2
    cites none, crl-b#g1 cites one filler and crl-b#g2 cites the gold passage."""
    samples = _scenario(store)
    assert in_context_rate(samples) == pytest.approx(4 / 5)
    assert out_of_context_share(samples) == pytest.approx(1 / 3)  # 1 of the 3 citing samples
    # gold passage: only the two items whose gold has a corpus target are eligible (a#g2, b#g2)
    assert [s.cites_gold for s in samples] == [None, False, None, True]
    assert gold_cited_rate(samples) == pytest.approx(1 / 2)
    assert inserted_cited_rate(samples) is None  # RETRIEVAL inserts nothing


def test_oracle_inserted_gold_rate(store: ChunkStore) -> None:
    base = _gold_letter("crl-c")
    deficiency = base.deficiencies[1].model_copy(
        update={"quote": "stability facility inspection data t5"}
    )  # retrieval surfaces fillers, not the 211.68 chunk
    gold = base.model_copy(update={"deficiencies": [deficiency]})
    (b,) = build_bundles(
        gold_items([gold]), Condition.ORACLE, golds=[gold], cfg=CFG, store=store,
        retriever=BM25Retriever(store, CFG), corpus_version="v1",
        letter_meta={"crl-c": LetterMeta(on=date(2020, 1, 1), family_id="fam-c")},
    )  # fmt: skip
    assert b.inserted_gold == [GOLD_CHUNK]
    item = GoldItem("crl-c#g1", "crl-c", "fam-c", deficiency)
    samples = [
        rag_sample(item, _out(GOLD_CHUNK), b, _doc_targets()),
        rag_sample(item, _out(), b, _doc_targets()),
    ]
    assert inserted_cited_rate(samples) == pytest.approx(1 / 2)
    assert gold_cited_rate(samples) == pytest.approx(1 / 2)


def _rrec(
    item: str, trial: int, payload: dict[str, Any] | None, *, task: Task, cond: Condition,
    input_sha: str, prompt: str, params: dict[str, Any] | None = None,
) -> RunRecord:  # fmt: skip
    key = RunKey(
        task=task, condition=cond, item_id=item, model="fake", model_version=VERSION,
        prompt_sha256=prompt, input_sha256=input_sha, output_schema_sha256=SCHEMA_SHA,
        params={"temperature": 0.7, "seed": 100 + trial, "trial_id": trial, **(params or {})},
        trial_id=trial,
    )  # fmt: skip
    return RunRecord(
        key=key, cache_key=cache_key(key), status="ok",
        raw_response=None if payload is None else json.dumps(payload),
        started_at=NOW, finished_at=NOW,
    )  # fmt: skip


def _world(
    tmp_path: Path,
    store: ChunkStore,
    monkeypatch: pytest.MonkeyPatch,
    *,
    extra: Sequence[Any] = (),
    skip: Sequence[str] = (),
    drop_docs: Sequence[str] = (),
    golds_override: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Synthetic manifests, frozen bundles, T1 (closed-book) and T2 (retrieval) records."""
    golds = _golds()
    man = tmp_path / "man"
    man.mkdir(parents=True)
    (man / f"openfda-crl-{EXPORT}.jsonl").write_text("crl-a\ncrl-b\n", "utf-8")
    (man / f"split-{EXPORT}.json").write_text(
        json.dumps({"letter_ids": {"dev": ["crl-a", "crl-b"], "test": ["crl-t"]}})
    )
    (man / "corpus-v1.docs.jsonl").write_text(
        "".join(d.model_dump_json() + "\n" for d in store.docs if d.doc_id not in drop_docs),
        "utf-8",
    )
    letter = SimpleNamespace(
        letter=SimpleNamespace(text=TEXT), letter_date=date(2020, 1, 1), text_sha256="a" * 64
    )

    class _Rec:
        @staticmethod
        def model_validate_json(line: str) -> SimpleNamespace:
            return SimpleNamespace(
                letter_id=line, family_id=f"fam-{line[-1]}", source_archive="approved"
            )

    monkeypatch.setattr(sc, "LetterRecord", _Rec)
    monkeypatch.setattr(sc, "load_gold", lambda *a, **k: list(golds_override or golds))
    monkeypatch.setattr(
        sc, "committed_text_hashes", lambda *a, **k: {g.letter_id: "a" * 64 for g in golds}
    )
    monkeypatch.setattr(sc, "load_canonical", lambda *a, **k: {g.letter_id: letter for g in golds})
    bundles = _bundles(store)
    meta = ContextsMeta(
        corpus_version="v1", corpus_meta_sha256=SHA, chunk_manifest_sha256=SHA,
        docs_manifest_sha256=SHA, index_meta_sha256=None, index_view_version=INDEX_VIEW_VERSION,
        retriever="bm25", retrieval_config_sha256=bundles[0].retrieval_config_sha256,
        retrieval_config_file_sha256=SHA, condition=Condition.RETRIEVAL, split="dev",
        inputs="g", model=None, items_source="gold:v1:dev", n_items=len(bundles),
        bundles_sha256=SHA,
    )  # fmt: skip
    from crl_bench.runs.contexts import render_bundles

    meta = meta.model_copy(update={"bundles_sha256": sha256_text("")})
    import hashlib

    meta = meta.model_copy(
        update={"bundles_sha256": hashlib.sha256(render_bundles(bundles)).hexdigest()}
    )
    path = tmp_path / "ctx" / "contexts-v1-retrieval-dev-g.jsonl"
    write_bundles(path, meta_path_for(path), bundles, meta)
    t1p, t23p = load_prompt("t1_extraction.v2"), load_prompt("t2t3_classify_map_rag.v1")
    cache = ResponseCache(tmp_path / "runs" / "cache")
    t1_out = {
        "deficiencies": [
            {"quote": Q1, "summary": "s", "fda_requests": []},
            {"quote": Q2, "summary": "s", "fda_requests": []},
        ],
        "abstain_reason": None,
    }
    params = {
        "corpus_version": "v1",
        "retrieval_config_sha256": meta.retrieval_config_sha256,
        "index_view_version": INDEX_VIEW_VERSION,
    }
    recs = [
        _rrec(g.letter_id, 0, t1_out, task=Task.T1_EXTRACTION, cond=Condition.CLOSED_BOOK,
              input_sha=sha256_text('{"letter_text":' + json.dumps(TEXT) + "}"),
              prompt=t1p.sha256)
        for g in golds
    ]  # fmt: skip
    by = {b.item_id: b for b in bundles}
    for item_id, b in by.items():
        if item_id in skip:
            continue
        recs.append(
            _rrec(item_id, 0, _t23("product_quality", 0.9), task=Task.T2_CLASSIFICATION,
                  cond=Condition.RETRIEVAL, input_sha=str(b.input_sha256),
                  prompt=t23p.sha256, params=params)
        )  # fmt: skip
    for r in (*recs, *extra):
        cache.put(r)
    return {"man": man, "path": path, "params": params, "by": by, "t23p": t23p, "bundles": bundles}


def _score(tmp_path: Path, w: dict[str, Any], catalogs: Catalogs | None = None, **over: Any) -> str:
    args: dict[str, Any] = {
        "gold_version": "v1", "split": "dev", "model": "fake", "model_version": None,
        "condition": Condition.RETRIEVAL, "t1_prompt": "t1_extraction.v2",
        "t23_prompt": "t2t3_classify_map_rag.v1", "trials": 1, "headline": None,
        "gold_dir": tmp_path / "gold", "manifest_dir": w["man"], "interim_dir": tmp_path / "i",
        "catalog_dir": tmp_path, "runs_dir": tmp_path / "runs", "export": EXPORT,
        "n_resamples": 20, "contexts": w["path"], "catalogs": catalogs,
        "tag_exists": lambda _t: True,
    }  # fmt: skip
    return sc.run_score(**{**args, **over})


def test_retrieval_score_has_t1_samples_and_no_missing_t1(
    tmp_path: Path, store: ChunkStore, monkeypatch: pytest.MonkeyPatch, real_catalogs: Catalogs
) -> None:
    w = _world(tmp_path, store, monkeypatch)
    text = _score(tmp_path, w, real_catalogs)
    assert "T1 is always scored closed-book" in text
    assert "missing 0 (absent 0, error 0)" in text  # T1 under CLOSED_BOOK, T2 under the bundles
    assert "expected samples (1 trial(s)" in text
    assert "## Retrieval citations (C7)" in text
    assert "gold items without a frozen bundle (not scored): 0" in text
    assert f"index view {INDEX_VIEW_VERSION}" in text
    assert "- excluded stale records: 0" in text
    assert "micro precision" in text  # T1 samples exist
    assert Q1[:30] not in text


def test_records_of_other_inputs_or_params_are_stale(
    tmp_path: Path, store: ChunkStore, monkeypatch: pytest.MonkeyPatch, real_catalogs: Catalogs
) -> None:
    probe = _world(tmp_path / "probe", store, monkeypatch)
    t23p = probe["t23p"]
    b = probe["by"]["crl-a#g1"]
    other_passages = _rrec(
        "crl-a#g1", 0, _t23("labeling", 0.5), task=Task.T2_CLASSIFICATION,
        cond=Condition.RETRIEVAL, input_sha="f" * 64, prompt=t23p.sha256, params=probe["params"],
    )  # fmt: skip
    other_view = _rrec(
        "crl-a#g1", 0, _t23("labeling", 0.5), task=Task.T2_CLASSIFICATION,
        cond=Condition.RETRIEVAL, input_sha=str(b.input_sha256), prompt=t23p.sha256,
        params={**probe["params"], "index_view_version": "index-0"},
    )  # fmt: skip
    w = _world(tmp_path / "real", store, monkeypatch, extra=[other_passages, other_view])
    text = _score(tmp_path / "real", w, real_catalogs)
    assert "- excluded stale records: 2" in text
    assert "- accuracy: 0.500" in text  # 2 of 4 right; the stale 'labeling' answers are not scored


def test_select_current_params_filter() -> None:
    recs = [
        _rrec("x#g1", 0, {}, task=Task.T2_CLASSIFICATION, cond=Condition.RETRIEVAL,
              input_sha="a" * 64, prompt="9" * 64, params={"index_view_version": v})
        for v in ("index-2", "index-1")
    ]  # fmt: skip
    kept, stale = select_current(
        recs, inputs={"x#g1": "a" * 64}, trials=None, model="fake", model_version=None,
        task=Task.T2_CLASSIFICATION, condition=Condition.RETRIEVAL, prompt_sha256="9" * 64,
        item_ids={"x#g1"}, params={"index_view_version": "index-2"},
    )  # fmt: skip
    assert len(kept) == 1
    assert stale == 1


# --- refusals --------------------------------------------------------------------------------


def _dev_file(tmp_path: Path, ids: list[str]) -> Path:
    path = tmp_path / "dev.jsonl"
    path.write_text("".join(_gold_letter(i).model_dump_json() + "\n" for i in ids))
    return path


def test_dev_gold_file_with_a_test_letter_refuses(tmp_path: Path) -> None:
    man = tmp_path / "man"
    man.mkdir()
    (man / f"split-{EXPORT}.json").write_text(
        json.dumps({"letter_ids": {"dev": ["crl-a"], "test": ["crl-t"]}})
    )
    with pytest.raises(ScoreError, match="crl-t"):
        sc.run_score(
            gold_version=None, dev_gold=_dev_file(tmp_path, ["crl-a", "crl-t"]), split="dev",
            model="fake", model_version=None, condition=Condition.CLOSED_BOOK,
            t1_prompt="t1_extraction.v2", t23_prompt="t2t3_classify_map_closed.v1", trials=1,
            headline=None, gold_dir=tmp_path, manifest_dir=man, interim_dir=tmp_path,
            catalog_dir=tmp_path, runs_dir=tmp_path, export=EXPORT, tag_exists=lambda _t: True,
        )  # fmt: skip


def test_test_split_with_dev_gold_refuses(tmp_path: Path) -> None:
    with pytest.raises(ScoreError, match="dev only"):
        sc.run_score(
            gold_version=None, dev_gold=_dev_file(tmp_path, ["crl-a"]), split="test",
            model="fake", model_version=None, condition=Condition.CLOSED_BOOK,
            t1_prompt="t1_extraction.v2", t23_prompt="t2t3_classify_map_closed.v1", trials=1,
            headline=None, gold_dir=tmp_path, manifest_dir=tmp_path, interim_dir=tmp_path,
            catalog_dir=tmp_path, runs_dir=tmp_path, export=EXPORT, tag_exists=lambda _t: True,
        )  # fmt: skip


def test_dev_headline_still_refuses_with_dev_gold(tmp_path: Path) -> None:
    res = CliRunner().invoke(
        app,
        ["score", "--split", "dev", "--dev-gold", str(_dev_file(tmp_path, ["crl-a"])),
         "--model", "m", "--headline", "--out", str(tmp_path / "x.md")],
    )  # fmt: skip
    assert res.exit_code == 1
    assert "never a headline" in res.output


def test_retrieval_condition_needs_contexts_and_test_needs_the_tag(
    tmp_path: Path, store: ChunkStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = _world(tmp_path, store, monkeypatch)
    with pytest.raises(ScoreError, match="needs --contexts"):
        _score(tmp_path, w, contexts=None)
    with pytest.raises(ScoreError, match="tag gold-v1"):
        _score(tmp_path, w, split="test", tag_exists=lambda _t: False)


def test_dev_report_carries_the_banner_for_a_dev_gold_file(
    tmp_path: Path, store: ChunkStore, monkeypatch: pytest.MonkeyPatch, real_catalogs: Catalogs
) -> None:
    w = _world(tmp_path, store, monkeypatch)
    monkeypatch.undo()  # use the real load_dev_gold; keep nothing patched but the loaders below
    monkeypatch.setattr(sc, "LetterRecord", SimpleNamespace(
        model_validate_json=lambda x: SimpleNamespace(
            letter_id=x, family_id=f"fam-{x[-1]}", source_archive="approved"
        )
    ))  # fmt: skip
    letter = SimpleNamespace(
        letter=SimpleNamespace(text=TEXT), letter_date=date(2020, 1, 1), text_sha256="a" * 64
    )
    monkeypatch.setattr(
        sc, "committed_text_hashes", lambda *a, **k: {"crl-a": "a" * 64, "crl-b": "a" * 64}
    )
    monkeypatch.setattr(sc, "load_canonical", lambda *a, **k: {"crl-a": letter, "crl-b": letter})
    text = sc.run_score(
        gold_version=None, dev_gold=_dev_file(tmp_path, ["crl-a", "crl-b"]), split="dev",
        model="fake", model_version=None, condition=Condition.RETRIEVAL,
        t1_prompt="t1_extraction.v2", t23_prompt="t2t3_classify_map_rag.v1", trials=1,
        headline=None, gold_dir=tmp_path, manifest_dir=w["man"], interim_dir=tmp_path,
        catalog_dir=tmp_path, runs_dir=tmp_path / "runs", export=EXPORT, n_resamples=20,
        contexts=w["path"], catalogs=real_catalogs, tag_exists=lambda _t: True,
    )  # fmt: skip
    assert text.startswith(f"> **{DEV_BANNER}**")
    assert "gold dev file dev.jsonl" in text


def test_a_record_with_only_another_param_is_missing_not_present(
    tmp_path: Path, store: ChunkStore, monkeypatch: pytest.MonkeyPatch, real_catalogs: Catalogs
) -> None:
    probe = _world(tmp_path / "probe", store, monkeypatch)
    variant = _rrec(
        "crl-a#g1", 0, _t23("labeling", 0.5), task=Task.T2_CLASSIFICATION,
        cond=Condition.RETRIEVAL, input_sha=str(probe["by"]["crl-a#g1"].input_sha256),
        prompt=probe["t23p"].sha256, params={**probe["params"], "index_view_version": "index-0"},
    )  # fmt: skip
    w = _world(tmp_path / "real", store, monkeypatch, extra=[variant], skip=["crl-a#g1"])
    text = _score(tmp_path / "real", w, real_catalogs)
    assert "missing 1 (absent 1, error 0)" in text  # matches the sha but not the index view
    assert "- excluded stale records: 1" in text


def test_a_bundle_built_from_another_quote_is_stale(
    tmp_path: Path, store: ChunkStore, monkeypatch: pytest.MonkeyPatch, real_catalogs: Catalogs
) -> None:
    g = _golds()
    edited = g[0].deficiencies[0].model_copy(update={"quote": Q1 + " (edited)"})
    g[0] = g[0].model_copy(update={"deficiencies": [edited, g[0].deficiencies[1]]})
    w = _world(tmp_path, store, monkeypatch, golds_override=g)
    text = _score(tmp_path, w, real_catalogs)
    assert "stale bundles, quote changed since they were built (not scored): 1" in text
    assert "gold items without a frozen bundle (not scored): 0" in text


def test_a_passage_document_missing_from_the_docs_manifest_raises(
    tmp_path: Path, store: ChunkStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = _world(tmp_path, store, monkeypatch, drop_docs=["g-fill00", "g-fill01", "g-fill02"])
    with pytest.raises(sc.DocsManifestMismatchError, match="docs manifest"):
        _score(tmp_path, w)


def _oracle_world(
    tmp_path: Path, store: ChunkStore, flip: bool
) -> tuple[Path, list[GoldItem], Path]:
    base = _gold_letter("crl-c")
    deficiency = base.deficiencies[1].model_copy(
        update={"quote": "stability facility inspection data t5"}
    )
    gold = base.model_copy(update={"deficiencies": [deficiency]})
    (b,) = build_bundles(
        gold_items([gold]), Condition.ORACLE, golds=[gold], cfg=CFG, store=store,
        retriever=BM25Retriever(store, CFG), corpus_version="v1",
        letter_meta={"crl-c": LetterMeta(on=date(2020, 1, 1), family_id="fam-c")},
    )  # fmt: skip
    if flip:
        b = b.model_copy(
            update={"passages": [p.model_copy(update={"is_gold": False}) for p in b.passages]}
        )
    man = tmp_path / "man"
    man.mkdir(parents=True)
    (man / "corpus-v1.docs.jsonl").write_text(
        "".join(d.model_dump_json() + "\n" for d in store.docs), "utf-8"
    )
    meta = ContextsMeta(
        corpus_version="v1", corpus_meta_sha256=SHA, chunk_manifest_sha256=SHA,
        docs_manifest_sha256=SHA, index_meta_sha256=None, index_view_version=INDEX_VIEW_VERSION,
        retriever="bm25", retrieval_config_sha256=b.retrieval_config_sha256,
        retrieval_config_file_sha256=SHA, condition=Condition.ORACLE, split="dev", inputs="g",
        model=None, items_source="x", n_items=1, bundles_sha256=sha256_bytes(render_bundles([b])),
    )  # fmt: skip
    path = tmp_path / "ctx" / "contexts-v1-oracle-dev-g.jsonl"
    write_bundles(path, meta_path_for(path), [b], meta)
    return path, [GoldItem("crl-c#g1", "crl-c", "fam-c", deficiency)], man


def test_oracle_gold_flags_must_agree_with_the_gold(tmp_path: Path, store: ChunkStore) -> None:
    ok, items, man = _oracle_world(tmp_path / "ok", store, flip=False)
    assert sc._load_rag(ok, Condition.ORACLE, "dev", items, man, None) is not None
    bad, items, man = _oracle_world(tmp_path / "bad", store, flip=True)
    with pytest.raises(sc.BundleGoldMismatchError, match="rebuild contexts"):
        sc._load_rag(bad, Condition.ORACLE, "dev", items, man, None)


def test_injected_chunk_store_verifies_the_bundles(
    tmp_path: Path, store: ChunkStore, monkeypatch: pytest.MonkeyPatch, real_catalogs: Catalogs
) -> None:
    w = _world(tmp_path, store, monkeypatch)
    # a store whose chunk text differs from the one the bundles were built on
    other = ChunkStore.from_rows(
        store.docs,
        [_chunk(store.docs[0].doc_id, "a different text")]
        + [_chunk(d.doc_id, f"stability facility inspection data t{i}")
           for i, d in enumerate(store.docs[1:])],
        CFG.pit,
    )  # fmt: skip
    with pytest.raises(ScoreError, match="verify-contexts"):
        _score(tmp_path, w, real_catalogs, chunk_store=other)
    text = _score(tmp_path, w, real_catalogs, chunk_store=store)
    assert "input hashes re-verified against the corpus text" in text


def test_one_gold_target_definition_for_the_oracle_check_and_the_metric() -> None:
    from crl_bench.retrieval.context import ordered_gold_targets
    from crl_bench.schemas import CitationStatus, GoldReference

    base = _gold_letter("crl-a").deficiencies[1]
    statute = GoldReference(
        text="section 505", source="named_in_letter", origin="annotator_added",
        status=CitationStatus.RESOLVED, targets=["FD&C Act 505(b)(2)"],
    )  # fmt: skip
    d = base.model_copy(update={"references": [*base.references, statute]})
    assert sc.corpus_gold_targets(d) == frozenset(ordered_gold_targets(d))
    assert sc.corpus_gold_targets(d) == frozenset({"21 CFR 211.68"})  # the statute is dropped
    statute_only = base.model_copy(update={"references": [statute]})
    assert sc.corpus_gold_targets(statute_only) == frozenset()


def test_a_bundle_that_disagrees_with_its_meta_is_refused_everywhere(
    tmp_path: Path, store: ChunkStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    from crl_bench.runs.contexts import BundleMetaMismatchError, load_contexts, read_bundles
    from crl_bench.schemas import RunMatrix

    w = _world(tmp_path, store, monkeypatch)
    bundles, meta = read_bundles(w["path"], meta_path_for(w["path"]))
    other = [b.model_copy(update={"corpus_version": "v2"}) for b in bundles]
    path = tmp_path / "ctx2" / "contexts-v1-retrieval-dev-g.jsonl"
    meta2 = meta.model_copy(update={"bundles_sha256": sha256_bytes(render_bundles(other))})
    write_bundles(path, meta_path_for(path), other, meta2)
    with pytest.raises(BundleMetaMismatchError, match="disagrees with its meta"):
        read_bundles(path, meta_path_for(path))
    m = RunMatrix.model_validate(
        {"name": "t", "split": "dev", "letters": "gold", "dev_gold": "x.jsonl", "tasks": ["T2"],
         "t23_inputs": ["gold"], "conditions": ["retrieval"], "corpus": "v1", "models": ["fake"],
         "trials": 1}
    )  # fmt: skip
    with pytest.raises(BundleMetaMismatchError):
        load_contexts(m, manifest_dir=tmp_path, contexts_root=tmp_path / "ctx2")
    with pytest.raises(BundleMetaMismatchError):
        _score(tmp_path, {**w, "path": path})
