"""``retrieval contexts``: provenance, frozen writes, the C1 locations and the test guard."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any, Literal

import pytest
from typer.testing import CliRunner

import crl_bench.runs.contexts as ctx_mod
import crl_bench.runs.matrix as matrix_mod
from crl_bench.cli import app
from crl_bench.corpus.chunk import INDEX_VIEW_VERSION, ChunkWithText
from crl_bench.evaluation.retrieval_eval import LetterMeta, RetrievalEvalError
from crl_bench.hashing import canonical_json, sha256_file, sha256_text
from crl_bench.retrieval import BM25Retriever, ChunkStore
from crl_bench.retrieval.context import ContextError, config_sha256
from crl_bench.runs.contexts import (
    EMPTY_QUERY,
    ContextsError,
    ContextsFrozenError,
    build_bundles,
    bundle_skips,
    contexts_path,
    generate_contexts,
    git_ignored,
    load_contexts,
    read_bundles,
    usable_bundles,
)
from crl_bench.runs.matrix import TestGateError, matrix_from_items
from crl_bench.runs.runner import context_item, gold_items
from crl_bench.schemas import (
    Category,
    CitationStatus,
    Condition,
    CorpusDoc,
    CorpusMeta,
    GoldDeficiency,
    GoldLetter,
    GoldReference,
    RetrievalConfig,
)
from crl_bench.schemas import CharSpan as Span

REPO = Path(__file__).resolve().parents[2]
EXPORT = "2026-10-05"
D = date(2022, 6, 1)
SHA = "a" * 64
QUOTE = "FDA may refuse to approve an NDA lacking adequate stability data for the drug product."
WORDS = ["stability", "approve", "refuse", "adequate", "data", "product", "drug", "NDA"]


def _doc(doc_id: str, **kw: Any) -> CorpusDoc:
    base: dict[str, Any] = {
        "doc_id": doc_id, "kind": "cfr", "source_id": "314.50", "version": "2020-01-01",
        "target_ids": ["21 CFR 314.50"], "title": "t", "url": "https://example.test/x",
        "source_sha256": SHA, "valid_from": date(2000, 1, 1), "valid_from_source": "ecfr_version",
        "valid_to": None, "pages": None, "text_sha256": SHA, "chunk_count": 1, "extractor": "test",
    }  # fmt: skip
    return CorpusDoc.model_validate({**base, **kw})


def _chunk(doc_id: str, text: str) -> ChunkWithText:
    return ChunkWithText.model_validate(
        {
            "chunk_id": f"{doc_id}#body#0", "doc_id": doc_id, "section_path": "body",
            "chunk_index": 0, "start": 0, "end": len(text), "approx_tokens": max(1, len(text) // 4),
            "text_sha256": sha256_text(text), "text": text,
        }
    )  # fmt: skip


@pytest.fixture(scope="module")
def store() -> ChunkStore:
    docs = [_doc("cfr-314.50-v2020")]
    chunks = [_chunk("cfr-314.50-v2020", "FDA may refuse to approve an NDA lacking adequate data")]
    for i in range(30):
        name = f"g-fill{i:02d}"
        docs.append(
            _doc(name, kind="fda_guidance", source_id=name, target_ids=[name],
                 valid_from=None, valid_from_source="catalog_issue_date")
        )  # fmt: skip
        chunks.append(_chunk(name, " ".join(WORDS[(i + j) % 8] for j in range(6)) + f" t{i}"))
    return ChunkStore.from_rows(docs, chunks, RetrievalConfig().pit)


def _gold(letter_id: str, *quotes: str) -> GoldLetter:
    ref = GoldReference(
        text="21 CFR 314.50", source="named_in_letter", origin="annotator_added",
        status=CitationStatus.RESOLVED, targets=["21 CFR 314.50"],
    )  # fmt: skip
    defs = [
        GoldDeficiency(
            span=Span(start=0, end=len(q)), quote=q, primary_category=Category.PRODUCT_QUALITY,
            unreadable=False, references=[ref],
        )
        for q in quotes
    ]  # fmt: skip
    return GoldLetter(letter_id=letter_id, text_sha256=SHA, annotator="A1", deficiencies=defs)


class Env:
    def __init__(self, tmp: Path) -> None:
        self.man = tmp / "man"
        self.man.mkdir()
        (self.man / f"split-{EXPORT}.json").write_text(
            json.dumps({"letter_ids": {"dev": ["D1", "D2"], "test": ["T1", "T2"]}})
        )
        (self.man / f"gold-sample-{EXPORT}.json").write_text(json.dumps({"letter_ids": ["T1"]}))
        meta = CorpusMeta(
            version="v1", profile="full", inputs_sha256={}, config_sha256=SHA,
            chunker_version="x", doc_count=1, chunk_count=1, counts_by_kind={"cfr": 1},
            docs_manifest_sha256="b" * 64, chunks_manifest_sha256="c" * 64,
        )  # fmt: skip
        (self.man / "corpus-v1.meta.json").write_text(meta.model_dump_json())
        self.config = tmp / "retrieval.yaml"
        self.config.write_text((REPO / "configs" / "retrieval.yaml").read_text("utf-8"))
        self.dev_gold = tmp / "dev.jsonl"
        self.dev_gold.write_text(
            "".join(
                _gold(i, QUOTE, QUOTE + " Again.").model_dump_json() + "\n" for i in ("D1", "D2")
            )
        )
        self.root = tmp / "ignored"

    def run(self, m: Any, cond: Condition, **kw: Any) -> list[ctx_mod.ContextsResult]:
        args: dict[str, Any] = {
            "models": None, "runs_dir": self.man / "runs", "manifest_dir": self.man,
            "corpus_dir": self.man, "indexes_dir": self.man, "gold_dir": self.man / "gold",
            "interim_dir": self.man / "interim",
            "export": EXPORT, "config_path": self.config, "contexts_root": self.root,
            "tag_exists": lambda _t: True, "is_ignored": lambda _p: True,
        }  # fmt: skip
        return generate_contexts(m, cond, **{**args, **kw})

    def items(self, cond: Condition = Condition.RETRIEVAL) -> Any:
        return matrix_from_items(f"dev-gold:{self.dev_gold}", cond, "v1", "bm25")


@pytest.fixture
def env(tmp_path: Path, store: ChunkStore, monkeypatch: pytest.MonkeyPatch) -> Env:
    monkeypatch.setattr(ChunkStore, "load", classmethod(lambda cls, *a, **k: store))
    monkeypatch.setattr(
        ctx_mod,
        "load_letter_meta",
        lambda *_a, **_k: {x: LetterMeta(on=D, family_id=x) for x in ("D1", "D2")},
    )
    return Env(tmp_path)


def test_meta_records_view_version_and_config_sha(env: Env) -> None:
    (res,) = env.run(env.items(), Condition.RETRIEVAL)
    meta = res.meta
    assert meta.index_view_version == INDEX_VIEW_VERSION
    assert meta.retrieval_config_sha256 == config_sha256(RetrievalConfig.model_validate(
        __import__("yaml").safe_load(env.config.read_text("utf-8"))
    ))  # fmt: skip
    assert meta.retrieval_config_file_sha256 == sha256_file(env.config)
    assert (meta.inputs, meta.model, meta.index_meta_sha256, meta.n_items) == ("g", None, None, 4)
    assert meta.items_source == "dev-gold:dev.jsonl"
    assert read_bundles(res.path, res.meta_path)[1] == meta


def test_input_sha256_is_the_hash_of_the_context_item_fields(env: Env, store: ChunkStore) -> None:
    (res,) = env.run(env.items(), Condition.RETRIEVAL)
    bundles, _ = read_bundles(res.path, res.meta_path)
    quotes = {i.item_id: i.fields["deficiency_text"] for i in gold_items([_gold("D1", QUOTE)])}
    b = next(x for x in bundles if x.item_id == "D1#g1")
    fields = dict(context_item(b, quotes["D1#g1"], store).fields)
    assert b.input_sha256 == sha256_text(canonical_json(fields))


def test_rerun_is_byte_identical_and_a_noop(env: Env) -> None:
    (first,) = env.run(env.items(), Condition.RETRIEVAL)
    before = (first.path.read_bytes(), first.meta_path.read_bytes())
    (again,) = env.run(env.items(), Condition.RETRIEVAL)
    assert again.status == "unchanged"
    assert (again.path.read_bytes(), again.meta_path.read_bytes()) == before


def test_changed_config_refuses_and_writes_nothing(env: Env) -> None:
    (first,) = env.run(env.items(), Condition.RETRIEVAL)
    before = first.path.read_bytes()
    env.config.write_text(env.config.read_text("utf-8").replace("k1: 1.5", "k1: 1.4"))
    with pytest.raises(ContextsFrozenError, match="delete the meta to re-freeze deliberately"):
        env.run(env.items(), Condition.RETRIEVAL)
    assert first.path.read_bytes() == before


def test_path_that_is_not_ignored_refuses(env: Env) -> None:
    with pytest.raises(ContextsError, match="not git-ignored"):
        env.run(env.items(), Condition.RETRIEVAL, is_ignored=lambda _p: False)
    assert not env.root.exists()


def test_oracle_with_model_inputs_refuses(env: Env) -> None:
    with pytest.raises(ContextsError, match="gold inputs only"):
        contexts_path(
            "v1", Condition.ORACLE, "dev", "d", "m",
            manifest_dir=env.man, contexts_root=env.root, is_ignored=lambda _p: True,
        )  # fmt: skip
    with pytest.raises(ContextsError, match="gold inputs only"):
        env.run(env.items(Condition.ORACLE), Condition.ORACLE, models=["items"])


def test_oracle_for_test_refuses_without_frozen_gold_and_without_tag(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    m = matrix_from_items("gold:v1:test", Condition.ORACLE, "v1", "bm25")
    with pytest.raises(TestGateError, match="does not load"):
        env.run(m, Condition.ORACLE)
    monkeypatch.setattr(matrix_mod, "load_gold", lambda *a, **k: [_gold("T1", QUOTE)])
    with pytest.raises(TestGateError, match="gold-v1"):
        env.run(m, Condition.ORACLE, tag_exists=lambda _t: False)
    assert not env.root.exists()


def test_dev_gold_file_with_a_test_letter_refuses(env: Env) -> None:
    env.dev_gold.write_text(_gold("T2", QUOTE).model_dump_json() + "\n")
    with pytest.raises(RetrievalEvalError, match="T2"):
        env.run(env.items(), Condition.RETRIEVAL)


def test_retrieval_and_oracle_share_k_and_order_seed(env: Env, store: ChunkStore) -> None:
    (r,) = env.run(env.items(), Condition.RETRIEVAL)
    (o,) = env.run(env.items(Condition.ORACLE), Condition.ORACLE)
    rb = {b.item_id: b for b in read_bundles(r.path, r.meta_path)[0]}
    ob = {b.item_id: b for b in read_bundles(o.path, o.meta_path)[0]}
    assert rb.keys() == ob.keys()
    for item_id, b in rb.items():
        assert len(b.passages) == len(ob[item_id].passages)
        assert b.order_seed == ob[item_id].order_seed == sha256_text(item_id)


def test_undated_letter_refuses(store: ChunkStore) -> None:
    cfg = RetrievalConfig()
    with pytest.raises(ContextsError, match="undated"):
        build_bundles(
            gold_items([_gold("D1", QUOTE)]), Condition.RETRIEVAL, golds=[], cfg=cfg, store=store,
            retriever=BM25Retriever(store, cfg), corpus_version="v1", letter_meta={},
        )  # fmt: skip


def test_locations_follow_c1(tmp_path: Path) -> None:
    man, root = tmp_path / "m", tmp_path / "c"
    seen: list[Path] = []

    def spy(p: Path) -> bool:
        seen.append(p)
        return True

    d_path, d_meta = contexts_path(
        "v1", Condition.RETRIEVAL, "dev", "d", "mod",
        manifest_dir=man, contexts_root=root, is_ignored=spy,
    )  # fmt: skip
    assert d_path == man / "contexts" / "contexts-v1-retrieval-dev-d-mod.jsonl"
    assert d_meta.name == "contexts-v1-retrieval-dev-d-mod.meta.json"
    assert seen == []  # the one committed kind is never asserted ignored
    cases: list[tuple[Condition, Literal["dev", "test"], Literal["g", "d"], str | None]] = [
        (Condition.RETRIEVAL, "dev", "g", None),
        (Condition.ORACLE, "dev", "g", None),
        (Condition.RETRIEVAL, "test", "g", None),
        (Condition.RETRIEVAL, "test", "d", "mod"),
    ]
    for cond, split, inputs, who in cases:
        path, _ = contexts_path(
            "v1", cond, split, inputs, who, manifest_dir=man, contexts_root=root, is_ignored=spy
        )
        assert path.parent == root
    assert len(seen) == 8


def test_git_ignored_matches_the_repo_rules() -> None:
    assert git_ignored(REPO / "data" / "contexts" / "x.jsonl")
    assert not git_ignored(REPO / "data" / "manifests" / "contexts" / "x.jsonl")


def test_load_contexts_finds_frozen_bundles(env: Env) -> None:
    m = env.items()
    loaded = load_contexts(m, manifest_dir=env.man, contexts_root=env.root)
    assert usable_bundles(loaded, {"items": "v"}, "t" * 64) == {("items", Condition.RETRIEVAL): {}}
    env.run(m, Condition.RETRIEVAL)
    loaded = load_contexts(m, manifest_dir=env.man, contexts_root=env.root)
    got = usable_bundles(loaded, {"items": "v"}, "t" * 64)
    assert set(got[("items", Condition.RETRIEVAL)]) == {"D1#g1", "D1#g2", "D2#g1", "D2#g2"}


def test_cli_without_a_source_fails_in_one_line() -> None:
    result = CliRunner().invoke(app, ["retrieval", "contexts"])
    assert result.exit_code != 0
    assert "exactly one of --matrix and --items" in result.output


def test_a_fully_redacted_quote_is_skipped_with_its_reason_not_the_whole_file(env: Env) -> None:
    """One quote that is only redaction markers must not refuse every other item's context."""
    env.dev_gold.write_text(
        _gold("D1", QUOTE, "(b) (4)\n(b) (6)").model_dump_json() + "\n"
        + _gold("D2", QUOTE).model_dump_json() + "\n"
    )  # fmt: skip
    (res,) = env.run(env.items(), Condition.RETRIEVAL)
    assert res.meta.skipped == {"D1#g2": EMPTY_QUERY}
    assert res.n_items == res.meta.n_items == 2
    bundles, meta = read_bundles(res.path, res.meta_path)
    assert {b.item_id for b in bundles} == {"D1#g1", "D2#g1"}
    assert meta == res.meta
    (again,) = env.run(env.items(), Condition.RETRIEVAL)
    assert again.status == "unchanged"
    m = env.items()
    loaded = load_contexts(m, manifest_dir=env.man, contexts_root=env.root)
    assert bundle_skips(loaded, {"items": "v"}, "t" * 64) == {
        ("items", Condition.RETRIEVAL): {"D1#g2": EMPTY_QUERY}
    }


def test_a_meta_with_nothing_skipped_keeps_its_bytes(env: Env) -> None:
    """Frozen metas written before the field existed must still read as unchanged."""
    (res,) = env.run(env.items(), Condition.RETRIEVAL)
    assert res.meta.skipped == {}
    assert '"skipped"' not in res.meta_path.read_text("utf-8")


def test_build_bundles_without_a_skip_sink_still_refuses_an_empty_quote(store: ChunkStore) -> None:
    cfg = RetrievalConfig()
    with pytest.raises(ContextError, match="the quote is empty"):
        build_bundles(
            gold_items([_gold("D1", "(b) (4)")]), Condition.RETRIEVAL, golds=[], cfg=cfg,
            store=store, retriever=BM25Retriever(store, cfg), corpus_version="v1",
            letter_meta={"D1": LetterMeta(on=D, family_id="D1")},
        )  # fmt: skip
