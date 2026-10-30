from __future__ import annotations

import gzip
import json
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from crl_bench.corpus.build import CorpusBuildError, corpus_paths
from crl_bench.corpus.chunk import ChunkWithText
from crl_bench.hashing import sha256_bytes, sha256_text
from crl_bench.retrieval import (
    BM25Retriever,
    ChunkStore,
    DenseRetriever,
    FakeEncoder,
    Hit,
    HybridRetriever,
    RetrievalError,
    Tokenizer,
    build_embeddings,
    load_embeddings,
    rrf,
    save_embeddings,
)
from crl_bench.retrieval.base import Retriever
from crl_bench.retrieval.dense import (
    PROBE_QUERIES,
    build_dense_index,
    check_sample,
    embed_chunks,
    load_dense_index,
)
from crl_bench.schemas import CorpusDoc, RetrievalConfig

SHA = "a" * 64
D = date(2022, 6, 1)
QUERY = "refuse to approve an NDA"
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


def _chunk(doc_id: str, text: str, i: int = 0, **kw: Any) -> ChunkWithText:
    base: dict[str, Any] = {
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
    base.update(kw)
    return ChunkWithText.model_validate(base)


def _guidance(doc_id: str, **kw: Any) -> CorpusDoc:
    return _doc(
        doc_id,
        "fda_guidance",
        source_id=doc_id,
        version="2010-01-01",
        valid_from=None,
        valid_from_source="catalog_issue_date",
        target_ids=[doc_id],
        **kw,
    )


FILLER = [
    "stability testing of drug substances and products shelf life",
    "bioequivalence studies for generic drug products",
    "good manufacturing practice inspection of facilities",
    "labeling of prescription drugs and package inserts",
    "clinical pharmacology and pharmacokinetics in pediatric patients",
]


def _corpus() -> tuple[list[CorpusDoc], list[ChunkWithText]]:
    docs = [
        # one section across three eCFR versions: v1 until 2021-06-01, v2 until 2023-01-01, v3
        _doc("cfr-314.50-v2000", valid_to=date(2021, 6, 1)),
        _doc("cfr-314.50-v2021", valid_from=date(2021, 6, 1), valid_to=date(2023, 1, 1)),
        _doc("cfr-314.50-v2023", valid_from=date(2023, 1, 1)),
        # part 999: the best match is in the 2030 version, which postdates D
        _doc("cfr-999.1-v2000", source_id="999.1", valid_to=date(2030, 1, 1)),
        _doc("cfr-999.1-v2030", source_id="999.1", valid_from=date(2030, 1, 1)),
        _doc(
            "ich-future",
            "ich",
            source_id="Q9",
            valid_from=date(2031, 1, 1),
            valid_from_source="ich_dates_yaml",
        ),
        _doc(
            "ich-q1a",
            "ich",
            source_id="Q1A",
            valid_from=date(1999, 1, 1),
            valid_from_source="ich_dates_yaml",
        ),
        _guidance("g-stability"),
        _guidance("g-bioeq"),
    ]
    texts = {
        "cfr-314.50-v2000": "FDA may refuse to approve an NDA lacking adequate information, v2000",
        "cfr-314.50-v2021": "FDA may refuse to approve an NDA lacking adequate information, v2021",
        "cfr-314.50-v2023": "FDA may refuse to approve an NDA lacking adequate information, v2023",
        "cfr-999.1-v2000": "unrelated old cfr text about tobacco warnings",
        "cfr-999.1-v2030": "refuse to approve an NDA refuse approve NDA refuse to approve an NDA",
        "ich-future": "refuse to approve an NDA refuse approve NDA refuse to approve an NDA",
        "ich-q1a": "stability testing new drug substances products",
        "g-stability": FILLER[0],
        "g-bioeq": FILLER[1],
    }
    chunks = [_chunk(d, t) for d, t in texts.items()]
    chunks += [_chunk("g-bioeq", t, i) for i, t in enumerate(FILLER[2:], start=1)]
    return docs, chunks


@pytest.fixture
def store() -> ChunkStore:
    docs, chunks = _corpus()
    return ChunkStore.from_rows(docs, chunks, CFG.pit)


def _retrievers(store: ChunkStore) -> list[Retriever]:
    enc = FakeEncoder()
    bm25 = BM25Retriever(store, CFG)
    dense = DenseRetriever(store, build_embeddings(store, enc), enc)
    return [bm25, dense, HybridRetriever(bm25, dense, CFG)]


def _ids(hits: list[Hit]) -> list[str]:
    return [h.chunk_id for h in hits]


# --- point-in-time: a pre-filter, so top-k holds k eligible chunks ------------------------------


@pytest.mark.parametrize("k", [1, 3, 5, 20])
def test_leakage_future_chunk_never_appears(store: ChunkStore, k: int) -> None:
    for r in _retrievers(store):
        ids = _ids(r.search(QUERY, on=D, k=k))
        assert "ich-future#body#0" not in ids, r.name
        assert "cfr-999.1-v2030#body#0" not in ids, r.name
        assert len(ids) == min(k, len(ids))
    # control: on a later date the same chunks do rank first (the best match is real)
    later = date(2032, 1, 1)
    for r in _retrievers(store):
        assert _ids(r.search(QUERY, on=later, k=3))[0] in {
            "cfr-999.1-v2030#body#0",
            "ich-future#body#0",
        }, r.name


def test_prefilter_fills_k_with_eligible_chunks(store: ChunkStore) -> None:
    # without pre-filtering, k=4 would be partly spent on the two ineligible best matches
    mask = store.eligible(D)
    n_eligible = int(mask.sum())
    dense = _retrievers(store)[1]
    assert len(dense.search(QUERY, on=D, k=n_eligible)) >= 1
    assert len(dense.search(QUERY, on=D, k=4)) == 4


@pytest.mark.parametrize(
    ("on", "expected"),
    [
        (date(2021, 1, 1), "cfr-314.50-v2000#body#0"),
        (date(2022, 6, 1), "cfr-314.50-v2021#body#0"),
        (date(2024, 1, 1), "cfr-314.50-v2023#body#0"),
    ],
)
def test_superseded_version_never_with_successor(
    store: ChunkStore, on: date, expected: str
) -> None:
    for r in _retrievers(store):
        ids = [i for i in _ids(r.search(QUERY, on=on, k=20)) if i.startswith("cfr-314.50")]
        assert ids == [expected], r.name


def test_restrict_to_limits_hits(store: ChunkStore) -> None:
    allowed = frozenset({"g-stability#body#0", "g-bioeq#body#0", "cfr-314.50-v2021#body#0"})
    for r in _retrievers(store):
        ids = _ids(r.search(QUERY, on=D, k=10, restrict_to=allowed))
        assert ids, r.name
        assert set(ids) <= allowed, r.name
        assert _ids(r.search(QUERY, on=D, k=10, restrict_to=frozenset())) == []


def test_ranks_are_one_based_and_scores_descend(store: ChunkStore) -> None:
    for r in _retrievers(store):
        hits = r.search(QUERY, on=D, k=5)
        assert [h.rank for h in hits] == list(range(1, len(hits) + 1))
        assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_ranking_is_deterministic_over_three_runs(store: ChunkStore) -> None:
    runs = []
    for _ in range(3):
        rs = _retrievers(ChunkStore.from_rows(*_corpus(), CFG.pit))
        runs.append([r.search(QUERY, on=D, k=8) for r in rs])
    assert runs[0] == runs[1] == runs[2]


# --- M5: identical index text takes one slot -----------------------------------------------------


def test_identical_text_collapses_to_lowest_chunk_id() -> None:
    docs = [_guidance("g-a"), _guidance("g-b"), _guidance("g-c")]
    docs[1] = docs[1].model_copy(update={"target_ids": docs[0].target_ids})  # same target
    same = "refuse to approve an NDA when the application lacks adequate stability data"
    chunks = [
        _chunk("g-b", same),
        _chunk("g-a", same),
        _chunk("g-c", same + " and more words"),
    ]
    st = ChunkStore.from_rows(docs, chunks, CFG.pit)
    for r in _retrievers(st):
        ids = _ids(r.search(QUERY, on=D, k=5))
        assert ids.count("g-a#body#0") == 1, r.name
        assert "g-b#body#0" not in ids, r.name
        assert "g-c#body#0" in ids, r.name


def test_duplicates_across_eligibility_do_not_collapse() -> None:
    # the lower-id copy is ineligible on D, so the eligible copy must stay retrievable
    same = "refuse to approve an NDA lacking adequate information"
    docs = [
        _doc("cfr-1.1-v1", source_id="1.1", valid_from=date(2000, 1, 1), valid_to=date(2021, 1, 1)),
        _doc("cfr-1.1-v2", source_id="1.1", valid_from=date(2021, 1, 1)),
    ]
    st = ChunkStore.from_rows(docs, [_chunk("cfr-1.1-v1", same), _chunk("cfr-1.1-v2", same)])
    for r in _retrievers(st):
        assert _ids(r.search(QUERY, on=D, k=5)) == ["cfr-1.1-v2#body#0"], r.name


def test_only_indexable_chunks_and_index_view_are_used() -> None:
    docs = [_guidance("g-a"), _guidance("g-n", line_numbered=True)]
    chunks = [
        _chunk("g-a", "12 34 56"),  # a numeral-only chunk the build marks non-indexable
        _chunk("g-n", "1020 refuse approval of the NDA\n1021 stability data"),
    ]
    chunks[0] = chunks[0].model_copy(update={"indexable": False, "skip_reason": "numeral_only"})
    st = ChunkStore.from_rows(docs, chunks)
    assert st.chunk_ids == ("g-n#body#0",)
    assert "1020" not in st.index_texts[0]
    assert "1020" in st.texts[0]
    assert BM25Retriever(st, CFG).search("1020", on=D, k=3) == []  # margin numbers not indexed


def test_bm25_returns_only_lexical_matches(store: ChunkStore) -> None:
    assert BM25Retriever(store, CFG).search("zzzqqq", on=D, k=5) == []
    assert BM25Retriever(store, CFG).search("the of a", on=D, k=5) == []  # all stopwords


# --- tokenizer ------------------------------------------------------------------------------------


def test_tokenizer_keeps_cfr_sections_and_codes() -> None:
    tok = Tokenizer()
    assert "314.50" in tok("21 CFR 314.50(a) requires")
    assert "q1a" in tok("ICH Q1A stability")
    assert tok("the approval of approving") == ["approv", "approv"]
    assert tok("\uff2e\uff24\uff21") == ["nda"]  # NFKC


# --- RRF ------------------------------------------------------------------------------------------


def test_rrf_hand_computed_order_and_tiebreak() -> None:
    a = [Hit("x", 0, 1), Hit("y", 0, 2), Hit("z", 0, 3)]
    b = [Hit("y", 0, 1), Hit("w", 0, 2), Hit("x", 0, 3)]
    fused = dict(rrf([a, b], 60))
    assert fused["x"] == pytest.approx(1 / 61 + 1 / 63)
    assert fused["y"] == pytest.approx(1 / 62 + 1 / 61)
    assert [c for c, _ in rrf([a, b], 60)] == ["y", "x", "w", "z"]
    # exact tie: x and y both rank 1 in one list, rank 2 in the other -> chunk id decides
    c = [Hit("y", 0, 1), Hit("x", 0, 2)]
    d = [Hit("x", 0, 1), Hit("y", 0, 2)]
    assert [cid for cid, _ in rrf([c, d], 60)] == ["x", "y"]


def test_hybrid_rerank_reorders_head(store: ChunkStore) -> None:
    class Prefer:
        def score(self, query: str, passages: list[str]) -> list[float]:
            return [1.0 if "bioequivalence" in p else 0.0 for p in passages]

    bm25, dense, _ = _retrievers(store)
    cfg = CFG.model_copy(update={"rerank": CFG.rerank.model_copy(update={"depth": 50})})
    off = HybridRetriever(bm25, dense, cfg).search(QUERY, on=D, k=5)
    cfg_on = cfg.model_copy(
        update={
            "rerank": CFG.rerank.model_copy(
                update={"enabled": True, "revision": "c" * 40, "weights_sha256": SHA, "depth": 50}
            )
        }
    )
    on = HybridRetriever(bm25, dense, cfg_on, store=store, reranker=Prefer()).search(
        QUERY, on=D, k=5
    )
    assert "bioequivalence" in store.texts[store.chunk_ids.index(on[0].chunk_id)]
    assert set(_ids(on)) <= set(_ids(HybridRetriever(bm25, dense, cfg).search(QUERY, on=D, k=50)))
    assert _ids(on) != _ids(off)


def test_rerank_is_off_by_default() -> None:
    assert CFG.rerank.enabled is False


# --- embeddings on disk ---------------------------------------------------------------------------


def test_embeddings_round_trip_and_sha_mismatch(tmp_path: Path, store: ChunkStore) -> None:
    arr = build_embeddings(store, FakeEncoder())
    path = tmp_path / "e.npy"
    sha = save_embeddings(path, arr)
    assert sha == sha256_bytes(path.read_bytes())
    assert np.array_equal(load_embeddings(path, sha), arr)
    with pytest.raises(RetrievalError, match="sha256"):
        load_embeddings(path, "0" * 64)


def test_load_embeddings_refuses_pickled_array(tmp_path: Path) -> None:
    path = tmp_path / "evil.npy"
    np.save(path, np.array([{"a": 1}, None], dtype=object), allow_pickle=True)
    with pytest.raises(RetrievalError, match="plain numeric"):
        load_embeddings(path, sha256_bytes(path.read_bytes()))


def test_dense_rejects_misaligned_embeddings(store: ChunkStore) -> None:
    with pytest.raises(RetrievalError, match="do not match"):
        DenseRetriever(store, np.zeros((2, 64), dtype=np.float32), FakeEncoder())


def test_fake_encoder_is_normalized_and_deterministic() -> None:
    enc = FakeEncoder(dim=32)
    a, b = enc.encode(["alpha beta", "alpha beta", ""]), enc.encode(["alpha beta"])
    assert a.dtype == np.float32
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0, atol=1e-6)
    assert np.array_equal(a[0], b[0])
    assert np.array_equal(a[0], a[1])


# --- resumable sharded embedding ------------------------------------------------------------------


class Flaky(FakeEncoder):
    def __init__(self, fail_after: int) -> None:
        super().__init__()
        self.calls, self.fail_after = 0, fail_after

    def encode(self, texts: Any) -> Any:
        self.calls += 1
        if self.calls > self.fail_after:
            raise KeyboardInterrupt
        return super().encode(texts)


def test_embedding_resumes_from_shards(tmp_path: Path, store: ChunkStore) -> None:
    want = embed_chunks(store, FakeEncoder(), 2).vectors
    shards = tmp_path / "shards"
    with pytest.raises(KeyboardInterrupt):
        embed_chunks(store, Flaky(fail_after=3), 2, shard_dir=shards, shard_size=4)
    assert sorted(p.name for p in shards.glob("shard-*.npy")) == ["shard-00000.npy"]
    resumed = Flaky(fail_after=99)
    got = embed_chunks(store, resumed, 2, shard_dir=shards, shard_size=4).vectors
    assert np.array_equal(got, want)
    assert resumed.calls == -(-(len(store) - 4) // 2)  # only the unfinished shards were encoded
    again = Flaky(fail_after=0)  # a complete shard set needs no encoding at all
    assert np.array_equal(
        embed_chunks(store, again, 2, shard_dir=shards, shard_size=4).vectors, want
    )


def test_shards_of_another_build_are_refused(tmp_path: Path, store: ChunkStore) -> None:
    embed_chunks(store, FakeEncoder(), 2, shard_dir=tmp_path, shard_size=4)
    with pytest.raises(RetrievalError, match="different build"):
        embed_chunks(store, FakeEncoder(), 2, shard_dir=tmp_path, shard_size=3)


def test_build_dense_index_meta_and_check_sample(tmp_path: Path, store: ChunkStore) -> None:
    st = ChunkStore.from_rows(*_corpus(), CFG.pit, chunk_manifest_sha256="d" * 64)
    enc = FakeEncoder()
    meta = build_dense_index(st, enc, FCFG, "e" * 64, "v1", tmp_path, device="fake", batch=3)
    assert meta.shape == (len(st), 64)
    assert meta.device == "fake"
    assert meta.chunk_manifest_sha256 == "d" * 64
    vectors = load_embeddings(tmp_path / "embeddings.npy", meta.embeddings_sha256)
    res = check_sample(st, enc, vectors, 3, 7, PROBE_QUERIES)
    assert res.min_cosine == pytest.approx(1.0, abs=1e-6)
    assert res.min_top8_overlap == 8
    assert res.probe_queries == len(PROBE_QUERIES) == 20
    assert all(
        k.endswith("sha256") or "text" not in k for k in json.loads(meta.model_dump_json())
    )  # text-free


# --- optional extra -------------------------------------------------------------------------------


def test_import_and_fake_path_without_sentence_transformers() -> None:
    code = (
        "import sys\n"
        "for n in ('sentence_transformers', 'torch', 'huggingface_hub'):\n"
        "    sys.modules[n] = None\n"
        "from importlib import metadata\n"
        "from crl_bench.retrieval import FakeEncoder, DenseUnavailableError\n"
        "from crl_bench.retrieval import dense\n"
        "assert FakeEncoder().encode(['a']).shape == (1, 64)\n"
        "def missing(_): raise metadata.PackageNotFoundError\n"
        "metadata.version = missing\n"
        "from crl_bench.schemas import RetrievalConfig\n"
        "try:\n"
        "    dense.SentenceTransformerEncoder(RetrievalConfig())\n"
        "except DenseUnavailableError as e:\n"
        "    print(e)\n"
    )
    out = subprocess.run(  # noqa: S603 - fixed interpreter and code
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True
    )
    assert "uv sync --extra dense" in out.stdout


def test_unpinned_weights_are_refused() -> None:
    from crl_bench.retrieval.dense import WeightsError, fetch_verified

    with pytest.raises(WeightsError, match="pinned"):
        fetch_verified("BAAI/bge-m3", None, None, "pytorch_model.bin", ())


def _fake_hub(tmp_path: Path, cached: dict[str, bytes] | None) -> tuple[Any, list[dict[str, Any]]]:
    """A ``snapshot_download`` stand-in: ``cached`` files (or no cache at all) and a call log."""
    calls: list[dict[str, Any]] = []
    snap = tmp_path / "snap"

    def snapshot_download(model: str, **kw: Any) -> str:
        calls.append(kw)
        if kw.get("local_files_only"):
            if cached is None:
                raise OSError("offline: not in the cache")
            for name, data in cached.items():
                (snap / name).parent.mkdir(parents=True, exist_ok=True)
                (snap / name).write_bytes(data)
            return str(snap)
        for name in kw["allow_patterns"]:
            (snap / name).parent.mkdir(parents=True, exist_ok=True)
            (snap / name).write_bytes(b"w")
        return str(snap)

    return snapshot_download, calls


def test_a_complete_cached_snapshot_is_used_without_asking_the_hub(tmp_path: Path) -> None:
    from crl_bench.retrieval.dense import _cached_snapshot

    hub, calls = _fake_hub(tmp_path, {"w.bin": b"w", "sub/config.json": b"{}"})
    root = _cached_snapshot(hub, "m", "r" * 40, ["w.bin", "sub/config.json"])
    assert root == tmp_path / "snap"
    assert calls == [{"revision": "r" * 40, "local_files_only": True}]


def test_a_missing_or_partial_cache_falls_back_to_a_download(tmp_path: Path) -> None:
    from crl_bench.retrieval.dense import _cached_snapshot

    hub, _ = _fake_hub(tmp_path / "none", None)
    assert _cached_snapshot(hub, "m", "r" * 40, ["w.bin"]) is None
    hub, _ = _fake_hub(tmp_path / "partial", {"w.bin": b"w"})
    assert _cached_snapshot(hub, "m", "r" * 40, ["w.bin", "sub/config.json"]) is None


def test_fetch_verified_checks_the_cached_weights_sha(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types

    from crl_bench.hashing import sha256_text
    from crl_bench.retrieval.dense import WeightsError, fetch_verified

    hub, calls = _fake_hub(tmp_path, {"w.bin": b"w"})
    fake = types.ModuleType("huggingface_hub")
    fake.snapshot_download = hub  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)  # the dense extra may be absent
    assert fetch_verified("m", "r" * 40, sha256_text("w"), "w.bin", ["w.bin"]) == tmp_path / "snap"
    assert len(calls) == 1  # the cache sufficed
    with pytest.raises(WeightsError, match="sha256 mismatch"):
        fetch_verified("m", "r" * 40, "0" * 64, "w.bin", ["w.bin"])


# --- ChunkStore.load verifies against the committed manifests ------------------------------------


def _write_corpus(tmp_path: Path) -> tuple[Path, Path]:
    from crl_bench.schemas import Chunk, CorpusMeta

    docs, chunks = _corpus()
    manifests, corpus = tmp_path / "m", tmp_path / "c"
    (corpus / "v1").mkdir(parents=True)
    manifests.mkdir()
    docs_path, chunks_path, meta_path = corpus_paths(manifests, "v1")
    docs_bytes = ("\n".join(d.model_dump_json() for d in docs) + "\n").encode()
    plain = (
        "\n".join(
            Chunk.model_validate(c.model_dump(exclude={"text"})).model_dump_json() for c in chunks
        )
        + "\n"
    ).encode()
    docs_path.write_bytes(docs_bytes)
    chunks_path.write_bytes(gzip.compress(plain))
    counts: dict[Any, int] = {"cfr": 5, "ich": 2, "fda_guidance": 2}
    meta = CorpusMeta(
        version="v1",
        profile="full",
        inputs_sha256={},
        config_sha256=SHA,
        chunker_version="t",
        doc_count=len(docs),
        chunk_count=len(chunks),
        counts_by_kind=counts,
        docs_manifest_sha256=sha256_bytes(docs_bytes),
        chunks_manifest_sha256=sha256_bytes(plain),
    )
    meta_path.write_text(meta.model_dump_json(), "utf-8")
    (corpus / "v1" / "chunks.jsonl").write_text(
        "\n".join(c.model_dump_json() for c in chunks) + "\n", "utf-8"
    )
    return corpus, manifests


def test_chunk_store_load_verifies_manifest(tmp_path: Path) -> None:
    corpus, manifests = _write_corpus(tmp_path)
    st = ChunkStore.load(corpus, manifests, "v1", CFG.pit)
    assert len(st) == len(_corpus()[1])
    assert st.chunk_ids == tuple(sorted(st.chunk_ids))
    assert st.chunk_manifest_sha256 is not None
    path = corpus / "v1" / "chunks.jsonl"
    rows = [json.loads(x) for x in path.read_text("utf-8").splitlines()]
    rows[0]["text"] += " tampered"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", "utf-8")
    with pytest.raises(CorpusBuildError, match="differs from the committed manifest"):
        ChunkStore.load(corpus, manifests, "v1", CFG.pit)


# --- I2: collapse only across the same target(s) --------------------------------------------------


def test_identical_text_in_different_targets_is_not_collapsed() -> None:
    text = "(c) The Center Director may refuse to approve an NDA when the facility is inadequate"
    docs = [
        _doc("cfr-201.26-v1", source_id="201.26", target_ids=["21 CFR 201.26"]),
        _doc("cfr-610.68-v1", source_id="610.68", target_ids=["21 CFR 610.68"]),
    ]
    st = ChunkStore.from_rows(docs, [_chunk("cfr-201.26-v1", text), _chunk("cfr-610.68-v1", text)])
    assert len(set(st.text_group.tolist())) == 2
    for r in _retrievers(st):
        assert _ids(r.search(QUERY, on=D, k=5)) == ["cfr-201.26-v1#body#0", "cfr-610.68-v1#body#0"]


# --- I1: dense index load refuses any mismatch ---------------------------------------------


def _index(tmp_path: Path) -> tuple[ChunkStore, Path, Path]:
    st = ChunkStore.from_rows(*_corpus(), FCFG.pit, chunk_manifest_sha256="d" * 64)
    meta = build_dense_index(st, FakeEncoder(), FCFG, "e" * 64, "v1", tmp_path, device="fake")
    path = tmp_path / "meta.json"
    path.write_text(meta.model_dump_json(), "utf-8")
    return st, path, tmp_path / "embeddings.npy"


def test_load_dense_index_accepts_a_matching_index(tmp_path: Path) -> None:
    st, meta, emb = _index(tmp_path)
    loaded = load_dense_index(st, FCFG, FakeEncoder(), meta, emb)
    assert loaded.warnings == []
    assert _ids(loaded.retriever.search(QUERY, on=D, k=3))


def _meta_edit(path: Path, **changes: Any) -> None:
    data = json.loads(path.read_text("utf-8"))
    data.update(changes)
    path.write_text(json.dumps(data), "utf-8")


@pytest.mark.parametrize(
    "field",
    [
        "chunk_manifest_sha256",
        "chunk_ids_sha256",
        "model",
        "revision",
        "weights_sha256",
        "max_seq_length",
        "dtype",
        "shape",
    ],
)
def test_load_dense_index_refuses_meta_mismatch(tmp_path: Path, field: str) -> None:
    st, meta, emb = _index(tmp_path)
    bad: Any = {
        "chunk_manifest_sha256": "1" * 64,
        "chunk_ids_sha256": "2" * 64,
        "model": "other/model",
        "revision": "3" * 40,
        "weights_sha256": "4" * 64,
        "max_seq_length": 512,
        "dtype": "float32",
        "shape": [len(st) + 1, 64],
    }[field]
    if field == "dtype":  # only one dtype exists; the config side changes instead
        cfg = FCFG.model_copy(update={"dense": FCFG.dense.model_copy()})
        object.__setattr__(cfg.dense, "dtype", "float16")
        with pytest.raises(RetrievalError, match="dtype"):
            load_dense_index(st, cfg, FakeEncoder(), meta, emb)
        return
    _meta_edit(meta, **{field: bad})
    with pytest.raises(RetrievalError, match=field):
        load_dense_index(st, FCFG, FakeEncoder(), meta, emb)


def test_load_dense_index_refuses_other_chunk_ids_and_tampered_embeddings(tmp_path: Path) -> None:
    st, meta, emb = _index(tmp_path)
    docs, chunks = _corpus()
    other = ChunkStore.from_rows(docs, chunks[:-1], FCFG.pit, chunk_manifest_sha256="d" * 64)
    with pytest.raises(RetrievalError, match="chunk_ids_sha256"):
        load_dense_index(other, FCFG, FakeEncoder(), meta, emb)
    arr = np.load(emb)
    arr[0, 0] += 0.5
    save_embeddings(emb, arr)
    with pytest.raises(RetrievalError, match="sha256"):
        load_dense_index(st, FCFG, FakeEncoder(), meta, emb)


def test_load_dense_index_library_version_only_warns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from crl_bench.retrieval import dense

    st, meta, emb = _index(tmp_path)
    _meta_edit(meta, torch="0.0.1", transformers="1", **{"sentence_transformers": "2"})
    versions = {"sentence-transformers": "2", "transformers": "9", "torch": "8"}
    monkeypatch.setattr(dense, "library_versions", lambda: versions)
    loaded = load_dense_index(st, FCFG, FakeEncoder(), meta, emb)
    assert loaded.warnings == [
        "transformers 9 differs from the build's 1",
        "torch 8 differs from the build's 0.0.1",
    ]


def test_transformers_loads_pickles_weights_only_by_default() -> None:
    modeling = pytest.importorskip("transformers.modeling_utils")
    import inspect

    sig = inspect.signature(modeling.PreTrainedModel.from_pretrained)
    assert sig.parameters["weights_only"].default is True


# --- final review: pinned embedded text (F3) and the document-context prefix (F4, R7) -----------


def test_load_dense_index_refuses_a_changed_index_view(tmp_path: Path) -> None:
    st, meta, emb = _index(tmp_path)
    docs, chunks = _corpus()
    renamed = [
        d.model_copy(update={"title": "a new title"}) if d.kind != "cfr" else d for d in docs
    ]
    other = ChunkStore.from_rows(renamed, chunks, FCFG.pit, chunk_manifest_sha256="d" * 64)
    assert other.chunk_ids == st.chunk_ids  # same ids, same stored text ...
    assert other.index_texts != st.index_texts  # ... but another embedded view
    with pytest.raises(RetrievalError, match="index_texts_sha256"):
        load_dense_index(other, FCFG, FakeEncoder(), meta, emb)


def test_meta_pins_the_index_texts_and_shards_follow_them(tmp_path: Path) -> None:
    from crl_bench.retrieval.dense import index_texts_sha256

    st, meta, _ = _index(tmp_path)
    assert json.loads(meta.read_text("utf-8"))["index_texts_sha256"] == index_texts_sha256(st)
    docs, chunks = _corpus()
    renamed = [d.model_copy(update={"title": "x"}) if d.kind != "cfr" else d for d in docs]
    other = ChunkStore.from_rows(renamed, chunks, FCFG.pit)
    embed_chunks(st, FakeEncoder(), 2, shard_dir=tmp_path / "sh", shard_size=4)
    with pytest.raises(RetrievalError, match="different build"):  # the shard fingerprint moved
        embed_chunks(other, FakeEncoder(), 2, shard_dir=tmp_path / "sh", shard_size=4)


@pytest.mark.parametrize("field", ["model_id", "revision"])
def test_load_dense_index_refuses_another_encoder(tmp_path: Path, field: str) -> None:
    st, meta, emb = _index(tmp_path)
    enc = FakeEncoder()
    setattr(enc, field, "other-model" if field == "model_id" else "9" * 40)
    with pytest.raises(
        RetrievalError, match=f"encoder {'model' if field == 'model_id' else field}"
    ):
        load_dense_index(st, FCFG, enc, meta, emb)


def test_index_context_per_kind_and_the_version_constant() -> None:
    from crl_bench.corpus.chunk import INDEX_VIEW_VERSION, index_context, index_text

    assert INDEX_VIEW_VERSION == "index-2"
    cfr = _doc("cfr-314.50-v1", source_id="314.50")
    assert index_context(cfr, "(a)", "Content and format of an application.") == (
        "21 CFR 314.50(a) Content and format of an application."
    )
    assert index_context(cfr, None, "Heading.") == "21 CFR 314.50 Heading."
    assert index_context(cfr, None, "") == "21 CFR 314.50"
    ich = _doc("ich-q1a-r2", "ich", source_id="Q1A(R2)", valid_from_source="ich_dates_yaml")
    assert index_context(ich, None, "") == "ICH Q1A(R2)"
    long_title = "T" * 300
    assert index_context(_guidance("g", title=long_title), None, "") == "T" * 200
    assert index_context(_guidance("g", title="A Title"), None, "") == "A Title"
    assert index_text("body", context="ICH Q1A") == "ICH Q1A\nbody"
    assert index_text("body") == "body"  # no context: the plain view, as skip_reason sees it


def test_chunk_store_index_view_carries_the_document_context_but_stored_text_is_verbatim() -> None:
    docs = [
        _doc("cfr-211.166-v1", source_id="211.166", target_ids=["21 CFR 211.166"]),
        _guidance("g-x", title="Stability Testing of Drug Products"),
    ]
    head = _chunk("cfr-211.166-v1", "§ 211.166 Stability testing.\n(a) A program", 0)
    para = _chunk(
        "cfr-211.166-v1", "(b) Written testing", 0, start=10, end=29, cfr_paragraph="(b)",
        section_path="p-b", chunk_id="cfr-211.166-v1#p-b#0",
    )  # fmt: skip
    other = _chunk("g-x", "plain guidance body")
    st = ChunkStore.from_rows(docs, [head, para, other], CFG.pit)
    views = dict(zip(st.chunk_ids, st.index_texts, strict=True))
    assert views["cfr-211.166-v1#body#0"].startswith("21 CFR 211.166 Stability testing.\n§ 211")
    assert views["cfr-211.166-v1#p-b#0"].startswith("21 CFR 211.166(b) Stability testing.\n(b)")
    assert views["g-x#body#0"] == "Stability Testing of Drug Products\nplain guidance body"
    assert st.texts[st.position["g-x#body#0"]] == "plain guidance body"  # stored text untouched


def test_a_cited_section_ranks_by_its_context_header_not_only_its_text() -> None:
    docs = [
        _doc("cfr-211.166-v1", source_id="211.166", target_ids=["21 CFR 211.166"]),
        _doc("cfr-211.68-v1", source_id="211.68", target_ids=["21 CFR 211.68"]),
    ]
    heading = "§ 211.166 Stability testing."
    text = "(a) There shall be a written program"
    chunks = [
        _chunk("cfr-211.166-v1", f"{heading}\n{text}"),
        _chunk("cfr-211.68-v1", "§ 211.68 Equipment.\n(a) There shall be a written program"),
        *[_chunk("cfr-211.166-v1", f"{text} {i}", i, start=1) for i in range(1, 3)],
    ]
    st = ChunkStore.from_rows(docs, chunks, CFG.pit)
    top = BM25Retriever(st, CFG).search("21 CFR 211.166 written program", on=D, k=1)
    assert top[0].chunk_id.startswith("cfr-211.166")
    # without the header the numberless chunks of 211.166 could not be told from 211.68's
    first = [h.chunk_id for h in BM25Retriever(st, CFG).search("211.166 program 2", on=D, k=1)]
    assert first == ["cfr-211.166-v1#body#2"]
