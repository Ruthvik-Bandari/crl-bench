"""The golden-file world: three synthetic letters, hand-written gold, a synthetic corpus.

``run_golden`` drives the real code paths (``execute_matrix``, BM25 contexts through
``build_bundles``) with any provider: ``RecordedProvider`` in the test, ``RecordingProvider`` when
the fixture is recorded (``python -m tests.golden_record``). Nothing here is real
letter text; see ``tests/fixtures/golden/README.md``.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from unittest.mock import patch

from crl_bench.corpus.chunk import INDEX_VIEW_VERSION, ChunkWithText
from crl_bench.evaluation.retrieval_eval import LetterMeta
from crl_bench.hashing import sha256_bytes, sha256_text
from crl_bench.prompts import load_prompt
from crl_bench.providers.base import Provider
from crl_bench.providers.config import ModelConfig
from crl_bench.retrieval import BM25Retriever, ChunkStore
from crl_bench.retrieval.context import config_sha256
from crl_bench.runs.contexts import (
    LoadedContexts,
    build_bundles,
    contexts_path,
    d_items_source,
    load_contexts,
    meta_path_for,
    render_bundles,
    write_bundles,
)
from crl_bench.runs.execute import MatrixResult, execute_matrix, write_reports
from crl_bench.runs.matrix import t1_trial0_records
from crl_bench.runs.runner import gold_items, model_items
from crl_bench.runs.store import RunStore
from crl_bench.schemas import (
    Condition,
    ContextsMeta,
    CorpusDoc,
    ExtractedLetter,
    GoldLetter,
    RetrievalConfig,
    RunMatrix,
)

GOLDEN = Path(__file__).parent / "fixtures" / "golden"
EXPORT = "2026-10-05"
MODEL = "recorded"
CFG = RetrievalConfig()
MATRIX_SHA = sha256_text("golden matrix")


def golden_cfg() -> ModelConfig:
    """Mirrors the local 16k alias, so the recorded requests are the real ones."""
    return ModelConfig.model_validate(
        {
            "name": MODEL, "provider": "openai_compatible", "base_url": "http://localhost:11434/v1",
            "model": "crl-qwen2.5-14b-16k:latest", "params": {"temperature": 0.7, "seed": 0},
            "supports_json_schema": True, "context_window": 16384,
            "task_max_tokens": {"T1": 4096, "T2": 1024, "T4": 2048},
        }
    )  # fmt: skip


def golden_matrix() -> RunMatrix:
    return RunMatrix.model_validate(
        {
            "name": "golden", "split": "dev", "letters": "gold", "dev_gold": "gold.jsonl",
            "tasks": ["T1", "T2"], "t23_inputs": ["gold", "model"],
            "conditions": ["closed_book", "retrieval"], "models": [MODEL], "trials": 2,
            "corpus": "v1", "retriever": "bm25",
        }
    )  # fmt: skip


def golden_t4_matrix() -> RunMatrix:
    """T1 (the ``#d`` inputs) and T4 on the same letters, closed-book and retrieval."""
    return RunMatrix.model_validate(
        {
            "name": "golden-t4", "split": "dev", "letters": "gold", "dev_gold": "gold.jsonl",
            "tasks": ["T1", "T4"], "t23_inputs": ["gold", "model"],
            "conditions": ["closed_book", "retrieval"], "models": [MODEL], "trials": 2,
            "corpus": "v1", "retriever": "bm25",
        }
    )  # fmt: skip


def load_letters() -> list[dict[str, str]]:
    rows = [json.loads(x) for x in (GOLDEN / "letters.jsonl").read_text("utf-8").splitlines()]
    return [r for r in rows if r]


def load_golds() -> list[GoldLetter]:
    lines = (GOLDEN / "gold.jsonl").read_text("utf-8").splitlines()
    return [GoldLetter.model_validate_json(x) for x in lines if x.strip()]


def chunk_store() -> ChunkStore:
    docs = [
        CorpusDoc.model_validate_json(x)
        for x in (GOLDEN / "corpus-docs.jsonl").read_text("utf-8").splitlines()
    ]
    chunks = [
        ChunkWithText.model_validate_json(x)
        for x in (GOLDEN / "corpus-chunks.jsonl").read_text("utf-8").splitlines()
    ]
    return ChunkStore.from_rows(docs, chunks, CFG.pit, corpus_version="v1")


@dataclass(frozen=True)
class Paths:
    man: Path
    interim: Path
    ctx: Path
    gold_file: Path


def write_data(root: Path) -> Paths:
    """The manifests and canonical letter text ``run_score`` reads, built from the fixture."""
    man, interim = root / "manifests", root / "interim"
    (interim / "letters" / EXPORT).mkdir(parents=True)
    man.mkdir(parents=True)
    letters = load_letters()
    extracted, records, quality = [], [], []
    for r in letters:
        text = r["text"]
        extracted.append(
            ExtractedLetter(
                letter_id=r["letter_id"], text_source="openfda", text=text,
                text_sha256=sha256_text(text), page_spans=[], redactions=[],
                fully_redacted_pages=None, extractor_version="golden",
            ).model_dump_json()
        )  # fmt: skip
        records.append(
            json.dumps(
                {
                    "letter_id": r["letter_id"],
                    "source_archive": "approved",
                    "source_file_name": "synthetic.pdf",
                    "letter_date": r["date"],
                    "letter_type": None,
                    "application_numbers": ["NDA 1"],
                    "application_type": "NDA",
                    "company_name": None,
                    "family_id": r["family_id"],
                    "text_sha256": sha256_text(text),
                    "text_chars": len(text),
                }
            )
        )
        quality.append(
            json.dumps(
                {
                    "letter_id": r["letter_id"],
                    "text_source": "openfda",
                    "text_sha256": sha256_text(text),
                    "chars": len(text),
                    "openfda_chars": len(text),
                    "pdf_chars": None,
                    "redactions": 0,
                    "openfda_redactions": 0,
                    "ocr_pages": 0,
                    "pages": None,
                    "fully_redacted_pages": None,
                    "usable": True,
                }
            )
        )
    (interim / "letters" / EXPORT / "extracted.jsonl").write_text("\n".join(extracted) + "\n")
    (man / f"openfda-crl-{EXPORT}.jsonl").write_text("\n".join(records) + "\n")
    (man / f"extraction-{EXPORT}.jsonl").write_text("\n".join(quality) + "\n")
    ids = [r["letter_id"] for r in letters]
    (man / f"split-{EXPORT}.json").write_text(
        json.dumps({"letter_ids": {"dev": ids, "test": ["crl-syn-test-unused"]}})
    )
    (man / "corpus-v1.docs.jsonl").write_bytes((GOLDEN / "corpus-docs.jsonl").read_bytes())
    return Paths(man, interim, root / "ctx", GOLDEN / "gold.jsonl")


def _meta(bundles_bytes: bytes, inputs: str, items_source: str, n: int) -> ContextsMeta:
    cfg_sha = config_sha256(CFG)
    return ContextsMeta(
        corpus_version="v1", corpus_meta_sha256=sha256_text("golden corpus meta"),
        chunk_manifest_sha256=sha256_text("golden chunks"),
        docs_manifest_sha256=sha256_bytes((GOLDEN / "corpus-docs.jsonl").read_bytes()),
        index_meta_sha256=None, index_view_version=INDEX_VIEW_VERSION, retriever="bm25",
        retrieval_config_sha256=cfg_sha, retrieval_config_file_sha256=sha256_text("golden cfg"),
        condition=Condition.RETRIEVAL, split="dev", inputs="d" if inputs == "d" else "g",
        model=MODEL if inputs == "d" else None, items_source=items_source, n_items=n,
        bundles_sha256=sha256_bytes(bundles_bytes),
    )  # fmt: skip


@dataclass
class GoldenRun:
    m: RunMatrix
    result: MatrixResult
    paths: Paths
    store: RunStore
    loaded: LoadedContexts
    work: Path
    versions: dict[str, str]


def _write_contexts(paths: Paths, items: list, golds: list, inputs: str, source: str) -> None:  # type: ignore[type-arg]
    cs = chunk_store()
    letter_meta = {
        r["letter_id"]: LetterMeta(on=date.fromisoformat(r["date"]), family_id=r["family_id"])
        for r in load_letters()
    }
    bundles = build_bundles(
        items, Condition.RETRIEVAL, golds=golds, retriever=BM25Retriever(cs, CFG), store=cs,
        cfg=CFG, corpus_version="v1", letter_meta=letter_meta,
    )  # fmt: skip
    path, _ = contexts_path(
        "v1", Condition.RETRIEVAL, "dev", "g" if inputs == "g" else "d",
        None if inputs == "g" else MODEL, manifest_dir=paths.man, contexts_root=paths.ctx,
        is_ignored=lambda _p: True,
    )  # fmt: skip
    meta = _meta(render_bundles(bundles), inputs, source, len(bundles))
    write_bundles(path, meta_path_for(path), bundles, meta)


def run_golden(
    work: Path,
    provider_factory: Callable[[str], AbstractContextManager[Provider]],
    *,
    progress: Callable[[str], None] | None = None,
    prompts_dir: Path | None = None,
    matrix: RunMatrix | None = None,
) -> GoldenRun:
    """T1, then closed-book cells and the retrieval ``#g`` cells; then the ``#d`` bundles from
    the T1 cache; then the retrieval ``#d`` cells. A rerun on the same ``work`` is a resume."""
    m, cfgs = matrix or golden_matrix(), {MODEL: golden_cfg()}
    paths = (
        write_data(work)
        if not (work / "manifests").exists()
        else Paths(work / "manifests", work / "interim", work / "ctx", GOLDEN / "gold.jsonl")
    )
    store = RunStore(work / "runs")
    cs, golds = chunk_store(), load_golds()
    letters = [r["letter_id"] for r in load_letters()]
    texts = {r["letter_id"]: r["text"] for r in load_letters()}
    if not any(paths.ctx.glob("contexts-v1-retrieval-dev-g.jsonl")):
        _write_contexts(paths, gold_items(golds), golds, "g", "dev-gold:gold.jsonl")

    def go() -> tuple[MatrixResult, LoadedContexts]:
        loaded = load_contexts(m, manifest_dir=paths.man, contexts_root=paths.ctx)
        res = execute_matrix(
            m, letters, provider_factory=provider_factory, cfgs=cfgs, store=store, texts=texts,
            contexts=loaded, chunk_store=cs, golds=golds, progress=progress,
            prompts_dir=prompts_dir,
        )  # fmt: skip
        return res, loaded

    with patch("crl_bench.runs.execute.current_code_sha", lambda *a, **k: "golden"):
        res, _ = go()
        version = res.versions[MODEL]
        t1 = load_prompt(m.prompts.T1, prompts_dir)
        recs = t1_trial0_records(store.cache, m, {MODEL: version}, t1.sha256, texts)[MODEL]
        d_items, _, _ = model_items(letters, recs)
        d_path, _ = contexts_path(
            "v1", Condition.RETRIEVAL, "dev", "d", MODEL, manifest_dir=paths.man,
            contexts_root=paths.ctx, is_ignored=lambda _p: True,
        )  # fmt: skip
        if not d_path.exists():
            _write_contexts(paths, d_items, [], "d", d_items_source(MODEL, version, t1.sha256))
        res, loaded = go()
    return GoldenRun(m, res, paths, store, loaded, work, res.versions)


def render_run_report(g: GoldenRun) -> str:
    (path,) = write_reports(
        g.m, MATRIX_SHA, g.result.plan, g.versions, {MODEL: golden_cfg()}, g.store, g.loaded,
        reports_dir=g.work / "reports", runs_dir=g.work / "runs",
    )  # fmt: skip
    return path.read_text("utf-8")


def render_score(g: GoldenRun, condition: Condition) -> str:
    from crl_bench.evaluation.score import run_score
    from crl_bench.references.resolve import load_catalogs

    repo = Path(__file__).resolve().parents[1]
    ctx = None
    if condition is not Condition.CLOSED_BOOK:
        ctx, _ = contexts_path(
            "v1", condition, "dev", "g", None, manifest_dir=g.paths.man,
            contexts_root=g.paths.ctx, is_ignored=lambda _p: True,
        )  # fmt: skip
    return run_score(
        gold_version=None, dev_gold=g.paths.gold_file, split="dev", model=MODEL,
        model_version=None, condition=condition, t1_prompt="t1_extraction.v2", t23_prompt=None,
        trials=2, headline=None, gold_dir=g.work / "gold", manifest_dir=g.paths.man,
        interim_dir=g.paths.interim, catalog_dir=repo / "data" / "catalogs",
        runs_dir=g.work / "runs", export=EXPORT, n_resamples=50, contexts=ctx,
        catalogs=load_catalogs(repo / "data" / "manifests", repo / "data" / "catalogs"),
        tag_exists=lambda _t: True,
    )  # fmt: skip


# --- T4 (tests/fixtures/golden/t4/) -----------------------------------------------------------

T4_DIR = GOLDEN / "t4"
T4_RESPONSES = T4_DIR / "responses-t4.jsonl"
T4_SCORES = T4_DIR / "verifier-scores.json"
T4_EXPECTED = T4_DIR / "expected"


def t4_pairs(g: GoldenRun) -> list[tuple[str, str]]:
    """Every (premise, claim) pair the verifier needs for the RETRIEVAL T4 plans, from a
    ``verify_matrix`` run with a recording fake (a one-off, used to write ``verifier-scores``)."""
    import tempfile

    from crl_bench.runs.matrix import ResolvedLetters
    from crl_bench.verification.base import FakeVerifier
    from crl_bench.verification.run import verify_matrix
    from crl_bench.verification.support import VerifierCache

    fake = FakeVerifier({})
    with tempfile.TemporaryDirectory() as tmp:
        verify_matrix(
            g.m, ResolvedLetters([r["letter_id"] for r in load_letters()], load_golds()),
            g.store, g.loaded, chunk_store(), fake, VerifierCache(Path(tmp)),
            conditions=(Condition.RETRIEVAL,), versions=g.versions, cfgs={MODEL: golden_cfg()}
        )  # fmt: skip
    return list(dict.fromkeys(fake.calls))


def run_verify(g: GoldenRun, table: dict[tuple[str, str], float], cache_dir: Path):  # type: ignore[no-untyped-def]
    """``verify run`` over the golden T4 records with a table-driven fake verifier."""
    from crl_bench.runs.matrix import ResolvedLetters
    from crl_bench.verification.base import FakeVerifier
    from crl_bench.verification.run import verify_matrix
    from crl_bench.verification.support import VerifierCache

    fake = FakeVerifier(table, default=-1.0)  # -1 never validates: every pair must be listed
    summary = verify_matrix(
        g.m, ResolvedLetters([r["letter_id"] for r in load_letters()], load_golds()), g.store,
        g.loaded, chunk_store(), fake, VerifierCache(cache_dir),
        conditions=(Condition.RETRIEVAL,), versions=g.versions, cfgs={MODEL: golden_cfg()}
    )  # fmt: skip
    return fake, summary


def render_t4_score(g: GoldenRun, cache_dir: Path) -> str:
    """The T4 score report of the golden run, scores read from ``cache_dir`` (the fake's cache)."""
    from crl_bench.evaluation.score import load_doc_targets
    from crl_bench.evaluation.t4 import ScoreInfo, collect_samples, render_t4_report
    from crl_bench.runs.contexts import usable_bundles
    from crl_bench.runs.execute import plan_from_cache
    from crl_bench.verification.base import FakeVerifier
    from crl_bench.verification.support import VerifierCache, read_index

    letters = [r["letter_id"] for r in load_letters()]
    golds = load_golds()
    version = g.versions[MODEL]
    plan = plan_from_cache(
        g.m, letters, g.store, {MODEL: version}, g.loaded, golds, cfgs={MODEL: golden_cfg()}
    )
    t1 = load_prompt(g.m.prompts.T1)
    usable = usable_bundles(g.loaded, {MODEL: version}, t1.sha256)
    fake = FakeVerifier({})
    index = read_index(VerifierCache(cache_dir), fake.version, fake.config_sha256)
    cs = chunk_store()
    gold_defs = {
        f"{gl.letter_id}#g{i}": d for gl in golds for i, d in enumerate(gl.deficiencies, 1)
    }
    from crl_bench.runs.runner import gold_t4_inputs, model_t4_inputs

    requests = {k: len(v[1]) for k, v in gold_t4_inputs(golds).items()}
    recs = t1_trial0_records(g.store.cache, g.m, {MODEL: version}, t1.sha256)[MODEL]
    requests.update({k: len(v[1]) for k, v in model_t4_inputs(letters, recs).items()})
    got = collect_samples(
        plan=plan, store=g.store, model=MODEL,
        family_of={r["letter_id"]: r["family_id"] for r in load_letters()},
        gold_defs=gold_defs, n_requests=requests, usable=usable, chunk_store=cs,
        doc_targets=load_doc_targets(g.paths.man, "v1"), index=index,
    )  # fmt: skip
    info = ScoreInfo(
        matrix=g.m.name, split="dev", model=MODEL, model_version=version,
        gold_label="3 gold letters", tau=0.5, locked=False, verifier_version=fake.version,
        n_cells=got.n_cells, n_missing=got.n_missing, n_stale=got.n_stale,
        n_unscored_plans=got.n_unscored_plans, scores_available=len(index) > 0,
    )  # fmt: skip
    return render_t4_report(got.samples, info, n_resamples=50)


def scores_from_pairs(g: GoldenRun) -> list[dict[str, object]]:
    """The committed ``verifier-scores.json`` rows: a fixed, hash-derived score per (cited
    passage, claim) pair of the recorded RETRIEVAL plans. Written once by
    ``python -m tests.golden_record --t4-scores``; the values are synthetic, not a measurement."""
    from crl_bench.verification.support import premise_of

    cs = chunk_store()
    by_premise: dict[str, str] = {}
    for cid in cs.position:
        prem = premise_of(cs.texts[cs.position[cid]])
        if prem in by_premise:
            raise ValueError(f"two chunks share one premise: {cid}")
        by_premise[prem] = cid
    levels = (0.95, 0.62, 0.38, 0.12)
    rows = []
    for prem, claim in t4_pairs(g):
        cid = by_premise[prem]
        pick = int(sha256_text(f"{cid}|{claim}")[:2], 16) % len(levels)
        rows.append({"chunk_id": cid, "claim": claim, "score": levels[pick]})
    return sorted(rows, key=lambda r: (str(r["chunk_id"]), str(r["claim"])))


def load_t4_table() -> dict[tuple[str, str], float]:
    from crl_bench.verification.support import premise_of

    cs = chunk_store()
    doc = json.loads(T4_SCORES.read_text("utf-8"))
    rows = doc["scores"] if isinstance(doc, dict) else doc
    return {
        (premise_of(cs.texts[cs.position[r["chunk_id"]]]), r["claim"]): float(r["score"])
        for r in rows
    }
