"""T3 keyword/embedding baselines and the T2 majority class (hand-built store, no corpus)."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

import crl_bench.evaluation.baselines as bl
from crl_bench.cli import app
from crl_bench.evaluation.retrieval_eval import LetterMeta
from crl_bench.evaluation.score import GoldItem, ScoreError, gold_item_index, t3_hit_lines
from crl_bench.retrieval import BM25Retriever, ChunkStore
from crl_bench.retrieval.base import Hit
from crl_bench.retrieval.dense import DenseUnavailableError
from crl_bench.schemas import Category, RetrievalConfig
from tests.unit.test_contexts_cli import _chunk, _doc
from tests.unit.test_score import Q1, Q2, _gold_letter

CFG = RetrievalConfig()
EXPORT = "2026-10-05"
ON = date(2020, 1, 1)
META = {x: LetterMeta(on=ON, family_id=f"fam-{x[-1]}") for x in ("crl-a", "crl-b")}


def _store() -> ChunkStore:
    docs = [
        _doc("cfr-211.68-v2000", source_id="211.68", target_ids=["21 CFR 211.68"]),
        _doc(
            "ich-future", kind="ich", source_id="Q9", target_ids=["Q9"],
            valid_from=date(2031, 1, 1), valid_from_source="ich_dates_yaml",
        ),
    ]  # fmt: skip
    chunks = [_chunk("cfr-211.68-v2000", Q2), _chunk("ich-future", Q2 + " " + Q2)]
    for i in range(10):
        name = f"g-fill{i:02d}"
        docs.append(
            _doc(name, kind="fda_guidance", source_id=name, target_ids=[name],
                 valid_from=None, valid_from_source="catalog_issue_date")
        )  # fmt: skip
        chunks.append(_chunk(name, f"stability facility inspection data t{i}"))
    return ChunkStore.from_rows(docs, chunks, CFG.pit)


def _items() -> list[GoldItem]:
    golds = [_gold_letter("crl-a"), _gold_letter("crl-b")]
    return gold_item_index(golds, {g.letter_id: f"fam-{g.letter_id[-1]}" for g in golds})


class Scripted:
    """A retriever that returns chosen chunks in order, whatever the query."""

    name = "scripted"

    def __init__(self, chunk_ids: list[str]) -> None:
        self.chunk_ids = chunk_ids

    def search(
        self, query: str, *, on: date, k: int, restrict_to: frozenset[str] | None = None
    ) -> list[Hit]:
        return [Hit(c, 1.0 / (i + 1), i + 1) for i, c in enumerate(self.chunk_ids[:k])]


def test_hit_at_1_and_3_on_a_hand_built_store() -> None:
    store = _store()
    gold_chunk = "cfr-211.68-v2000#body#0"
    # the gold document at rank 2: a miss at 1, a hit at 3
    miss1 = bl.baseline_t3_samples(
        _items(), Scripted(["g-fill00#body#0", gold_chunk, "g-fill01#body#0"]), store, META
    )
    by = {s.item_id: s for s in miss1}
    assert by["crl-a#g2"].offers == (("g-fill00",), ("21 CFR 211.68",), ("g-fill01",))
    from crl_bench.evaluation.score import hit_at_k

    assert hit_at_k(by["crl-a#g2"], 1) is False
    assert hit_at_k(by["crl-a#g2"], 3) is True
    assert hit_at_k(by["crl-a#g1"], 1) is None  # no gold target: not eligible
    text = "\n".join(t3_hit_lines(miss1, 20))
    assert "document-level Hit@1 (eligible samples 2): 0.000" in text
    assert "document-level Hit@3 (eligible samples 2): 1.000" in text


def test_at_most_three_distinct_documents_and_chunks_of_one_document_collapse() -> None:
    store = _store()
    s = bl.baseline_t3_samples(
        _items()[:1],
        Scripted(["g-fill00#body#0", "g-fill00#body#0", "g-fill01#body#0", "g-fill02#body#0",
                  "g-fill03#body#0"]),
        store, META,
    )  # fmt: skip
    assert [o[0] for o in s[0].offers] == ["g-fill00", "g-fill01", "g-fill02"]


def test_an_ineligible_point_in_time_document_is_never_offered() -> None:
    store = _store()
    samples = bl.baseline_t3_samples(_items(), BM25Retriever(store, CFG), store, META)
    offered = {t for s in samples for offer in s.offers for t in offer}
    assert "Q9" not in offered  # valid from 2031, the letters are from 2020
    q2 = next(s for s in samples if s.item_id == "crl-a#g2")
    assert q2.offers[0] == ("21 CFR 211.68",)  # the best eligible match


def test_a_cfr_part_in_gold_is_matched_by_a_section_document() -> None:
    from crl_bench.evaluation.score import hit_at_k

    base = _items()[1]  # crl-a#g2: gold target 21 CFR 211.68
    part = base.deficiency.references[0].model_copy(update={"targets": ["21 CFR 211"]})
    item = GoldItem(
        base.item_id, base.letter_id, base.family,
        base.deficiency.model_copy(update={"references": [part]}),
    )  # fmt: skip
    (s,) = bl.baseline_t3_samples([item], Scripted(["cfr-211.68-v2000#body#0"]), _store(), META)
    assert hit_at_k(s, 1) is True


def test_majority_class_and_its_accuracy() -> None:
    a, b = _gold_letter("crl-a"), _gold_letter("crl-b")
    # crl-a: product_quality + facility_inspections; crl-b the same
    assert bl.majority_t2([a, b]) == Category.FACILITY_INSPECTIONS  # tie: first by value
    pq = a.deficiencies[0]
    extra = a.model_copy(
        update={"deficiencies": [pq, pq.model_copy(update={"quote": Q1 + " again"})]}
    )
    golds = [extra, b]  # product_quality x3, facility_inspections x1
    assert bl.majority_t2(golds) == Category.PRODUCT_QUALITY
    items = gold_item_index(golds, {"crl-a": "fam-a", "crl-b": "fam-b"})
    acc, _ci, n = bl.majority_accuracy(items, Category.PRODUCT_QUALITY, 20)
    assert acc == pytest.approx(3 / 4)
    assert n == 4
    unreadable = pq.model_copy(update={"unreadable": True})
    assert bl.majority_t2([a.model_copy(update={"deficiencies": [unreadable]})]) is None


# --- the report ------------------------------------------------------------------------------


def _world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    golds = [_gold_letter("crl-a"), _gold_letter("crl-b")]
    man = tmp_path / "man"
    man.mkdir()
    (man / f"split-{EXPORT}.json").write_text(
        json.dumps({"letter_ids": {"dev": ["crl-a", "crl-b"], "test": ["crl-t"]}})
    )
    dev = tmp_path / "dev.jsonl"
    dev.write_text("".join(g.model_dump_json() + "\n" for g in golds))
    store = _store()
    monkeypatch.setattr(ChunkStore, "load", classmethod(lambda cls, *a, **k: store))
    monkeypatch.setattr(bl, "load_letter_meta", lambda *a, **k: META)
    monkeypatch.setattr(
        bl, "committed_text_hashes", lambda *a, **k: {g.letter_id: g.text_sha256 for g in golds}
    )
    cfg = tmp_path / "retrieval.yaml"
    cfg.write_text((Path(__file__).resolve().parents[2] / "configs" / "retrieval.yaml").read_text())
    return {"man": man, "dev": dev, "cfg": cfg}


def _run(tmp_path: Path, w: dict[str, Any], **over: Any) -> str:
    def no_dense(*_a: Any) -> Any:
        raise DenseUnavailableError

    args: dict[str, Any] = {
        "gold_version": None, "dev_gold": w["dev"], "split": "dev", "corpus": "v1",
        "retrievers": ["bm25", "dense", "hybrid"], "gold_dir": tmp_path / "gold",
        "manifest_dir": w["man"], "corpus_dir": tmp_path / "corpus",
        "indexes_dir": tmp_path / "idx", "retrieval_config": w["cfg"], "export": EXPORT,
        "tag_exists": lambda _t: True, "encoder_factory": no_dense, "n_resamples": 20,
    }  # fmt: skip
    return bl.run_baselines(**{**args, **over})


def test_report_states_the_rules_skips_dense_and_is_byte_identical(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = _world(tmp_path, monkeypatch)
    text = _run(tmp_path, w)
    assert text == _run(tmp_path, w)
    assert text.startswith("> **DEV — not a headline result**")
    assert "at most 3 distinct documents" in text
    assert "no condition passages and no model" in text
    assert "## T3 baseline: bm25" in text
    assert "NOT RUN: skipped (dense extra not installed)" in text  # dense is skipped...
    assert "## T3 baseline: hybrid\n\nNOT RUN: skipped (needs dense" in text  # ...and so is hybrid
    assert "document-level Hit@1 (eligible samples 2): 1.000" in text
    assert "class `facility_inspections` (majority of this dev gold; in-sample)" in text
    assert Q2[:30] not in text
    assert "Q9" not in text


def test_the_test_split_is_c2_gated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    w = _world(tmp_path, monkeypatch)
    with pytest.raises(ScoreError, match="dev only"):
        _run(tmp_path, w, split="test")  # --dev-gold with the test split
    monkeypatch.setattr(bl, "load_gold", lambda *a, **k: [_gold_letter("crl-a")])
    with pytest.raises(ScoreError, match="tag gold-v1"):
        _run(
            tmp_path, w, split="test", dev_gold=None, gold_version="v1", tag_exists=lambda _t: False
        )


def test_cli_refuses_redirected_test_inputs_and_a_missing_dev_gold(tmp_path: Path) -> None:
    runner = CliRunner()
    res = runner.invoke(
        app,
        ["score", "baseline", "--split", "test", "--gold", "v1", "--gold-dir", str(tmp_path),
         "--out", str(tmp_path / "b.md")],
    )  # fmt: skip
    assert res.exit_code == 1
    assert "defaults" in res.output
    res = runner.invoke(
        app,
        ["score", "baseline", "--split", "dev", "--dev-gold", str(tmp_path / "none.jsonl"),
         "--out", str(tmp_path / "b.md")],
    )  # fmt: skip
    assert res.exit_code == 1
    assert "does not exist" in res.output
    assert not (tmp_path / "b.md").exists()
