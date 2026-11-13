from __future__ import annotations

import re
from dataclasses import FrozenInstanceError
from datetime import date
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from crl_bench.corpus.ids import (
    cfr_doc_id,
    cfr_paragraph_slug,
    guidance_doc_id,
    ich_doc_id,
    section_slug,
)
from crl_bench.corpus.pit import PitContext, eligible, eligible_mask, pit_status
from crl_bench.schemas import (
    Chunk,
    CorpusDoc,
    CorpusMeta,
    PitSection,
    format_citation_id,
    parse_citation_id,
)

SHA = "a" * 64


def _doc(kind: str = "cfr", **kw: Any) -> CorpusDoc:
    base: dict[str, Any] = {
        "doc_id": "doc-x",
        "kind": kind,
        "source_id": "314.50",
        "version": "2016-12-29",
        "target_ids": ["21 CFR 314.50"],
        "title": "t",
        "url": "https://example.test/x",
        "source_sha256": SHA,
        "valid_from": date(2016, 12, 29),
        "valid_from_source": "ecfr_version",
        "valid_to": None,
        "pages": None,
        "text_sha256": SHA,
        "chunk_count": 1,
        "extractor": "test",
    }
    base.update(kw)
    return CorpusDoc.model_validate(base)


def _guidance(issued: str | None = "2020-01-01", **kw: Any) -> CorpusDoc:
    return _doc(
        "fda_guidance",
        source_id="g1",
        version=issued or "unknown",
        valid_from=None,
        valid_from_source="catalog_issue_date",
        **kw,
    )


def _ich(valid_from: date | None) -> CorpusDoc:
    return _doc(
        "ich",
        source_id="Q1A(R2)",
        version="R2",
        valid_from=valid_from,
        valid_from_source="ich_step4_page1",
    )


def _ctx(
    docs: list[CorpusDoc], on: date, *, clamp: bool = False, strict: bool | None = None
) -> PitContext:
    return PitContext.from_corpus(docs, PitSection(cfr_clamp=clamp), on, strict)


def test_boundaries_valid_from_in_valid_to_out() -> None:
    d = _doc(valid_from=date(2016, 12, 29), valid_to=date(2018, 5, 1))
    assert not eligible(d, _ctx([d], date(2016, 12, 28)))
    assert eligible(d, _ctx([d], date(2016, 12, 29)))
    assert eligible(d, _ctx([d], date(2018, 4, 30)))
    assert not eligible(d, _ctx([d], date(2018, 5, 1)))


def test_null_valid_to_is_open_ended() -> None:
    assert eligible(_doc(), _ctx([_doc()], date(2099, 1, 1)))


def test_null_valid_from_never_eligible_for_cfr_and_ich() -> None:
    d = _ich(None)
    assert not eligible(d, _ctx([d], date(2030, 1, 1)))
    # CFR cannot even be built without a version date.
    with pytest.raises(ValidationError):
        _doc(valid_from=None)


def test_ich_eligible_iff_step4_on_or_before_date() -> None:
    d = _ich(date(2003, 2, 6))
    assert not eligible(d, _ctx([d], date(2003, 2, 5)))
    assert eligible(d, _ctx([d], date(2003, 2, 6)))
    assert eligible(d, _ctx([d], date(2025, 1, 1)))


def test_guidance_eligible_every_date_with_anachronistic_flag() -> None:
    g = _guidance("2020-01-01")
    on = date(2019, 12, 31)
    status = pit_status(g, _ctx([g], on))
    assert status.eligible
    assert status.anachronistic
    assert not pit_status(g, _ctx([g], date(2020, 1, 1))).anachronistic
    # issued the day after D: still eligible by default, excluded when strict
    assert eligible(g, _ctx([g], on))
    assert not eligible(g, _ctx([g], on, strict=True))
    assert eligible(g, _ctx([g], date(2020, 1, 1), strict=True))


def test_strict_guidance_comes_from_config_unless_overridden() -> None:
    g = _guidance("2020-01-01")
    on = date(2019, 1, 1)
    strict_cfg = PitSection(strict_guidance=True)
    assert not eligible(g, PitContext.from_corpus([g], strict_cfg, on))
    assert eligible(g, PitContext.from_corpus([g], strict_cfg, on, strict_guidance=False))


def test_guidance_with_unparseable_issue_date_is_not_anachronistic() -> None:
    g = _guidance(None)
    status = pit_status(g, _ctx([g], date(2001, 1, 1)))
    assert status.eligible
    assert not status.anachronistic


def test_undated_guidance_is_excluded_by_strict_pit_only() -> None:
    g = _guidance("undated")
    assert eligible(g, _ctx([g], date(2008, 1, 1)))  # R2: eligible by default
    assert not eligible(g, _ctx([g], date(2008, 1, 1), strict=True))
    assert not eligible(g, _ctx([g], date(2030, 1, 1), strict=True))


def _history() -> list[CorpusDoc]:
    cuts = [date(2017, 4, 1), date(2018, 4, 1), date(2019, 4, 1)]
    docs = []
    for i, start in enumerate(cuts):
        nxt = cuts[i + 1] if i + 1 < len(cuts) else None
        docs.append(
            _doc(
                doc_id=cfr_doc_id("314.50", start),
                version=start.isoformat(),
                valid_from=start,
                valid_to=nxt,
            )
        )
    return docs


@given(st.dates(min_value=date(2000, 1, 1), max_value=date(2030, 1, 1)), st.booleans())
def test_exactly_one_version_eligible_property(on: date, clamp: bool) -> None:
    docs = _history()
    ctx = _ctx(docs, on, clamp=clamp)
    count = sum(eligible(d, ctx) for d in docs)
    inside = on >= date(2017, 4, 1)
    assert count == (1 if inside or clamp else 0)
    clamped = [pit_status(d, ctx).clamped for d in docs]
    assert sum(clamped) == (1 if clamp and not inside else 0)


def test_pre_history_none_without_clamp() -> None:
    docs = _history()
    assert not eligible_mask([0, 1, 2], docs, _ctx(docs, date(2010, 1, 1))).any()


def test_pre_history_earliest_version_clamped_with_clamp() -> None:
    docs = _history()
    on = date(2010, 1, 1)
    ctx = _ctx(docs, on, clamp=True)
    assert eligible_mask([0, 1, 2], docs, ctx).tolist() == [True, False, False]
    assert pit_status(docs[0], ctx) == (True, False, True)
    assert pit_status(docs[1], ctx).eligible is False
    # inside history nothing is clamped
    assert pit_status(docs[1], _ctx(docs, date(2018, 6, 1), clamp=True)) == (True, False, False)


def test_clamp_is_per_part() -> None:
    other = _doc(
        doc_id="cfr-601.2-v20200101",
        source_id="601.2",
        version="2020-01-01",
        valid_from=date(2020, 1, 1),
    )
    docs = [*_history(), other]
    # 2018-06-01 precedes part 601's start: clamped to 2020-01-01, where 601.2 exists
    mask = eligible_mask([0, 1, 2, 3], docs, _ctx(docs, date(2018, 6, 1), clamp=True))
    assert mask.tolist() == [False, True, False, True]


def test_subset_mask_equals_slice_of_full_mask() -> None:
    """History starts come from the full corpus, never from the docs being masked."""
    full = [*_history()]
    on = date(2017, 1, 1)  # before the part's history: clamp applies
    ctx = _ctx(full, on, clamp=True)
    full_mask = eligible_mask(list(range(len(full))), full, ctx)
    # the 2018 version alone, evaluated with the full-corpus context: not eligible
    sub = eligible_mask([0], [full[1]], ctx)
    assert sub.tolist() == [False]
    assert sub.tolist() == full_mask[[1]].tolist()
    on2 = date(2018, 3, 1)
    ctx2 = _ctx(full, on2, clamp=True)
    assert eligible_mask([0], [full[1]], ctx2).tolist() == [False]
    assert eligible_mask([0], [full[0]], ctx2).tolist() == [True]


def test_mask_indexes_chunks_by_doc() -> None:
    docs = [_doc(), _ich(date(2003, 2, 6)), _guidance("2030-01-01")]
    ctx = _ctx(docs, date(2020, 1, 1))
    assert eligible_mask([0, 0, 1, 2, 2, 2], docs, ctx).tolist() == [True] * 6
    strict = _ctx(docs, date(2020, 1, 1), strict=True)
    assert eligible_mask([2, 0, 2, 1], docs, strict).tolist() == [False, True, False, True]
    assert eligible_mask([], docs, ctx).shape == (0,)


def test_context_is_frozen() -> None:
    ctx = _ctx([_doc()], date(2020, 1, 1))
    with pytest.raises(FrozenInstanceError):
        ctx.clamp = True  # type: ignore[misc]


def test_ich_valid_to_closes_a_superseded_revision() -> None:
    old = _doc(
        "ich",
        source_id="Q2(R1)",
        version="R1",
        valid_from=date(2005, 11, 30),
        valid_to=date(2023, 11, 1),
        valid_from_source="ich_dates_yaml",
    )
    ctx = _ctx([old], date(2023, 10, 31))
    assert eligible(old, ctx)
    assert not eligible(old, _ctx([old], date(2023, 11, 1)))  # the successor takes over
    with pytest.raises(ValidationError):
        _doc("ich", valid_from=None, valid_to=date(2023, 11, 1), valid_from_source="ich_dates_yaml")


def test_corpus_doc_validators() -> None:
    with pytest.raises(ValidationError):
        _doc(valid_from_source="catalog_issue_date")
    with pytest.raises(ValidationError):
        _doc(valid_to=date(2016, 12, 29))
    with pytest.raises(ValidationError):
        _doc("fda_guidance", valid_from=date(2020, 1, 1), valid_from_source="catalog_issue_date")
    with pytest.raises(ValidationError):
        _doc(unknown_field=1)


# --- ids ---------------------------------------------------------------------------------


def test_doc_id_examples() -> None:
    assert cfr_doc_id("314.50", date(2016, 12, 29)) == "cfr-314.50-v20161229"
    assert cfr_doc_id("601.2a", date(2016, 12, 29)) == "cfr-601.2a-v20161229"
    assert cfr_doc_id("211.84", date(2020, 1, 2)) == "cfr-211.84-v20200102"
    assert ich_doc_id("Q1A(R2)") == "ich-q1a-r2"
    assert guidance_doc_id("formal-meetings") == "fdag-formal-meetings"
    assert section_slug("2.1.4") == "2.1.4"
    assert section_slug("IV.A") == "iv.a"
    assert cfr_paragraph_slug("(b)(1)") == "p-b-1"
    assert cfr_paragraph_slug("(d)(1)(ii)") == "p-d-1-ii"


def test_lossy_slugs_get_hash_suffix_and_stay_distinct() -> None:
    slugs = {
        cfr_paragraph_slug(p)
        for p in ("(b)(1)", "(b-1)", "(b)(1) ", "(i)", "(I)", "(b)[1]", "(b)(1")
    }
    assert len(slugs) == 7
    assert cfr_paragraph_slug("(i)") == "p-i"
    assert re.fullmatch(r"p-i-[0-9a-f]{8}", cfr_paragraph_slug("(I)"))
    assert re.fullmatch(r"p-b-1-[0-9a-f]{8}", cfr_paragraph_slug("(b-1)"))
    assert guidance_doc_id("Formal Meetings") != guidance_doc_id("formal meetings")
    assert guidance_doc_id("a/b") != guidance_doc_id("a-b")
    assert re.fullmatch(r"[0-9a-f]{8}", section_slug("§§"))  # nothing survives: bare hash
    assert section_slug("§§") != section_slug("¶¶")


def test_long_guidance_slug_is_cut_with_hash() -> None:
    long_id = "a-very-long-title-" * 20
    doc_id = guidance_doc_id(long_id)
    assert len(doc_id) <= len("fdag-") + 120 + 9
    assert doc_id == guidance_doc_id(long_id)  # stable
    assert doc_id != guidance_doc_id(long_id + "x")  # distinct inputs stay distinct
    assert doc_id.startswith("fdag-a-very-long-title")


@given(st.text(min_size=1, max_size=300), st.text(max_size=40), st.integers(0, 99))
def test_generated_ids_round_trip(title: str, heading: str, index: int) -> None:
    for doc in (
        guidance_doc_id(title),
        ich_doc_id(title),
        cfr_doc_id(title, date(2016, 12, 29)),
    ):
        for section in (section_slug(heading), cfr_paragraph_slug(f"({heading})")):
            chunk_id = format_citation_id(doc, section, index)
            assert parse_citation_id(chunk_id) == (doc, section, index)
            Chunk(
                chunk_id=chunk_id,
                doc_id=doc,
                section_path=section,
                chunk_index=index,
                start=0,
                end=1,
                approx_tokens=1,
                text_sha256=SHA,
            )


def test_chunk_rejects_inconsistent_id_and_pages() -> None:
    kw: dict[str, Any] = {
        "chunk_id": "d#s#0",
        "doc_id": "d",
        "section_path": "s",
        "chunk_index": 0,
        "start": 0,
        "end": 5,
        "approx_tokens": 2,
        "text_sha256": SHA,
    }
    Chunk.model_validate(kw)
    for bad in (
        {"chunk_index": 1},
        {"end": -1, "start": 0},
        {"page_start": 2},
        {"page_start": 3, "page_end": 2},
    ):
        with pytest.raises(ValidationError):
            Chunk.model_validate({**kw, **bad})


def test_corpus_meta_counts_must_sum() -> None:
    kw: dict[str, Any] = {
        "version": "v1",
        "profile": "focused",
        "inputs_sha256": {"guidance": SHA},
        "config_sha256": SHA,
        "chunker_version": "1",
        "doc_count": 3,
        "chunk_count": 5,
        "counts_by_kind": {"cfr": 2, "ich": 1},
        "docs_manifest_sha256": SHA,
        "chunks_manifest_sha256": SHA,
    }
    CorpusMeta.model_validate(kw)
    with pytest.raises(ValidationError):
        CorpusMeta.model_validate({**kw, "doc_count": 4})


def test_history_starts_are_read_only() -> None:
    ctx = _ctx([_doc()], date(2020, 1, 1), clamp=True)
    assert ctx.starts  # the clamp is on, so the starts are filled
    with pytest.raises(TypeError):
        ctx.starts["314"] = date(2000, 1, 1)  # type: ignore[index]
