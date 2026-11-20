"""Chunking, source offsets and the offline corpus build, on small synthetic documents."""

from __future__ import annotations

import gzip
import json
from datetime import date
from itertools import pairwise
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from PIL import Image
from typer.testing import CliRunner

from crl_bench.catalogs.ecfr import parse_section
from crl_bench.cli import app
from crl_bench.corpus.build import (
    CorpusBuildError,
    build_corpus,
    chunking_sha256,
    corpus_paths,
    distribution,
    verify_corpus,
)
from crl_bench.corpus.chunk import (
    approx_tokens,
    chunk_document,
    chunk_document_ex,
    index_text,
    is_line_numbered,
    skip_reason,
)
from crl_bench.corpus.fetch import SourceRow, source_file
from crl_bench.corpus.ich_dates import IchDate
from crl_bench.corpus.ocr import OcrInputError, load_ocr, refresh_ocr, update_fingerprint
from crl_bench.corpus.text import (
    PAGE_SEPARATOR,
    DocText,
    cfr_document_text,
    document_text,
    ich_step4_date,
    ich_valid_from,
    ocr_page_texts,
)
from crl_bench.hashing import sha256_bytes, sha256_text
from crl_bench.ingest.snapshot import SnapshotError
from crl_bench.io import gzip_canonical
from crl_bench.schemas import CharSpan, Chunk, ChunkingSection, RetrievalConfig

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "pdfs"
CFG = ChunkingSection(max_approx_tokens=100, min_approx_tokens=10)
SENTENCE = "The sponsor should describe the study design in detail. "


def paged(*pages: str) -> DocText:
    text, spans, pos = "", [], 0
    for i, page in enumerate(pages):
        if i:
            text += PAGE_SEPARATOR
            pos += len(PAGE_SEPARATOR)
        spans.append(CharSpan(start=pos, end=pos + len(page)))
        text += page
        pos += len(page)
    return DocText(text=text, page_spans=spans)


def chunks_of(text: str, kind: str = "fda_guidance", cfg: ChunkingSection = CFG) -> list[tuple]:  # type: ignore[type-arg]
    return chunk_document("doc-a", DocText(text=text), kind, cfg)  # type: ignore[arg-type]


def body(n: int, tag: str = "") -> str:
    return f"{tag} " + (SENTENCE * n).strip()


def paths(made: list[tuple]) -> list[str]:  # type: ignore[type-arg]
    return list(dict.fromkeys(c.section_path for c, _ in made))


# ---- headings ------------------------------------------------------------------------------


def test_guidance_style_headings_become_sections() -> None:
    text = (
        f"I. INTRODUCTION\n\n{body(3)}\n\nII. BACKGROUND\n\n{body(3)}\n\nA. Background\n\n"
        f"{body(3)}\n\nIII. DISCUSSION\n\n{body(2)}\n\nA. Scope\n\n{body(2)}"
    )
    made = chunks_of(text)
    assert paths(made) == ["i", "ii", "ii.a", "iii", "iii.a"]
    assert made[0][1].startswith("I. INTRODUCTION")  # the heading opens its first chunk
    assert all(c.chunk_id == f"doc-a#{c.section_path}#{c.chunk_index}" for c, _ in made)


def test_ich_style_headings_become_sections() -> None:
    text = (
        f"1. INTRODUCTION\n{body(3)}\n\n2.1.4 Stability\n{body(3)}\n\n2.2 Scope\n{body(3)}\n\n"
        f"3. GENERAL\n{body(2)}"
    )
    made = chunks_of(text, "ich")
    assert paths(made) == ["1", "2.1.4", "2.2", "3"]


def test_a_heading_without_body_is_absorbed_by_the_next() -> None:
    made = chunks_of(f"IV. DISCUSSION\n\nA. Detail\n\n{body(3)}")
    assert paths(made) == ["iv.a"]
    assert made[0][1].startswith("IV. DISCUSSION")


def test_sentences_numbered_lists_and_lowercase_wraps_are_not_headings() -> None:
    text = (
        f"I. INTRODUCTION\n{body(2)}\n"
        "1. The first item continues on the next line with\nmore words in lower case.\n"
        "A Phase 1 study should be described before any other analysis.\n"
        f"2. The second item ends here.\n{body(2)}"
    )
    assert paths(chunks_of(text)) == ["i"]


def test_margin_line_numbers_do_not_hide_a_heading() -> None:
    numbered = "\n".join(f"{n} {SENTENCE.strip()}" for n in range(37, 49))
    made = chunks_of(f"36 II. BACKGROUND\n{numbered}\n49 III. DISCUSSION\n{numbered}")
    assert paths(made) == ["ii", "iii"]
    assert paths(chunks_of(f"36 2.1 Stability\n{numbered}\n49 2.2 Scope\n{numbered}", "ich")) == [
        "2.1",
        "2.2",
    ]


def test_unnumbered_all_caps_heading_gets_an_ordinal_not_text() -> None:
    made = chunks_of(f"{body(2)}\n\nINTRODUCTION\n{body(3)}")
    assert paths(made) == ["front", "sec-1"]
    assert all("introduction" not in c.chunk_id for c, _ in made)


def test_duplicate_section_numbers_get_a_deterministic_suffix() -> None:
    text = f"3.1 Design\n{body(3)}\n\n3.1 Design\n{body(3)}\n\n3.1 Design\n{body(3)}"
    first = chunks_of(text, "ich")
    assert paths(first) == ["3.1", "3.1-2", "3.1-3"]
    assert [c.chunk_id for c, _ in first] == [c.chunk_id for c, _ in chunks_of(text, "ich")]
    assert len({c.chunk_id for c, _ in first}) == len(first)


# ---- table of contents, furniture, low text ------------------------------------------------


def test_table_of_contents_is_skipped() -> None:
    toc = "\n".join(
        f"{n}. SECTION NUMBER {n} ................................. {n + 3}" for n in range(1, 8)
    )
    made = chunks_of(
        f"TABLE OF CONTENTS\n{toc}\n\n1. INTRODUCTION\n{body(4)}\n\n2. SCOPE\n{body(4)}"
    )
    assert paths(made) == ["1", "2"]
    assert all("....." not in text and "TABLE OF CONTENTS" not in text for _, text in made)


def test_toc_without_dot_leaders_uses_trailing_page_numbers() -> None:
    toc = "\n".join(f"{n}. SECTION NUMBER {n} {n + 2}" for n in range(1, 6))
    made = chunks_of(f"CONTENTS\n{toc}\n\n1. INTRODUCTION\n{body(4)}")
    assert paths(made) == ["1"]


def test_running_headers_and_footers_stay_in_text_but_out_of_chunks() -> None:
    header = "Contains Nonbinding Recommendations"
    pages = [
        f"{header}\nI. INTRODUCTION\n{body(1)}\nPage {n}"
        if n == 1
        else f"{header}\n{body(2)}\nPage {n}"
        for n in range(1, 5)
    ]
    doc = paged(*pages)
    assert doc.text.count(header) == 4
    made = chunk_document("doc-a", doc, "fda_guidance", CFG)
    assert made
    for chunk, text in made:
        assert header not in text
        assert "Page " not in text
        assert doc.text[chunk.start : chunk.end] == text


def test_long_paragraph_splits_at_sentence_boundaries() -> None:
    made = chunks_of("I. INTRODUCTION\n" + SENTENCE * 40)
    assert len(made) > 3
    for chunk, text in made:
        assert chunk.approx_tokens <= CFG.max_approx_tokens
        assert text.endswith("detail.")  # cut after a sentence, never inside one
    assert " ".join(t for _, t in made).count("The sponsor") == 40


def test_an_unbroken_run_falls_back_to_a_hard_cut() -> None:
    made = chunks_of("word " * 300)
    assert len(made) > 1
    assert all(c.approx_tokens <= CFG.max_approx_tokens for c, _ in made)
    assert "".join(t.replace(" ", "") for _, t in made) == "word" * 300


def test_a_short_tail_borrows_units_so_no_chunk_is_tiny_and_none_exceeds_the_cap() -> None:
    cfg = ChunkingSection(max_approx_tokens=100, min_approx_tokens=20)
    para = "Alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi."
    text = "\n\n".join([para] * 4 + ["Tiny tail."])
    made = chunks_of(text, cfg=cfg)
    sizes = [c.approx_tokens for c, _ in made]
    assert all(20 <= n <= 100 for n in sizes), sizes
    assert made[-1][1].endswith("Tiny tail.")
    assert "\n\n".join(t for _, t in made).count("Alpha") == 4


def test_image_only_page_is_low_text_and_yields_no_chunk() -> None:
    doc = document_text((FIXTURES / "image_only.pdf").read_bytes())
    assert doc.low_text_pages == [1]
    assert not doc.text.strip()
    assert chunk_document("doc-a", doc, "fda_guidance", CFG) == []


def test_text_pdf_pages_join_like_canonical_letter_text() -> None:
    doc = document_text((FIXTURES / "text_two_pages.pdf").read_bytes())
    assert doc.low_text_pages == [1, 2]  # about 170 non-space characters per page
    assert len(doc.page_spans) == 2
    assert doc.text[doc.page_spans[0].end : doc.page_spans[1].start] == PAGE_SEPARATOR
    assert "synthetic text fixture" in doc.text
    made = chunk_document("doc-a", doc, "fda_guidance", CFG)
    assert {c.page_start for c, _ in made} <= {1, 2}
    for chunk, text in made:
        assert doc.text[chunk.start : chunk.end] == text


# ---- eCFR ----------------------------------------------------------------------------------

CFR_XML = (
    b'<DIV8 N="314.110" TYPE="SECTION"><HEAD>\xc2\xa7 314.110 Complete response letter.</HEAD>'
    b"<P>(a) First paragraph about the complete response letter.</P>"
    b"<P>(1) A sub-paragraph of the first.</P>"
    b"<P>(b) Second paragraph.</P><P>(1) One.</P><P>(2) Two.</P>"
    b"<P>(c) " + b"Third paragraph is long enough to need a split. " * 20 + b"</P></DIV8>"
)


def test_cfr_paragraph_label_is_carried_into_the_section_path() -> None:
    section = parse_section(section_xml=CFR_XML, as_of=date(2019, 1, 29))
    doc = cfr_document_text(section)
    assert doc.text.splitlines()[0] == "§ 314.110 Complete response letter."
    assert [label for label, _ in doc.paragraph_spans][:3] == ["(a)", "(a)(1)", "(b)"]
    for _, span in doc.paragraph_spans:
        assert doc.text[span.start : span.end].startswith("(")
    made = chunk_document("cfr-314.110-v20190129", doc, "cfr", CFG)
    assert paths(made) == ["body", "p-a", "p-b", "p-c"]
    by_path = {c.section_path: c for c, _ in made}
    assert by_path["p-a"].cfr_paragraph == "(a)"
    assert by_path["body"].cfr_paragraph is None
    assert all(c.page_start is None for c, _ in made)
    text_a = next(t for c, t in made if c.section_path == "p-a")
    assert "(a)(1)" in text_a  # sub-paragraphs stay with their top-level paragraph
    assert sum(c.section_path == "p-c" for c, _ in made) > 1  # too long: split further
    assert [c.chunk_index for c, _ in made if c.section_path == "p-c"] == list(
        range(sum(c.section_path == "p-c" for c, _ in made))
    )


# ---- ICH dates -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("page1", "expected"),
    [
        ("E14\nCurrent Step 4 version \r\ndated 12 May 2005 \r\nThis Guideline", date(2005, 5, 12)),
        ("Q10 Current Step 4 version dated 4 June 2008", date(2008, 6, 4)),
        ("Q11\nCurrent  Step 4\nversion\ndated\n1 May 2012", date(2012, 5, 1)),
        ("no date on this page", None),
        ("Current Step 4 version dated 31 Smarch 2005", None),
    ],
)
def test_step4_date_parses_the_real_formats(page1: str, expected: date | None) -> None:
    assert ich_step4_date(page1) == expected


def test_ich_valid_from_prefers_the_yaml_then_the_page_then_is_undated() -> None:
    yaml_dates = {"E14": IchDate(date=date(2005, 5, 12), source="page1", page=1, milestone="step4")}
    page = "Current Step 4 version dated 1 May 2012"
    assert ich_valid_from("E14", page, yaml_dates) == (date(2005, 5, 12), "ich_dates_yaml")
    assert ich_valid_from("Q11", page, yaml_dates) == (date(2012, 5, 1), "ich_step4_page1")
    assert ich_valid_from("Q99", "nothing", yaml_dates) == (None, "ich_dates_yaml")


# ---- the invariant -------------------------------------------------------------------------

LINES = [
    "I. INTRODUCTION",
    "A. Background",
    "2.1.4 Stability",
    "3.1 Design",
    "INTRODUCTION",
    "Contains Nonbinding Recommendations",
    "Page 3",
    "",
    "1. A short list item.",
    SENTENCE.strip(),
    SENTENCE * 3,
    "x" * 500,
    "A paragraph. " * 40,
    "36 II. BACKGROUND",
    "ANDA.",
]


@settings(max_examples=120, deadline=None)
@given(
    pages=st.lists(
        st.lists(st.sampled_from(LINES), min_size=0, max_size=14).map("\n".join),
        min_size=1,
        max_size=6,
    ),
    cap=st.integers(min_value=5, max_value=60),
)
def test_every_chunk_is_a_verbatim_slice_in_order(pages: list[str], cap: int) -> None:
    doc = paged(*pages)
    cfg = ChunkingSection(max_approx_tokens=cap, min_approx_tokens=max(0, cap // 4))
    made = chunk_document("doc-a", doc, "fda_guidance", cfg)
    assert made == chunk_document("doc-a", doc, "fda_guidance", cfg)  # deterministic
    ids = [c.chunk_id for c, _ in made]
    assert len(ids) == len(set(ids))
    for chunk, text in made:
        assert doc.text[chunk.start : chunk.end] == text
        assert sha256_text(doc.text[chunk.start : chunk.end]) == chunk.text_sha256
        assert text
        assert text == text.strip()
        assert chunk.approx_tokens == approx_tokens(len(text)) <= max(cap, 1)
        first = next(i for i, p in enumerate(doc.page_spans) if p.start <= chunk.start <= p.end)
        last = next(i for i, p in enumerate(doc.page_spans) if p.start <= chunk.end - 1 < p.end)
        assert (chunk.page_start, chunk.page_end) == (first + 1, last + 1)
    for a, b in pairwise(made):
        assert a[0].end <= b[0].start  # in order, no overlap (also across sections)


# ---- the offline build ---------------------------------------------------------------------


def _row(
    kind: str,
    source_id: str,
    doc_id: str,
    version: str,
    sha: str | None,
    status: str = "ok",
    **extra: object,
) -> SourceRow:
    return SourceRow.model_validate(
        {
            "doc_id": doc_id,
            "kind": kind,
            "source_id": source_id,
            "version": version,
            "reason": "cfr_part" if kind == "cfr" else "distractor",
            "url": f"https://www.fda.gov/media/1/{doc_id}" if kind != "cfr" else "https://x/c",
            "status": status,
            "sha256": sha,
            "bytes": 1,
            "valid_to": extra.get("valid_to"),
            "valid_from": extra.get("valid_from"),
            "detail": "no pdf_url in the catalog" if status == "missing" else None,
        }
    )


@pytest.fixture
def world(tmp_path: Path) -> dict[str, object]:
    raw, manifests, corpus = tmp_path / "raw", tmp_path / "manifests", tmp_path / "corpus"
    manifests.mkdir()
    pdf = (FIXTURES / "text_two_pages.pdf").read_bytes()
    blank = (FIXTURES / "image_only.pdf").read_bytes()
    rows = [
        _row("fda_guidance", "g-text", "fdag-g-text", "2020-01-01", sha256_bytes(pdf)),
        _row("fda_guidance", "g-scan", "fdag-g-scan", "2021-01-01", sha256_bytes(blank)),
        _row("fda_guidance", "g-gone", "fdag-g-gone", "undated", None, "missing"),
        _row(
            "cfr",
            "314.110",
            "cfr-314.110-v20190129",
            "2019-01-29",
            sha256_bytes(CFR_XML),
            valid_to="2021-01-01",
        ),
        _row("cfr", "314.110", "cfr-314.110-v20210101", "2021-01-01", None, "removed"),
    ]
    for row, data in zip(rows, [pdf, blank, b"", CFR_XML, b""], strict=True):
        if row.status == "ok":
            path = source_file(raw, row.kind, row.source_id, row.doc_id, row.version, row.url)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    return {"rows": rows, "raw": raw, "manifests": manifests, "corpus": corpus}


def _build(w: dict[str, object], cfg: ChunkingSection = CFG, version: str = "v1", ocr=None):  # type: ignore[no-untyped-def]
    return build_corpus(
        w["rows"],  # type: ignore[arg-type]
        {"fdag-g-text": "A guidance"},
        w["raw"],  # type: ignore[arg-type]
        w["manifests"],  # type: ignore[arg-type]
        w["corpus"],  # type: ignore[arg-type]
        cfg,
        version=version,
        config_sha256="a" * 64,
        inputs_sha256={"x": "b" * 64},
        ocr=ocr,
    )


def test_build_writes_text_free_manifests_and_reports_gaps(world: dict[str, object]) -> None:
    res = _build(world)
    assert res.meta.doc_count == 4
    assert res.meta.counts_by_kind == {"cfr": 2, "fda_guidance": 2}
    assert res.meta.missing == ["fdag-g-gone: no pdf_url in the catalog"]
    assert res.stats.removed == ["cfr-314.110-v20210101"]
    assert list(res.stats.no_text) == ["fdag-g-scan"]
    assert res.stats.ocr_recovered == []
    assert res.stats.low_text_docs == {"fdag-g-scan": [1], "fdag-g-text": [1, 2]}
    assert res.stats.ocr_pages == 0
    docs = [json.loads(x) for x in res.docs_path.read_text("utf-8").splitlines()]
    by_id = {d["doc_id"]: d for d in docs}
    assert by_id["cfr-314.110-v20210101"]["chunk_count"] == 0  # removed version keeps its row
    assert by_id["cfr-314.110-v20190129"]["target_ids"] == ["21 CFR 314.110"]
    assert by_id["fdag-g-scan"]["chunk_count"] == 0
    assert by_id["fdag-g-text"]["valid_from"] is None  # ruling R2
    manifest = gzip.decompress(res.chunks_path.read_bytes()).decode() + res.docs_path.read_text(
        "utf-8"
    )
    assert "synthetic text fixture" not in manifest
    assert "Complete response" not in manifest
    assert (
        res.meta.chunk_count
        == res.stats.chunks_by_kind["cfr"] + res.stats.chunks_by_kind["fda_guidance"]
    )


def test_building_twice_gives_byte_identical_manifests(world: dict[str, object]) -> None:
    res = _build(world)
    first = [p.read_bytes() for p in corpus_paths(world["manifests"], "v1")]  # type: ignore[arg-type]
    again = _build(world)
    assert [p.read_bytes() for p in corpus_paths(world["manifests"], "v1")] == first  # type: ignore[arg-type]
    assert again.meta == res.meta


def test_verify_is_clean_then_flags_a_changed_chunk_text(world: dict[str, object]) -> None:
    _build(world)
    ok = verify_corpus(world["manifests"], world["corpus"])  # type: ignore[arg-type]
    assert ok.mismatches == []
    assert ok.chunks_checked > 0
    local = Path(str(world["corpus"])) / "v1" / "chunks.jsonl"
    rows = [json.loads(x) for x in local.read_text("utf-8").splitlines()]
    rows[0]["text"] = rows[0]["text"] + " tampered"
    local.write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
    bad = verify_corpus(world["manifests"], world["corpus"])  # type: ignore[arg-type]
    assert len(bad.mismatches) == 1
    assert "differs from the manifest" in bad.mismatches[0]


def test_verify_cli_reports_clean_and_mismatch(world: dict[str, object]) -> None:
    _build(world)
    args = [
        "corpus",
        "verify",
        "--manifest-dir",
        str(world["manifests"]),
        "--corpus-dir",
        str(world["corpus"]),
    ]
    out = CliRunner().invoke(app, args)
    assert out.exit_code == 0
    assert "clean" in out.output
    next((Path(str(world["corpus"])) / "v1" / "docs").glob("*.json")).unlink()
    assert CliRunner().invoke(app, args).exit_code == 1


def test_a_frozen_corpus_refuses_a_rebuild_that_drifts(world: dict[str, object]) -> None:
    _build(world)
    before = [p.read_bytes() for p in corpus_paths(world["manifests"], "v1")]  # type: ignore[arg-type]
    with pytest.raises(SnapshotError, match="frozen"):
        _build(world, ChunkingSection(max_approx_tokens=40, min_approx_tokens=5))
    assert [p.read_bytes() for p in corpus_paths(world["manifests"], "v1")] == before  # type: ignore[arg-type]


def test_a_source_that_drifted_from_its_pin_refuses(world: dict[str, object]) -> None:
    rows = world["rows"]
    raw = Path(str(world["raw"]))
    (raw / "fda-guidance" / "pdfs" / "g-text.pdf").write_bytes(b"%PDF-1.7 changed")
    with pytest.raises(CorpusBuildError, match="pinned sha256"):
        _build(world)
    assert rows


def test_distribution_summarises_token_lengths() -> None:
    assert distribution([]) == {"n": 0}
    d = distribution(list(range(1, 101)))
    assert (d["n"], d["mean"], d["median"], d["p95"], d["max"]) == (100, 50.5, 51, 95, 100)


# ---- fix round 1: CFR levels, TOC, headings, the retrieval view, indexability, OCR, gzip ----


def _cfr_paths(*paragraphs: str) -> tuple[list[str], dict[str, str]]:
    xml = (
        '<DIV8 N="201.25" TYPE="SECTION"><HEAD>\xc2\xa7 201.25 Bar code.</HEAD>'.encode()
        + "".join(f"<P>{p}</P>" for p in paragraphs).encode()
        + b"</DIV8>"
    )
    doc = cfr_document_text(parse_section(section_xml=xml, as_of=date(2016, 11, 29)))
    made = chunk_document("cfr-201.25-v20161129", doc, "cfr", CFG)
    return paths(made), {c.section_path: t for c, t in made}


def test_cfr_roman_paragraph_after_an_inline_number_nests_in_its_parent() -> None:
    order, text = _cfr_paths(
        "(a) First.",
        "(b) Second.",
        "(c) Third with an inline (1) item and more words",
        "(i) A roman sub-paragraph.",
        "(ii) Another one.",
        "(d) Fourth.",
    )
    assert order == ["body", "p-a", "p-b", "p-c", "p-d"]
    assert "(i) A roman" in text["p-c"]
    assert "(ii) Another" in text["p-c"]


def test_cfr_h_then_i_is_the_next_top_level_paragraph() -> None:
    order, _ = _cfr_paths("(g) G.", "(h) H.", "(i) I.", "(j) J.")
    assert order == ["body", "p-g", "p-h", "p-i", "p-j"]


def test_cfr_skipped_reserved_letter_and_double_letters_stay_top_level() -> None:
    order, _ = _cfr_paths("(a) A.", "(c) C after a reserved (b).", "(d) D.")
    assert order == ["body", "p-a", "p-c", "p-d"]
    order, _ = _cfr_paths("(y) Y.", "(z) Z.", "(aa) AA.", "(bb) BB.")
    assert order == ["body", "p-y", "p-z", "p-aa", "p-bb"]


def test_ellipsis_bullets_and_table_rows_are_not_a_table_of_contents() -> None:
    bullets = "\n".join(f"...the sponsor should confirm item {n} of the list" for n in range(5))
    rows = "\n".join(f"Sample {n} ........ {n + 10}" for n in range(5))
    prose = (
        "Results are shown in the table. The values are described in detail in the "
        "following paragraphs of this section of the guidance."
    )
    made = chunks_of(f"I. INTRODUCTION\n{bullets}\n\n{rows}\n\n{prose}")
    joined = "\n".join(t for _, t in made)
    assert "confirm item 4" in joined
    assert "Sample 4 ........ 14" in joined
    assert chunk_document_ex("d", DocText(text=bullets + "\n" + rows), "ich", CFG).toc_chars == 0


def test_an_untitled_toc_of_heading_lines_is_still_dropped_and_counted() -> None:
    toc = "\n".join(f"{n}. SECTION NUMBER {n} ...... {n + 3}" for n in range(1, 8))
    res = chunk_document_ex("d", DocText(text=f"{toc}\n\n1. INTRODUCTION\n{body(4)}"), "ich", CFG)
    assert res.toc_regions == 1
    assert res.toc_chars >= len(toc) - 1
    assert paths(res.chunks) == ["1"]


def test_numbered_prose_is_not_a_heading() -> None:
    wrapped = "820.75. Stability testing should be done\nbefore release of the lot."
    assert paths(chunks_of(f"{body(2)}\n{wrapped}\n{body(2)}", "ich")) == ["front"]
    inline = "820.75. Stability testing should be done."
    assert paths(chunks_of(f"{body(2)}\n{inline}\n{body(2)}")) == ["front"]
    question = f"1. INTRODUCTION\n{body(2)}\n\n2.1 What should I do?\n{body(2)}"
    assert paths(chunks_of(question, "ich")) == ["1", "2.1"]


def test_index_text_maps_ligatures_nfkc_and_strips_margin_numbers_only_when_flagged() -> None:
    assert index_text("Ɵ paƟents ﬁrst ﬂow") == "ti patients first flow"
    assert index_text("\U0001d451\U0001d45c ① x") == "do 1 x"  # NFKC: math italic, circled digit
    dose = "Dose\n25 mg\n50 mg\n100 mg\n200 mg\nLimit"
    assert index_text(dose) == dose
    assert index_text(dose, line_numbered=False) == dose
    assert index_text("252 first\n253 second\n254", line_numbered=True) == "first\nsecond\n"
    assert index_text("252 first\n253 second\n254") == "252 first\n253 second\n254"


def test_line_numbered_documents_are_detected_per_document() -> None:
    draft = "\n".join(f"{n} {SENTENCE.strip()}" for n in range(1, 40))
    assert is_line_numbered(draft)
    prose = "\n".join([SENTENCE.strip()] * 30)
    assert not is_line_numbered(prose)
    table = prose + "\n" + "\n".join(f"{n} A_1 Glucose 165 mg/dL" for n in range(1, 10))
    assert not is_line_numbered(table)
    assert chunk_document_ex("d", DocText(text=draft), "fda_guidance", CFG).line_numbered
    assert not chunk_document_ex("d", DocText(text=table), "fda_guidance", CFG).line_numbered


def test_skip_reasons_and_the_indexable_flag() -> None:
    long_text = body(8)
    assert skip_reason("iv", 1) == "numeral_only"
    assert skip_reason("12\n13", 2) == "numeral_only"
    assert skip_reason("23 = 2.73", 3) == "no_alpha_token"
    assert skip_reason("t1/2: The apparent", 5) == "too_short"
    assert skip_reason(long_text, 100) is None
    assert skip_reason("Few words only", 60) is None  # long enough in tokens
    made = chunks_of(f"1. INTRODUCTION\n{long_text}\n\n2. SCOPE\nIV", "ich")
    flags = {c.section_path: (c.indexable, c.skip_reason) for c, _ in made}
    assert flags["1"] == (True, None)
    assert flags["2"] == (False, "too_short")
    with pytest.raises(ValueError, match="skip_reason"):
        Chunk(
            chunk_id="d#a#0",
            doc_id="d",
            section_path="a",
            chunk_index=0,
            start=0,
            end=1,
            approx_tokens=1,
            text_sha256="a" * 64,
            indexable=False,
        )


def test_lone_roman_page_numbers_and_long_lines_as_furniture() -> None:
    long_line = " ".join(["Repeated"] * 20)
    pages = [f"{r}\n{long_line}\n{body(2)}" for r in ("i", "ii", "iii", "iv")]
    doc = paged(*pages)
    made = chunk_document("doc-a", doc, "fda_guidance", CFG)
    joined = "\n".join(t for _, t in made)
    assert "\niii\n" not in joined
    assert not joined.startswith("i\n")
    assert joined.count(long_line) == 4  # over 15 words: body text, never furniture


def test_hard_cut_prefers_a_line_end() -> None:
    text = "\n".join(["alpha beta gamma"] * 60)
    made = chunks_of(text)
    assert len(made) > 2
    assert all(t.endswith("gamma") for _, t in made)


def test_chunking_pin_ignores_the_rest_of_the_config() -> None:
    base = RetrievalConfig()
    dense = base.model_copy(update={"dense": base.dense.model_copy(update={"batch": 4})})
    assert chunking_sha256(dense.chunking) == chunking_sha256(base.chunking)
    other = base.chunking.model_copy(update={"max_approx_tokens": 300})
    assert chunking_sha256(other) != chunking_sha256(base.chunking)


class FakeOcr:
    name = "tesseract-0.0-eng-psm3"

    def image_to_text(self, image: Image.Image) -> str:
        return "Synthetic recovered guidance text about stability studies. " * 6


def test_the_chunk_manifest_is_a_deterministic_gzip_without_nulls(world: dict[str, object]) -> None:
    res = _build(world)
    raw = res.chunks_path.read_bytes()
    assert res.chunks_path.name == "corpus-v1.chunks.jsonl.gz"
    assert raw[:2] == b"\x1f\x8b"
    assert raw[4:8] == b"\x00\x00\x00\x00"  # no mtime
    plain = gzip.decompress(raw)
    assert sha256_bytes(plain) == res.meta.chunks_manifest_sha256
    assert b"null" not in plain
    assert verify_corpus(world["manifests"], world["corpus"]).mismatches == []  # type: ignore[arg-type]


def test_a_passage_repeated_across_five_documents_is_boilerplate(tmp_path: Path) -> None:
    raw, manifests = tmp_path / "raw", tmp_path / "m"
    manifests.mkdir()
    pdf = (FIXTURES / "text_two_pages.pdf").read_bytes()

    def rows(n: int) -> list[SourceRow]:
        out = []
        for i in range(n):
            row = _row("fda_guidance", f"g{i}", f"fdag-g{i}", "2020-01-01", sha256_bytes(pdf))
            path = source_file(raw, row.kind, row.source_id, row.doc_id, row.version, row.url)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(pdf)
            out.append(row)
        return out

    def run(n: int, sub: str):  # type: ignore[no-untyped-def]
        return build_corpus(
            rows(n),
            {},
            raw,
            manifests / sub,
            tmp_path / "c" / sub,
            CFG,
            config_sha256="a" * 64,
            inputs_sha256={"x": "b" * 64},
        )

    (manifests / "four").mkdir()
    (manifests / "five").mkdir()
    assert run(4, "four").stats.skip_reasons.get("boilerplate", 0) == 0
    five = run(5, "five").stats.skip_reasons
    assert five["boilerplate"] > 0
    assert "indexable" not in five


def test_cfr_chunks_are_never_too_short_but_guidance_is() -> None:
    assert skip_reason("(a) [Reserved]", 4, kind="cfr") is None
    assert skip_reason("(a) [Reserved]", 4) == "too_short"
    assert skip_reason("iv", 1, kind="cfr") == "numeral_only"


def test_a_skipped_letter_that_exists_nested_is_promoted_to_top_level() -> None:
    order, text = _cfr_paths(
        "(g) G.",
        "(h) H lead-in.",
        "(1) One.",
        "(i) A roman-looking real paragraph.",
        "(ii) Its second part.",
        "(j) J.",
    )
    assert order == ["body", "p-g", "p-h", "p-i", "p-j"]
    assert "(ii)" in text["p-i"]
    assert "(i)" not in text["p-h"]


def _versions_world(tmp_path: Path, kinds: list[tuple[str, str, str]]) -> dict[str, object]:
    raw, manifests = tmp_path / "raw", tmp_path / "m"
    manifests.mkdir(parents=True)
    rows = []
    for kind, source_id, version in kinds:
        if kind == "cfr":
            data = CFR_XML
            doc_id = f"cfr-{source_id}-v{version.replace('-', '')}"
        else:
            data = (FIXTURES / "text_two_pages.pdf").read_bytes()
            slug = source_id.lower().replace("(", "-").strip(")")
            doc_id = f"{'ich' if kind == 'ich' else 'fdag'}-{slug}"
        row = _row(kind, source_id, doc_id, version, sha256_bytes(data))
        path = source_file(raw, row.kind, row.source_id, row.doc_id, row.version, row.url)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        rows.append(row)
    return {"rows": rows, "raw": raw, "manifests": manifests, "corpus": tmp_path / "c"}


def test_five_versions_of_one_cfr_section_stay_indexable(tmp_path: Path) -> None:
    w = _versions_world(tmp_path, [("cfr", "314.125", f"20{16 + i}-01-0{i + 1}") for i in range(6)])
    stats = _build(w).stats
    assert stats.skip_reasons.get("boilerplate", 0) == 0
    assert stats.skip_reasons["indexable"] == sum(stats.chunks_by_kind.values())


def test_boilerplate_counts_families_not_documents(tmp_path: Path) -> None:
    ich = [("ich", f"Q1A(R{i})", "base") for i in range(6)]  # 6 revisions, one family
    w = _versions_world(tmp_path / "a", ich)
    assert _build(w).stats.skip_reasons.get("boilerplate", 0) == 0
    w = _versions_world(tmp_path / "b", [("ich", f"Q{i}", "base") for i in range(5)])
    assert _build(w).stats.skip_reasons["boilerplate"] > 0


def test_gzip_canonical_writes_a_fixed_header_and_round_trips() -> None:
    data = b"abc" * 1000
    packed = gzip_canonical(data)
    assert packed[:10] == b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x02\xff"
    assert gzip.decompress(packed) == data
    assert gzip_canonical(data) == packed


def test_committed_ocr_text_feeds_the_build_without_tesseract(
    world: dict[str, object], tmp_path: Path
) -> None:
    blank = (FIXTURES / "image_only.pdf").read_bytes()
    summary = refresh_ocr(
        {sha256_bytes(blank): blank},
        tmp_path / "inputs",
        FakeOcr(),
        {"tesseract": "0.0"},
        ocr_page_texts,
    )
    assert "new" in summary[0]
    again = refresh_ocr(
        {sha256_bytes(blank): blank},
        tmp_path / "inputs",
        FakeOcr(),
        {"tesseract": "0.0"},
        ocr_page_texts,
    )
    assert "same" in again[0]
    store = load_ocr(tmp_path / "inputs")
    assert store is not None
    res = _build(world, ocr=store)
    assert res.stats.ocr_recovered == ["fdag-g-scan"]
    assert res.stats.no_text == {}
    docs = {d["doc_id"]: d for d in map(json.loads, res.docs_path.read_text("utf-8").splitlines())}
    assert docs["fdag-g-scan"]["extractor"] == "pypdfium2-ocr-1+tesseract-0.0-eng-psm3"
    assert docs["fdag-g-scan"]["chunk_count"] > 0
    assert docs["fdag-g-text"]["extractor"] == "pypdfium2-textlayer-1"
    (tmp_path / "inputs" / "ocr-v1" / f"{sha256_bytes(blank)}.txt.gz").write_bytes(
        gzip_canonical(b"tampered")
    )
    with pytest.raises(OcrInputError, match="does not match"):
        _build(world, ocr=load_ocr(tmp_path / "inputs"), version="v2")


def test_a_page_number_and_a_line_number_are_both_stripped_in_line_numbered_text() -> None:
    assert index_text("124 1020 For example\n1021 more", line_numbered=True) == "For example\nmore"
    assert index_text("37 12 patients\n38 text", line_numbered=True) == "12 patients\ntext"
    assert index_text("124 1020 For example") == "124 1020 For example"


def test_a_half_numbered_consecutive_draft_is_line_numbered() -> None:
    lines = []
    for n in range(1, 21):
        lines += [f"{n} {SENTENCE.strip()}", SENTENCE.strip()]  # 50% of lines numbered
    assert is_line_numbered("\n".join(lines))


def test_refresh_ocr_refuses_an_empty_scanned_set_and_keeps_the_committed_files(
    tmp_path: Path,
) -> None:
    blank = (FIXTURES / "image_only.pdf").read_bytes()
    pdfs = {sha256_bytes(blank): blank}
    refresh_ocr(pdfs, tmp_path, FakeOcr(), {"tesseract": "0"}, ocr_page_texts)
    with pytest.raises(OcrInputError, match="refusing"):
        refresh_ocr({}, tmp_path, FakeOcr(), {"tesseract": "0"}, ocr_page_texts)
    store = load_ocr(tmp_path)
    assert store is not None
    assert store.pages(sha256_bytes(blank)) is not None
    assert not list(tmp_path.glob(".ocr-v1.*"))
    before = store.meta.files
    update_fingerprint(tmp_path, {"tesseract": "9", "omp_thread_limit": "1"})
    again = load_ocr(tmp_path)
    assert again is not None
    assert again.meta.files == before
    assert again.meta.fingerprint["tesseract"] == "9"


def test_a_duplicate_chunk_id_is_a_chunking_error(monkeypatch: pytest.MonkeyPatch) -> None:
    from crl_bench.corpus import chunk as chunk_mod
    from crl_bench.corpus.chunk import ChunkingError

    real = Chunk  # the module-level import of the schemas class

    def same_id(**kw: Any) -> Chunk:
        return real(**{**kw, "chunk_id": "doc-a#i#0", "section_path": "i", "chunk_index": 0})

    monkeypatch.setattr(chunk_mod, "Chunk", same_id)
    with pytest.raises(ChunkingError, match="duplicate chunk ids"):
        chunks_of(f"I. INTRODUCTION\n\n{body(3)}\n\nII. BACKGROUND\n\n{body(3)}")
