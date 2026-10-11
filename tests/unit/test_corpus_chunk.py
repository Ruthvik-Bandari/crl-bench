"""Chunking, source offsets and the offline corpus build, on small synthetic documents."""

from __future__ import annotations

import json
from datetime import date
from itertools import pairwise
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from typer.testing import CliRunner

from crl_bench.catalogs.ecfr import parse_section
from crl_bench.cli import app
from crl_bench.corpus.build import (
    CorpusBuildError,
    build_corpus,
    corpus_paths,
    distribution,
    verify_corpus,
)
from crl_bench.corpus.chunk import approx_tokens, chunk_document
from crl_bench.corpus.fetch import SourceRow, source_file
from crl_bench.corpus.ich_dates import IchDate
from crl_bench.corpus.text import (
    PAGE_SEPARATOR,
    DocText,
    cfr_document_text,
    document_text,
    ich_step4_date,
    ich_valid_from,
)
from crl_bench.hashing import sha256_bytes, sha256_text
from crl_bench.ingest.snapshot import SnapshotError
from crl_bench.schemas import CharSpan, ChunkingSection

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
    made = chunks_of(f"36 II. BACKGROUND\n37\n38 {body(3)}")
    assert paths(made) == ["ii"]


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


def _build(w: dict[str, object], cfg: ChunkingSection = CFG, version: str = "v1"):  # type: ignore[no-untyped-def]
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
    )


def test_build_writes_text_free_manifests_and_reports_gaps(world: dict[str, object]) -> None:
    res = _build(world)
    assert res.meta.doc_count == 4
    assert res.meta.counts_by_kind == {"cfr": 2, "fda_guidance": 2}
    assert res.meta.missing == ["fdag-g-gone: no pdf_url in the catalog"]
    assert res.stats.removed == ["cfr-314.110-v20210101"]
    assert list(res.stats.no_text) == ["fdag-g-scan"]
    assert res.stats.low_text_docs == {"fdag-g-scan": [1], "fdag-g-text": [1, 2]}
    assert res.stats.ocr_pages == 0
    docs = [json.loads(x) for x in res.docs_path.read_text("utf-8").splitlines()]
    by_id = {d["doc_id"]: d for d in docs}
    assert by_id["cfr-314.110-v20210101"]["chunk_count"] == 0  # removed version keeps its row
    assert by_id["cfr-314.110-v20190129"]["target_ids"] == ["21 CFR 314.110"]
    assert by_id["fdag-g-scan"]["chunk_count"] == 0
    assert by_id["fdag-g-text"]["valid_from"] is None  # ruling R2
    manifest = res.chunks_path.read_text("utf-8") + res.docs_path.read_text("utf-8")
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
