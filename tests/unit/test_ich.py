from __future__ import annotations

import io
import json
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from email.message import Message
from pathlib import Path
from typing import IO

import pytest
from reportlab.pdfgen.canvas import Canvas

from crl_bench.catalogs.citations import ich_codes_in, normalize_ich_code
from crl_bench.catalogs.ich import (
    IchCatalogError,
    build_ich_catalog,
    covers,
    load_seed,
    verify_pdf,
)
from crl_bench.ingest.snapshot import SnapshotError


def make_pdf(*lines: str) -> bytes:
    buf = io.BytesIO()
    canvas = Canvas(buf)
    for i, line in enumerate(lines):
        canvas.drawString(72, 750 - 20 * i, line)
    canvas.save()
    return buf.getvalue()


GOOD = make_pdf("ICH HARMONISED GUIDELINE", "STABILITY TESTING OF NEW DRUG SUBSTANCES", "Q1A (R2)")


class _Resp(io.BytesIO):
    def __init__(self, body: bytes, content_type: str) -> None:
        super().__init__(body)
        self.headers = Message()
        self.headers["Content-Type"] = content_type


def opener(files: dict[str, tuple[bytes, str]], calls: list[str]):  # type: ignore[no-untyped-def]
    @contextmanager
    def _open(url: str) -> Iterator[IO[bytes]]:
        calls.append(url)
        name = url.rsplit("/", 1)[1]
        if name not in files:
            import urllib.error

            raise urllib.error.HTTPError(url, 404, "nf", None, None)  # type: ignore[arg-type]
        yield _Resp(*files[name])

    return _open


@pytest.mark.parametrize(
    "text", ["ICH Q3B(R2)", "ICH Q3B (R2)", "Q3B (R2)", "q3b(r2)", "ich q3b (r2)", " Q3B(R2) "]
)
def test_normalization(text: str) -> None:
    assert normalize_ich_code(text) == "Q3B(R2)"


def test_normalize_rejects_garbage() -> None:
    with pytest.raises(ValueError, match="not an ICH code"):
        normalize_ich_code("X9")


def test_codes_in_text() -> None:
    text = "per ICH Q3B (R2), ich q1a, ICH M7 and ICH E14."
    assert ich_codes_in(text) == ["Q3B(R2)", "Q1A", "M7", "E14"]


def test_covers_bare_by_revision() -> None:
    assert covers({"Q3B(R2)"}, "Q3B")
    assert covers({"Q3B(R2)"}, "Q3B(R2)")
    assert not covers({"Q3B(R2)"}, "Q3B(R1)")
    assert not covers({"Q3BX(R2)"}, "Q3B")


def test_verify_pdf_pass_and_fail() -> None:
    assert verify_pdf(GOOD, "Q1A(R2)", "stability") is None
    assert "code" in (verify_pdf(GOOD, "Q9", "stability") or "")
    assert "title word" in (verify_pdf(GOOD, "Q1A(R2)", "photostability") or "")
    assert "unreadable" in (verify_pdf(b"%PDF-garbage", "Q1A(R2)", "x") or "")


def seed(tmp_path: Path) -> Path:
    path = tmp_path / "seed.yaml"
    path.write_text(
        json.dumps(
            {
                "entries": [
                    {
                        "code": "Q1A(R2)",
                        "title": "Stability Testing",
                        "files": ["wrong.pdf", "Q1A.pdf"],
                    },
                    {"code": "Q1B", "title": "Photostability", "files": ["html.pdf"]},
                    {"code": "Q1C", "title": "New Dosage Forms", "files": ["Q1C.pdf"]},
                    {"code": "Q3B(R1)", "title": "Cited", "files": []},
                ]
            }
        )
    )
    return path


def test_build_catalog_verifies_and_keeps_failures(tmp_path: Path) -> None:
    calls: list[str] = []
    files = {
        "wrong.pdf": (make_pdf("Something else"), "application/pdf"),
        "Q1A.pdf": (GOOD, "application/pdf"),
        "html.pdf": (b"<html>", "text/html"),
    }
    sleeps: list[float] = []
    manifests = tmp_path / "m"
    meta, records = build_ich_catalog(
        tmp_path / "raw",
        manifests,
        seed(tmp_path),
        {"Q1A", "Q1B"},
        date(2026, 10, 5),
        today=date(2026, 10, 10),
        opener=opener(files, calls),
        sleep=sleeps.append,
    )
    by = {r.code: r for r in records}
    assert by["Q1A(R2)"].verified
    assert by["Q1A(R2)"].version == "R2"
    assert by["Q1A(R2)"].pdf_url == "https://database.ich.org/sites/default/files/Q1A.pdf"
    assert by["Q1A(R2)"].pdf_sha256 is not None
    assert not by["Q1B"].verified
    assert by["Q1B"].pdf_url is None
    assert not by["Q1C"].verified
    assert "404" in meta.unverified["Q1C"]
    assert "not application/pdf" in meta.unverified["Q1B"]
    assert "no candidate" in meta.unverified["Q3B(R1)"]
    assert (meta.record_count, meta.verified_count) == (4, 1)
    assert (tmp_path / "raw" / "ich" / "Q1A.pdf").is_file()
    assert (manifests / "catalog-ich-2026-10-10.jsonl").is_file()
    assert sleeps  # requests were paced

    # re-run: the verified PDF comes from disk; the frozen catalog is unchanged
    calls.clear()
    build_ich_catalog(
        tmp_path / "raw", manifests, seed(tmp_path), {"Q1A"}, date(2026, 10, 5),
        opener=opener(files, calls), sleep=lambda _: None,
    )  # fmt: skip
    assert not any(c.endswith("Q1A.pdf") for c in calls)


def test_refuses_when_a_cited_code_is_missing(tmp_path: Path) -> None:
    with pytest.raises(IchCatalogError, match="Q9"):
        build_ich_catalog(
            tmp_path / "raw", tmp_path / "m", seed(tmp_path), {"Q9"}, date(2026, 10, 5),
            opener=opener({}, []),
        )  # fmt: skip


def test_frozen_catalog_refuses_changes(tmp_path: Path) -> None:
    good = {"Q1A.pdf": (GOOD, "application/pdf"), "wrong.pdf": (GOOD, "application/pdf")}
    args = (tmp_path / "raw", tmp_path / "m", seed(tmp_path), {"Q1A"}, date(2026, 10, 5))
    build_ich_catalog(
        *args, today=date(2026, 10, 10), opener=opener(good, []), sleep=lambda _: None
    )
    for cached in (tmp_path / "raw" / "ich").glob("*.pdf"):
        cached.unlink()
    with pytest.raises(SnapshotError, match="frozen"):
        build_ich_catalog(*args, opener=opener({}, []), sleep=lambda _: None)


def test_verify_pdf_code_needs_a_token_boundary() -> None:
    e14 = make_pdf("ICH HARMONISED GUIDELINE", "THE CLINICAL EVALUATION OF QT", "E14")
    assert "code E1 not on page 1" in (verify_pdf(e14, "E1", "clinical") or "")
    assert verify_pdf(e14, "E14", "clinical") is None
    e1 = make_pdf("ICH HARMONISED GUIDELINE", "CLINICAL SAFETY", "ICH E1")
    assert verify_pdf(e1, "E1", "clinical") is None
    glued = make_pdf("CLINICAL SAFETY", "XE1")
    assert verify_pdf(glued, "E1", "clinical") is not None


@pytest.mark.parametrize("name", ["../x.pdf", "a/b.pdf", "a\\b.pdf", "%2e%2e/x.pdf", "..%2Fx.pdf"])
def test_seed_rejects_path_like_file_names(tmp_path: Path, name: str) -> None:
    path = tmp_path / "seed.yaml"
    path.write_text(json.dumps({"entries": [{"code": "Q1B", "title": "T", "files": [name]}]}))
    with pytest.raises(IchCatalogError, match="bare name"):
        load_seed(path)


def test_ich_yaml_rejects_duplicate_keys(tmp_path: Path) -> None:
    from crl_bench.corpus.ich_dates import IchDatesError, load_ich_chains, load_ich_dates

    dup = tmp_path / "ich-dates.yaml"
    dup.write_text(
        "entries:\n"
        "  E1: {date: 1994-10-27, milestone: step4, page: 1, source: page1}\n"
        "  E1: {date: 1999-01-01, milestone: step4, page: 1, source: page1}\n",
        encoding="utf-8",
    )
    with pytest.raises(IchDatesError, match="duplicate key 'E1'"):
        load_ich_dates(dup)
    chains = tmp_path / "ich-chains.yaml"
    chains.write_text("chains: []\naddenda: []\nchains: []\n", encoding="utf-8")
    with pytest.raises(IchDatesError, match="duplicate key 'chains'"):
        load_ich_chains(chains)
