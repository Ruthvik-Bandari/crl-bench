from __future__ import annotations

import gzip
import io
import json
import urllib.error
from collections.abc import Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager
from datetime import date
from pathlib import Path
from typing import IO

import pytest

from crl_bench.catalogs.ecfr import (
    CFR_PARTS,
    EcfrClient,
    EcfrError,
    EcfrHistory,
    is_covered,
    parse_section,
)


def version(ident: str, day: str, removed: bool = False) -> dict[str, object]:
    return {
        "date": day,
        "identifier": ident,
        "removed": removed,
        "type": "section",
        "part": ident.split(".")[0],
    }


VERSIONS = {
    # 314.50 present from the start; 314.99 added 2018 and removed 2020; 314.70 only from 2018
    "314": [
        version("314.50", "2016-12-23"),
        version("314.50", "2019-01-01"),
        version("314.99", "2016-12-23"),
        version("314.99", "2020-01-01", removed=True),
        version("314.70", "2018-06-01"),
    ],
    "208": [version("208.24", "2016-11-29")],
}
SECTION_XML = (
    b'<DIV8 N="314.110" TYPE="SECTION"><HEAD>\xc2\xa7 314.110 Complete response letter.</HEAD>'
    b"<P>(a) <I>Letter.</I> FDA will send one.</P><P>(1) First.</P><P>(i) Roman.</P>"
    b"<P>(2) Second.</P><P>(b) Applicant actions.</P><P>(1) Resubmit.</P></DIV8>"
)


class Fake:
    def __init__(self, gzipped: bool = False) -> None:
        self.calls: list[tuple[str, dict[str, str]]] = []
        self.gzipped = gzipped

    def __call__(self, url: str, headers: Mapping[str, str]) -> AbstractContextManager[IO[bytes]]:
        return self._open(url, headers)

    @contextmanager
    def _open(self, url: str, headers: Mapping[str, str]) -> Iterator[IO[bytes]]:
        self.calls.append((url, dict(headers)))
        if "/versions/" in url:
            part = url.rsplit("part=", 1)[1]
            body = json.dumps({"content_versions": VERSIONS.get(part, [])}).encode()
        elif "missing" in url:
            raise urllib.error.HTTPError(url, 404, "nf", None, None)  # type: ignore[arg-type]
        else:
            body = SECTION_XML
        yield io.BytesIO(gzip.compress(body) if self.gzipped else body)


def client(tmp_path: Path, fake: Fake, sleeps: list[float] | None = None) -> EcfrClient:
    clock = [0.0]

    def sleep(seconds: float) -> None:
        if sleeps is not None:
            sleeps.append(seconds)
        clock[0] += seconds

    return EcfrClient(tmp_path, fake, sleep=sleep, clock=lambda: clock[0])


def history(tmp_path: Path) -> EcfrHistory:
    fake = Fake()
    # parts without versions would be an error; give every part the 208 history shape
    for part in CFR_PARTS:
        VERSIONS.setdefault(str(part), [version(f"{part}.1", "2016-12-23")])
    return EcfrHistory(client(tmp_path, fake))


def test_point_in_time_selection(tmp_path: Path) -> None:
    h = history(tmp_path)
    assert h.exists("314.50", date(2017, 1, 1)).exists is True
    assert h.exists("314.70", date(2018, 5, 31)).exists is False  # not yet added
    assert h.exists("314.70", date(2018, 6, 1)).exists is True
    assert h.exists("314.99", date(2019, 12, 31)).exists is True
    assert h.exists("314.99", date(2020, 1, 1)).exists is False  # removed
    assert h.exists("314.50", date(2019, 1, 1)).version_date == date(2019, 1, 1)
    assert h.exists("314.50", date(2018, 12, 31)).version_date == date(2016, 12, 23)


def test_clamp_is_per_part_and_unknown_not_false(tmp_path: Path) -> None:
    h = history(tmp_path)
    assert h.earliest == date(2016, 11, 29)
    early = h.exists("314.70", date(2016, 12, 1))  # before part 314's own history
    assert (early.exists, early.clamped, early.as_of) == (None, True, date(2016, 12, 23))
    assert h.exists("314.50", date(2010, 1, 1)).exists is True  # clamped but present
    assert h.exists("314.50", date(2010, 1, 1)).clamped is True
    assert h.exists("208.24", date(2016, 12, 1)).clamped is False
    assert h.structure(date(2018, 1, 1)) >= {"314.50", "314.99", "208.24"}
    assert "314.70" not in h.structure(date(2018, 1, 1))


def test_uncovered_part_is_refused(tmp_path: Path) -> None:
    assert not is_covered("820.30")
    assert is_covered("208.24")
    with pytest.raises(EcfrError, match="outside"):
        history(tmp_path).exists("820.30", date(2020, 1, 1))


def test_gzip_header_decompression_and_cache(tmp_path: Path) -> None:
    fake = Fake(gzipped=True)
    c = client(tmp_path, fake)
    xml = c.section_xml(date(2019, 1, 29), "314.110")
    assert xml == SECTION_XML
    assert fake.calls[0][1]["Accept-Encoding"] == "gzip"
    assert "full/2019-01-29/title-21.xml?part=314&section=314.110" in fake.calls[0][0]
    assert (tmp_path / "ecfr" / "section-2019-01-29-314.110.xml").read_bytes() == SECTION_XML
    c.section_xml(date(2019, 1, 29), "314.110")
    client(tmp_path, fake).section_text(date(2019, 1, 29), "314.110")  # new client, same disk
    assert len(fake.calls) == 1  # cache hits never touch the network


def test_requests_are_spaced(tmp_path: Path) -> None:
    sleeps: list[float] = []
    c = client(tmp_path, Fake(), sleeps)
    c.versions_bytes(314)
    c.versions_bytes(208)
    assert sleeps == [0.5]


def test_http_error_is_typed(tmp_path: Path) -> None:
    with pytest.raises(EcfrError, match="404"):
        client(tmp_path, Fake()).section_xml(date(2019, 1, 1), "314.missing")


def test_section_text_paragraph_labels() -> None:
    sec = parse_section(section_xml=SECTION_XML, as_of=date(2019, 1, 29))
    assert sec.section_id == "314.110"
    assert sec.heading == "Complete response letter."
    assert [p.label for p in sec.paragraphs] == [
        "(a)",
        "(a)(1)",
        "(a)(1)(i)",
        "(a)(2)",
        "(b)",
        "(b)(1)",
    ]
    assert sec.paragraphs[0].text == "Letter. FDA will send one."


def test_dates_after_the_fetch_date_clamp_to_it(tmp_path: Path) -> None:
    fake = Fake()
    for part in CFR_PARTS:
        VERSIONS.setdefault(str(part), [version(f"{part}.1", "2016-12-23")])
    h = EcfrHistory(client(tmp_path, fake), fetch_date=date(2026, 10, 10))
    late = h.exists("314.50", date(2030, 1, 1))
    assert (late.exists, late.clamped, late.after_freeze) == (True, True, True)
    assert late.as_of == date(2026, 10, 10)
    gone = h.exists("314.77", date(2030, 1, 1))  # absent: unknown, never False
    assert (gone.exists, gone.after_freeze) == (None, True)
    assert h.exists("314.77", date(2026, 10, 10)).exists is False  # the fetch date is not clamped
    # without a fetch date there is no upper clamp
    assert EcfrHistory(client(tmp_path, fake)).exists("314.77", date(2030, 1, 1)).exists is False


def test_pending_versions_are_not_cached_until_committed(tmp_path: Path) -> None:
    fake = Fake()
    c = client(tmp_path, fake)
    c.versions_bytes(208)
    assert not (tmp_path / "ecfr").exists()
    assert c.versions_bytes(208) == c.versions_bytes(208)  # held in memory, one request
    assert len(fake.calls) == 1
    c.commit_versions()
    assert (tmp_path / "ecfr" / "versions-title-21-part-208.json").is_file()
