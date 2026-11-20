"""Point-in-time eCFR section store (title 21).

Existence of a section as of a date comes from the versioner ``versions`` endpoint: one
response per part, cached on disk. A section exists as of D when its latest version dated
on or before D is not ``removed``. eCFR history starts at a finite date; a date before it
is *clamped* to the earliest version and flagged, and a section absent from that earliest
history is then *unknown* (``None``), never ``False``.

Parts outside ``CFR_PARTS`` are not covered at all: a reference into them can say nothing.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import xml.etree.ElementTree as ET
import zlib
from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import IO

from pydantic import BaseModel, ConfigDict

from crl_bench.hashing import sha256_bytes
from crl_bench.ingest.download import https_open
from crl_bench.io import atomic_write_bytes

BASE = "https://www.ecfr.gov/api/versioner/v1"
CFR_PARTS: tuple[int, ...] = (201, 208, 210, 211, 312, 314, 320, 600, 601, 610)
MIN_INTERVAL_S = 0.5
_RETRIES = 3
MAX_RESPONSE_BYTES = 20 * 1024 * 1024  # cap on one response, compressed and decompressed

HeaderOpener = Callable[[str, Mapping[str, str]], AbstractContextManager[IO[bytes]]]


class EcfrError(RuntimeError):
    pass


def default_opener(url: str, headers: Mapping[str, str]) -> AbstractContextManager[IO[bytes]]:
    return https_open(url, headers)


def part_of(section: str) -> int:
    """The part number of a section id such as ``314.110``."""
    head = section.split(".", 1)[0]
    if not head.isdigit():
        raise EcfrError(f"not a section id: {section!r}")
    return int(head)


def is_covered(section: str) -> bool:
    return part_of(section) in CFR_PARTS


class CfrParagraph(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    label: str  # "(b)(1)"; empty for unlabelled paragraphs
    text: str


class CfrSection(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    section_id: str
    as_of: date
    heading: str
    paragraphs: list[CfrParagraph]


@dataclass(frozen=True, slots=True)
class Existence:
    exists: bool | None
    as_of: date  # the date actually evaluated (the earliest history date when clamped)
    clamped: bool
    version_date: date | None  # date of the governing version; None when there is none
    after_freeze: bool = False  # clamped because the date lies after the catalog fetch date


@dataclass(frozen=True, slots=True)
class _Version:
    date: date
    removed: bool  # eCFR's own flag, or a "[Reserved]" name: a reserved section does not exist
    name: str


class EcfrClient:
    """Cached, paced access to the eCFR versioner API. A cache hit never touches the network."""

    def __init__(
        self,
        raw_dir: Path,
        opener: HeaderOpener = default_opener,
        *,
        min_interval: float = MIN_INTERVAL_S,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._dir = raw_dir / "ecfr"
        self._opener = opener
        self._interval = min_interval
        self._sleep = sleep
        self._clock = clock
        self._last: float | None = None
        self._pending: dict[str, bytes] = {}  # versions fetched but not yet written

    def _fetch(self, url: str) -> bytes:
        for attempt in range(_RETRIES):
            if self._last is not None:
                wait = self._last + self._interval - self._clock()
                if wait > 0:
                    self._sleep(wait)
            self._last = self._clock()
            try:
                with self._opener(url, {"Accept-Encoding": "gzip"}) as response:
                    data = response.read(MAX_RESPONSE_BYTES + 1)
                if len(data) > MAX_RESPONSE_BYTES:
                    raise EcfrError(f"{url}: response exceeds {MAX_RESPONSE_BYTES} bytes")
            except urllib.error.HTTPError as exc:
                if exc.code < 500 or attempt == _RETRIES - 1:
                    raise EcfrError(f"{url}: HTTP {exc.code}") from exc
                self._sleep(2.0 * (attempt + 1))
            except OSError as exc:
                if attempt == _RETRIES - 1:
                    raise EcfrError(f"{url}: {exc}") from exc
                self._sleep(2.0 * (attempt + 1))
            else:
                return _gunzip(url, data) if data[:2] == b"\x1f\x8b" else data
        raise AssertionError("unreachable")  # pragma: no cover

    def _cached(self, name: str, url: str, *, defer: bool = False) -> bytes:
        path = self._dir / name
        if path.is_file():
            return path.read_bytes()
        if name in self._pending:
            return self._pending[name]
        data = self._fetch(url)
        if defer:  # the caller commits it once its frozen-catalog checks have passed
            self._pending[name] = data
        else:
            atomic_write_bytes(path, data)
        return data

    def versions_bytes(self, part: int) -> bytes:
        """Versions of one part. A fetch is held in memory until ``commit_versions``."""
        return self._cached(
            versions_name(part), f"{BASE}/versions/title-21.json?part={part}", defer=True
        )

    def commit_versions(self) -> None:
        """Write the versions fetched so far into the cache (after the frozen guard passed)."""
        for name, data in self._pending.items():
            atomic_write_bytes(self._dir / name, data)
        self._pending.clear()

    def section_xml(self, as_of: date, section: str) -> bytes:
        part = part_of(section)
        url = f"{BASE}/full/{as_of.isoformat()}/title-21.xml?part={part}&section={section}"
        return self._cached(f"section-{as_of.isoformat()}-{section}.xml", url)

    def section_text(self, as_of: date, section: str) -> CfrSection:
        return parse_section(section_xml=self.section_xml(as_of, section), as_of=as_of)


def versions_name(part: int) -> str:
    return f"versions-title-21-part-{part}.json"


def _gunzip(url: str, data: bytes) -> bytes:
    inflater = zlib.decompressobj(16 + zlib.MAX_WBITS)
    try:
        out = inflater.decompress(data, MAX_RESPONSE_BYTES + 1)
    except zlib.error as exc:
        raise EcfrError(f"{url}: bad gzip data: {exc}") from exc
    if len(out) > MAX_RESPONSE_BYTES:
        raise EcfrError(f"{url}: decompressed response exceeds {MAX_RESPONSE_BYTES} bytes")
    return out


def _parse_versions(data: bytes) -> list[tuple[str, _Version]]:
    try:
        rows = json.loads(data)["content_versions"]
        out: list[tuple[str, _Version]] = []
        for r in rows:
            ident = r["identifier"]
            # "610.11-610.11a" is a range of sections, never a section a citation can name.
            if r.get("type") != "section" or "-" in ident:
                continue
            name = str(r.get("name") or "")
            removed = bool(r["removed"]) or "[reserved]" in name.casefold()
            out.append((ident, _Version(date.fromisoformat(r["date"]), removed, name)))
        return out
    except (KeyError, TypeError, ValueError) as exc:
        raise EcfrError(f"unexpected versions response: {exc!r}") from exc


class EcfrHistory:
    """Section existence over time for ``CFR_PARTS``, computed locally from the versions.

    ``earliest`` is the earliest history across the parts. Clamping, however, uses each part's
    own earliest date (``part_earliest``): part 314 history starts 2016-12-23 while part 208
    starts 2016-11-29, and a 314 section dated in between is unknown, not absent.
    """

    def __init__(
        self,
        client: EcfrClient,
        parts: tuple[int, ...] = CFR_PARTS,
        *,
        fetch_date: date | None = None,
    ) -> None:
        self.parts = parts
        # A date after the fetch date is beyond what this history can say: it is clamped.
        self.fetch_date = fetch_date
        self.versions_raw: dict[int, bytes] = {}
        self.versions_sha256: dict[str, str] = {}
        self._by_section: dict[str, list[_Version]] = {}
        self.part_earliest: dict[int, date] = {}  # history starts at different dates per part
        for part in parts:
            raw = client.versions_bytes(part)
            self.versions_raw[part] = raw
            self.versions_sha256[str(part)] = sha256_bytes(raw)
            for ident, version in _parse_versions(raw):
                self._by_section.setdefault(ident, []).append(version)
                self.part_earliest[part] = min(
                    version.date, self.part_earliest.get(part, version.date)
                )
        if set(self.part_earliest) != set(parts):
            raise EcfrError(
                f"no section versions for parts {sorted(set(parts) - set(self.part_earliest))}"
            )
        for versions in self._by_section.values():
            versions.sort(key=lambda v: v.date)
        self.earliest: date = min(self.part_earliest.values())  # earliest across all parts

    def iter_versions(self) -> Iterator[tuple[str, date, bool]]:
        """Every (section, version date, removed) in the covered parts, sorted.

        eCFR lists one row per issue of the same amendment date; they are one text, so the
        last row per (section, date) stands, as ``exists`` reads it.
        """
        for section in sorted(self._by_section):
            for when, v in {v.date: v for v in self._by_section[section]}.items():
                yield section, when, v.removed

    def exists(self, section: str, on: date) -> Existence:
        part = part_of(section)
        if part not in self.parts:
            raise EcfrError(f"part {part} is outside the covered parts {list(self.parts)}")
        # Clamp per part: a date between the global earliest and this part's own earliest
        # history is still outside what eCFR can tell us about this part.
        earliest = self.part_earliest[part]
        evaluated = on
        after_freeze = False
        if on < earliest:
            evaluated = earliest
        elif self.fetch_date is not None and on > self.fetch_date:
            evaluated, after_freeze = self.fetch_date, True
        clamped = evaluated != on
        governing = [v for v in self._by_section.get(section, []) if v.date <= evaluated]
        if not governing:
            return Existence(None if clamped else False, evaluated, clamped, None, after_freeze)
        latest = governing[-1]
        if latest.removed:
            return Existence(
                None if clamped else False, evaluated, clamped, latest.date, after_freeze
            )
        return Existence(True, evaluated, clamped, latest.date, after_freeze)

    def structure(self, on: date) -> set[str]:
        """Section ids that exist as of ``on`` (clamped to the earliest history)."""
        return {s for s in self._by_section if self.exists(s, on).exists}


_LABEL = re.compile(r"\(([A-Za-z0-9]+)\)\s*")
_ROMAN = re.compile(r"^[ivxl]+$")


def _level(token: str, path: list[str]) -> int:
    """Nesting level of a paragraph label: (a)=0, (1)=1, (i)=2, (A)=2 or 3."""
    if token.isdigit():
        return 1
    if token.isupper():
        return 3 if len(path) >= 3 and not path[2].isupper() else 2
    if _ROMAN.fullmatch(token) and len(path) >= 2 and path[1].isdigit():
        return 2
    return 0


def parse_section(*, section_xml: bytes, as_of: date) -> CfrSection:
    root = ET.fromstring(section_xml)  # noqa: S314 (allowlisted hosts only)
    section_id = root.get("N") or ""
    head = " ".join("".join(root.findtext("HEAD") or "").split())
    heading = re.sub(r"^§\s*" + re.escape(section_id) + r"\s*", "", head)
    paragraphs: list[CfrParagraph] = []
    path: list[str] = []
    for el in root.iter():
        if el.tag not in ("P", "FP"):
            continue
        text = " ".join("".join(el.itertext()).split())
        labels: list[str] = []
        while m := _LABEL.match(text):
            labels.append(m.group(1))
            text = text[m.end() :]
        for token in labels:
            level = _level(token, path)
            level = min(level, len(path))
            del path[level:]
            path.append(token)
        label = "".join(f"({p})" for p in path) if labels else ""
        paragraphs.append(CfrParagraph(label=label, text=text))
    return CfrSection(section_id=section_id, as_of=as_of, heading=heading, paragraphs=paragraphs)
