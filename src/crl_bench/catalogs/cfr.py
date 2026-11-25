"""Frozen catalog of the CFR sections the letters cite, with existence as of each letter date."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

from crl_bench.catalogs.citations import cfr_sections_in, included_letters
from crl_bench.catalogs.ecfr import (
    CFR_PARTS,
    EcfrClient,
    EcfrHistory,
    is_covered,
    parse_section,
    versions_name,
)
from crl_bench.hashing import sha256_bytes, sha256_text
from crl_bench.ingest.snapshot import SnapshotError, guard_frozen, to_jsonl, write_snapshot
from crl_bench.io import atomic_write_bytes
from crl_bench.schemas import CfrCatalogMeta, CfrCatalogRow

_STEM = "catalog-cfr"


@dataclass(frozen=True, slots=True)
class AbsentCitation:
    letter_id: str
    section: str
    letter_date: date
    clamped: bool  # True: unknown rather than absent


@dataclass(frozen=True, slots=True)
class CfrCatalogResult:
    meta: CfrCatalogMeta
    rows: list[CfrCatalogRow]
    absent: list[AbsentCitation]  # exists is False, and not merely clamped-unknown
    unknown: list[AbsentCitation]


def catalog_paths(manifest_dir: Path, export: str) -> tuple[Path, Path]:
    return manifest_dir / f"{_STEM}-{export}.jsonl", manifest_dir / f"{_STEM}-{export}.meta.json"


def build_cfr_catalog(
    raw_dir: Path,
    manifest_dir: Path,
    interim_dir: Path,
    export: str,
    client: EcfrClient,
    *,
    today: date | None = None,
    catalog_dir: Path | None = None,
) -> CfrCatalogResult:
    """Build (or verify against) the frozen CFR catalog.

    Nothing is written until every guard has passed: not the manifest, not the meta, and not
    the versions cache. Then the versions responses are cached under ``raw_dir`` and, when
    ``catalog_dir`` is given, copied to ``catalog_dir/ecfr`` (the committed history that
    ``load_catalogs`` reads).
    """
    manifest_path, meta_path = catalog_paths(manifest_dir, export)
    previous = (
        CfrCatalogMeta.model_validate_json(meta_path.read_text("utf-8"))
        if meta_path.is_file()
        else None
    )
    fetch_date = previous.fetch_date if previous else (today or datetime.now(UTC).date())
    history = EcfrHistory(client, fetch_date=fetch_date)
    if previous and previous.versions_sha256 != history.versions_sha256:
        raise SnapshotError(
            f"eCFR versions changed for frozen {meta_path.name}; nothing was written. "
            f"Re-freeze deliberately by deleting it"
        )

    cited: set[str] = set()
    citations: list[tuple[str, str, date]] = []  # (letter_id, section, letter_date)
    for letter in included_letters(manifest_dir, interim_dir, export):
        for section in dict.fromkeys(cfr_sections_in(letter.text)):
            cited.add(section)
            if is_covered(section) and letter.letter_date is not None:
                citations.append((letter.letter_id, section, letter.letter_date))
    needed = sorted({(s, d) for _, s, d in citations})

    rows: list[CfrCatalogRow] = []
    fetched: set[tuple[str, date]] = set()
    state: dict[tuple[str, date], tuple[bool | None, bool]] = {}
    for section, on in needed:
        ex = history.exists(section, on)
        heading: str | None = None
        sha: str | None = None
        if ex.exists and ex.version_date is not None:
            xml = client.section_xml(ex.version_date, section)
            sha = sha256_bytes(xml)
            heading = parse_section(section_xml=xml, as_of=ex.version_date).heading
            fetched.add((section, ex.version_date))
        state[(section, on)] = (ex.exists, ex.clamped)
        rows.append(
            CfrCatalogRow(
                section_id=section,
                as_of=on,
                clamped=ex.clamped,
                exists=ex.exists,
                heading=heading,
                xml_sha256=sha,
            )
        )

    absent = [
        AbsentCitation(lid, s, d, clamped=False)
        for lid, s, d in citations
        if state[(s, d)][0] is False
    ]
    unknown = [
        AbsentCitation(lid, s, d, clamped=True)
        for lid, s, d in citations
        if state[(s, d)][0] is None
    ]

    manifest_text = to_jsonl(rows)
    manifest_sha = sha256_text(manifest_text)
    guard_frozen(
        previous.manifest_sha256 if previous else None, manifest_sha, meta_path, "CFR catalog"
    )
    meta = previous or CfrCatalogMeta(
        source="ecfr_versioner",
        letters_export_date=date.fromisoformat(export),
        fetch_date=fetch_date,
        parts=list(CFR_PARTS),
        earliest_history=history.earliest,
        versions_sha256=history.versions_sha256,
        sections_cited=len(cited),
        sections_needed=len({s for s, _ in needed}),
        record_count=len(rows),
        exists_count=sum(r.exists is True for r in rows),
        absent_count=sum(r.exists is False for r in rows),
        unknown_count=sum(r.exists is None for r in rows),
        clamped_count=sum(r.clamped for r in rows),
        texts_fetched=len(fetched),
        manifest_sha256=manifest_sha,
    )
    if len(rows) != meta.record_count:
        raise SnapshotError("CFR catalog row count differs from its frozen meta")
    client.commit_versions()
    if catalog_dir is not None:
        for part, raw in history.versions_raw.items():
            atomic_write_bytes(catalog_dir / "ecfr" / versions_name(part), raw)
    write_snapshot(manifest_path, manifest_text, meta_path, meta)
    return CfrCatalogResult(meta, rows, absent, unknown)


def load_cfr_headings(manifest_dir: Path, export: str) -> dict[str, str]:
    """Section id -> heading (from the latest fetched version) out of the frozen CFR catalog."""
    manifest_path, _ = catalog_paths(manifest_dir, export)
    best: dict[str, tuple[date, str]] = {}
    for line in manifest_path.read_text("utf-8").splitlines():
        row = CfrCatalogRow.model_validate_json(line)
        if row.heading and (row.section_id not in best or row.as_of > best[row.section_id][0]):
            best[row.section_id] = (row.as_of, row.heading)
    return {k: v[1] for k, v in sorted(best.items())}
