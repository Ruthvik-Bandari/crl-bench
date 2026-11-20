"""Letter reference inventory: every citation in every included letter, resolved and frozen.

The committed outputs hold ids, spans and the citation strings (at most 120 characters) only.
``reports/reference-resolution.md`` is deterministic (no timestamps) and its "Retrieval corpus
seed" section is the seed list for the retrieval corpus.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from crl_bench.catalogs.cfr import catalog_paths as cfr_paths
from crl_bench.catalogs.cfr import load_cfr_headings
from crl_bench.catalogs.citations import included_letters
from crl_bench.hashing import sha256_file, sha256_text
from crl_bench.ingest.snapshot import SnapshotError, guard_frozen, to_jsonl, write_snapshot
from crl_bench.io import atomic_write_text
from crl_bench.references.extract import find_references
from crl_bench.references.resolve import Catalogs, load_catalogs, resolve
from crl_bench.schemas import CitationStatus, LetterReference, ReferencesMeta

KINDS = ("cfr", "ich", "fda_guidance", "statute")
TOP_TARGETS = 30
TOP_UNRESOLVED = 40
SEED_MIN_LETTERS = 2


@dataclass(frozen=True, slots=True)
class InventoryResult:
    meta: ReferencesMeta
    rows: list[LetterReference]
    report: str


def inventory_paths(manifest_dir: Path, export: str) -> tuple[Path, Path]:
    stem = f"references-{export}"
    return manifest_dir / f"{stem}.jsonl", manifest_dir / f"{stem}.meta.json"


def _manifest_sha(path: Path) -> str:
    return str(json.loads(path.read_text("utf-8"))["manifest_sha256"])


def _input_meta(
    manifest_dir: Path, export: str, rows: list[LetterReference], catalogs: Catalogs
) -> ReferencesMeta:
    """The pinned inputs; counts and the manifest sha are filled in by the caller's rows.

    The eCFR versions sha is the one of the history actually loaded, not copied from a meta.
    """
    guidance = sorted(manifest_dir.glob("catalog-fda-guidance-*.meta.json"))
    ich = sorted(manifest_dir.glob("catalog-ich-*.meta.json"))
    if len(guidance) != 1 or len(ich) != 1:
        raise SnapshotError("expected exactly one frozen FDA guidance catalog and one ICH catalog")
    _, cfr_meta = cfr_paths(manifest_dir, export)
    cfr = json.loads(cfr_meta.read_text("utf-8"))
    text = to_jsonl(rows)
    return ReferencesMeta(
        letters_export_date=date.fromisoformat(export),
        letters_manifest_sha256=_manifest_sha(manifest_dir / f"openfda-crl-{export}.meta.json"),
        extraction_meta_sha256=sha256_file(manifest_dir / f"extraction-{export}.meta.json"),
        guidance_manifest_sha256=_manifest_sha(guidance[0]),
        cfr_manifest_sha256=cfr["manifest_sha256"],
        ecfr_versions_sha256=dict(catalogs.ecfr.versions_sha256),
        ich_manifest_sha256=_manifest_sha(ich[0]),
        letter_count=len({r.letter_id for r in rows}),
        record_count=len(rows),
        manifest_sha256=sha256_text(text),
    )


def build_rows(
    manifest_dir: Path, interim_dir: Path, export: str, catalogs: Catalogs
) -> tuple[list[LetterReference], int]:
    """Resolve every reference of every included letter. Returns (rows, letter count)."""
    rows: list[LetterReference] = []
    letters = 0
    for letter in included_letters(manifest_dir, interim_dir, export):
        letters += 1
        for ref in find_references(letter.text):
            res = resolve(ref, letter.letter_date, catalogs)
            rows.append(LetterReference(letter_id=letter.letter_id, **res.model_dump()))
    rows.sort(key=lambda r: (r.letter_id, r.ref.span.start, r.ref.span.end))
    return rows, letters


# ---- report ---------------------------------------------------------------------------------


def _cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")


def _table(header: list[str], body: list[list[str]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    out += ["| " + " | ".join(_cell(c) for c in row) + " |" for row in body]
    return out


def _titles(catalogs: Catalogs, cfr_headings: dict[str, str]) -> dict[str, dict[str, str]]:
    return {
        "cfr": {f"21 CFR {s}": h for s, h in cfr_headings.items()},
        "ich": {r.code: r.title for r in catalogs.ich},
        "fda_guidance": {r.guidance_id: r.title for r in catalogs.guidance},
        "statute": {},
    }


def _target_stats(
    rows: list[LetterReference],
) -> dict[str, dict[str, tuple[int, int]]]:
    """kind -> target id -> (citing letters, references), resolved references only."""
    letters: dict[str, dict[str, set[str]]] = {k: defaultdict(set) for k in KINDS}
    refs: dict[str, Counter[str]] = {k: Counter() for k in KINDS}
    for r in rows:
        if r.status is CitationStatus.RESOLVED:
            for t in r.targets:
                letters[r.ref.kind][t].add(r.letter_id)
                refs[r.ref.kind][t] += 1
    return {k: {t: (len(letters[k][t]), refs[k][t]) for t in letters[k]} for k in KINDS}


def _ranked(stats: dict[str, tuple[int, int]]) -> list[tuple[str, int, int]]:
    return sorted(((t, n, c) for t, (n, c) in stats.items()), key=lambda x: (-x[1], -x[2], x[0]))


def render_report(
    rows: list[LetterReference],
    letter_count: int,
    catalogs: Catalogs,
    cfr_headings: dict[str, str],
) -> str:
    titles = _titles(catalogs, cfr_headings)
    stats = _target_stats(rows)
    out = [
        "# Reference resolution",
        "",
        "Aggregates, letter IDs, catalog ids and titles, and citation strings (at most 120 "
        "characters) only; no letter text. Generated by `crl-bench references letters`. "
        "`unresolved` is never evidence of a bad citation (D-003, D-014).",
        "",
        f"Letters: {letter_count}. References: {len(rows)}.",
        "",
        "## 1. Counts by kind and status",
        "",
    ]
    statuses = [s.value for s in CitationStatus]
    by: Counter[tuple[str, str]] = Counter((r.ref.kind, r.status.value) for r in rows)
    body = [
        [k, *(str(by[(k, s)]) for s in statuses), str(sum(by[(k, s)] for s in statuses))]
        for k in KINDS
    ]
    body.append(["total", *(str(sum(by[(k, s)] for k in KINDS)) for s in statuses), str(len(rows))])
    out += _table(["kind", *statuses, "total"], body)

    out += ["", f"## 2. Top {TOP_TARGETS} resolved targets per kind", ""]
    for k in KINDS:
        out += [f"### {k}", ""]
        ranked = _ranked(stats[k])[:TOP_TARGETS]
        if not ranked:
            out += ["none", ""]
            continue
        out += _table(
            ["id", "title", "citing letters", "references"],
            [[t, titles[k].get(t, ""), str(n), str(c)] for t, n, c in ranked],
        )
        out.append("")

    out += [f"## 3. Unresolved FDA guidance strings (top {TOP_UNRESOLVED})", ""]
    groups: Counter[str] = Counter()
    for r in rows:
        if r.ref.kind == "fda_guidance" and r.status is CitationStatus.UNRESOLVED:
            groups[" ".join(r.ref.raw.casefold().split())] += 1
    top = sorted(groups.items(), key=lambda x: (-x[1], x[0]))[:TOP_UNRESOLVED]
    if top:
        out += [f"{len(groups)} distinct strings, {sum(groups.values())} references.", ""]
        out += _table(["string (casefolded)", "count"], [[s, str(n)] for s, n in top])
    else:
        out.append("none")

    out += ["", "## 4. Unresolved reasons per kind", ""]
    reasons = Counter((r.ref.kind, r.reason) for r in rows if r.status is CitationStatus.UNRESOLVED)
    out += (
        _table(
            ["kind", "reason", "count"],
            [[k, why, str(n)] for (k, why), n in sorted(reasons.items(), key=_reason_key)],
        )
        if reasons
        else ["none"]
    )

    out += ["", "## 5. verified_invalid", ""]
    invalid = [r for r in rows if r.status is CitationStatus.VERIFIED_INVALID]
    out += (
        _table(
            ["letter_id", "raw", "reason"],
            [[r.letter_id, r.ref.raw, r.reason] for r in invalid],
        )
        if invalid
        else ["none"]
    )

    out += ["", "## 6. ICH ambiguous codes", ""]
    amb: dict[tuple[str, ...], list[LetterReference]] = defaultdict(list)
    for r in rows:
        if r.ref.kind == "ich" and r.status is CitationStatus.AMBIGUOUS:
            amb[tuple(r.targets)].append(r)
    out += (
        _table(
            ["candidate revisions", "citing letters", "references"],
            [
                [", ".join(t), str(len({r.letter_id for r in rs})), str(len(rs))]
                for t, rs in sorted(amb.items())
            ],
        )
        if amb
        else ["none"]
    )

    out += [
        "",
        "## 7. Retrieval corpus seed",
        "",
        f"Resolved FDA guidance and ICH targets cited by at least {SEED_MIN_LETTERS} letters, "
        "plus every cited CFR section.",
        "",
    ]
    for k, label, floor in (
        ("fda_guidance", "FDA guidance", SEED_MIN_LETTERS),
        ("ich", "ICH", SEED_MIN_LETTERS),
        ("cfr", "CFR", 1),
    ):
        seed = [x for x in _ranked(stats[k]) if x[1] >= floor]
        out += [f"### {label} ({len(seed)})", ""]
        out += (
            _table(
                ["id", "title", "citing letters"],
                [[t, titles[k].get(t, ""), str(n)] for t, n, _ in seed],
            )
            if seed
            else ["none"]
        )
        out.append("")
    return "\n".join(out).rstrip("\n") + "\n"


def _reason_key(item: tuple[tuple[str, str], int]) -> tuple[int, int, str]:
    (kind, why), n = item
    return (KINDS.index(kind), -n, why)


def build_inventory(
    catalog_dir: Path,
    manifest_dir: Path,
    interim_dir: Path,
    report_path: Path,
    export: str,
) -> InventoryResult:
    manifest_path, meta_path = inventory_paths(manifest_dir, export)
    catalogs = load_catalogs(manifest_dir, catalog_dir)
    rows, letters = build_rows(manifest_dir, interim_dir, export, catalogs)
    meta = _input_meta(manifest_dir, export, rows, catalogs)
    if meta_path.is_file():
        previous = ReferencesMeta.model_validate_json(meta_path.read_text("utf-8"))
        inputs = ReferencesMeta.model_fields.keys() - {"letter_count", "record_count"}
        changed = sorted(
            f for f in inputs - {"manifest_sha256"} if getattr(previous, f) != getattr(meta, f)
        )
        if changed:
            raise SnapshotError(
                f"input catalogs or extraction changed for frozen {meta_path.name} ({changed}); "
                f"nothing was written. Re-freeze deliberately by deleting {meta_path.name}"
            )
        guard_frozen(previous.manifest_sha256, meta.manifest_sha256, meta_path, "references")
    cfr_headings = load_cfr_headings(manifest_dir, export)
    report = render_report(rows, letters, catalogs, cfr_headings)
    write_snapshot(manifest_path, to_jsonl(rows), meta_path, meta)
    atomic_write_text(report_path, report)
    return InventoryResult(meta, rows, report)
