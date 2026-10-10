"""Gold freeze: validate annotator files and the adjudicated set, then write the frozen gold.

Refuses (nothing written) unless: every file passes the GoldLetter schema and each letter's
``text_sha256`` equals the canonical letter's; the adjudicated file holds only test-split letters
(no dev letter, no letter outside the split); every double-listed letter in it is adjudicated
(it has rows in the adjudication log, or A1 and A2 submitted identical labels, so there was
nothing to decide); and the adjudication log parses with the codebook header. It never tags; the
caller runs the printed ``git tag``.
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from crl_bench.annotation.split import load_split
from crl_bench.annotation.tasks import load_canonical
from crl_bench.hashing import sha256_file
from crl_bench.io import atomic_write_bytes, atomic_write_text
from crl_bench.schemas import GoldLetter

LOG_HEADER = [
    "item_id",
    "field",
    "A1_label",
    "A2_label",
    "final_label",
    "reason",
    "codebook_rule",
    "codebook_version",
    "decided_by",
]
_VERSION = re.compile(r"^v\d+(\.\d+)*$")
_CODEBOOK_VERSION = re.compile(r"^Codebook v(\d+(?:\.\d+)*)\.", re.MULTILINE)


class FreezeError(ValueError):
    pass


def _load_gold(path: Path, label: str, alias: str | None) -> list[GoldLetter]:
    if not path.is_file():
        raise FreezeError(f"{label}: {path} does not exist")
    out: list[GoldLetter] = []
    for n, line in enumerate(path.read_text("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            out.append(GoldLetter.model_validate_json(line))
        except ValidationError as exc:
            raise FreezeError(
                f"{label} {path.name} line {n}: not a valid GoldLetter: {exc}"
            ) from exc
    ids = [g.letter_id for g in out]
    dup = sorted(i for i, c in Counter(ids).items() if c > 1)
    if dup:
        raise FreezeError(f"{label}: duplicate letters {dup}")
    wrong = sorted(g.letter_id for g in out if alias is not None and g.annotator != alias)
    if wrong:
        raise FreezeError(f"{label}: letters not annotated by {alias}: {wrong}")
    return out


def read_adjudication_log(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FreezeError(f"adjudication log {path} does not exist")
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if header != LOG_HEADER:
            raise FreezeError(
                f"adjudication log {path}: header must be {','.join(LOG_HEADER)}; got {header}"
            )
        rows: list[dict[str, str]] = []
        for n, row in enumerate(reader, start=2):
            if not row:
                continue
            if len(row) != len(LOG_HEADER):
                raise FreezeError(
                    f"adjudication log {path} line {n}: {len(row)} fields, "
                    f"expected {len(LOG_HEADER)}"
                )
            rows.append(dict(zip(LOG_HEADER, row, strict=True)))
    return rows


def codebook_version(path: Path) -> str:
    m = _CODEBOOK_VERSION.search(path.read_text("utf-8"))
    if m is None:
        raise FreezeError(f"no 'Codebook vX.Y.' line in {path}")
    return m.group(1)


def _same_labels(a: GoldLetter, b: GoldLetter) -> bool:
    return a.deficiencies == b.deficiencies and a.abstain_note == b.abstain_note


def _check_canonical(golds: list[GoldLetter], label: str, canon_sha: dict[str, str]) -> None:
    for g in golds:
        if g.letter_id not in canon_sha:
            raise FreezeError(f"{label}: letter {g.letter_id} has no canonical text")
        if g.text_sha256 != canon_sha[g.letter_id]:
            raise FreezeError(
                f"{label}: letter {g.letter_id} text_sha256 {g.text_sha256} != canonical "
                f"{canon_sha[g.letter_id]}"
            )


def _category_counts(golds: list[GoldLetter]) -> dict[str, int]:
    c = Counter(d.primary_category.value for g in golds for d in g.deficiencies)
    return dict(sorted(c.items()))


def freeze(
    *,
    a1: Path,
    a2: Path | None,
    adjudicated: Path,
    version: str,
    out_dir: Path,
    manifest_dir: Path,
    interim_dir: Path,
    export: str,
    adjudication_log: Path,
    codebook: Path,
) -> dict[str, Any]:
    if not _VERSION.match(version):
        raise FreezeError(f"--version must look like v1 or v1.1, got {version!r}")
    gold_path = out_dir / f"gold-{version}.jsonl"
    meta_path = out_dir / f"gold-{version}.meta.json"
    pre_dir = out_dir / "pre-adjudication" / version
    existing = [p for p in (gold_path, meta_path, pre_dir) if p.exists()]
    if existing:
        raise FreezeError(f"version {version} is already frozen ({existing[0]} exists); refusing")

    split = load_split(manifest_dir, export)
    dev, test = set(split["letter_ids"]["dev"]), set(split["letter_ids"]["test"])
    double = set(split["double_annotate"])

    g1 = _load_gold(a1, "A1", "A1")
    g2 = _load_gold(a2, "A2", "A2") if a2 is not None else []
    gadj = _load_gold(adjudicated, "adjudicated", None)
    needed = {g.letter_id for g in (*g1, *g2, *gadj)}
    canonical = load_canonical(manifest_dir, interim_dir, export, needed)
    canon_sha = {i: c.letter.text_sha256 for i, c in canonical.items()}
    for golds, label in ((g1, "A1"), (g2, "A2"), (gadj, "adjudicated")):
        _check_canonical(golds, label, canon_sha)

    in_dev = sorted(g.letter_id for g in gadj if g.letter_id in dev)
    if in_dev:
        raise FreezeError(f"dev letters must not be in the test gold: {in_dev}")
    outside = sorted(g.letter_id for g in gadj if g.letter_id not in test)
    if outside:
        raise FreezeError(f"adjudicated letters not in the test split: {outside}")

    log = read_adjudication_log(adjudication_log)
    logged = {r["item_id"].split("#", 1)[0] for r in log}
    by1, by2 = {g.letter_id: g for g in g1}, {g.letter_id: g for g in g2}
    via_log = agreed = single = 0
    unadjudicated: list[str] = []
    for g in gadj:
        i = g.letter_id
        if i not in double:
            single += 1
        elif i in logged:
            via_log += 1
        elif i in by1 and i in by2 and _same_labels(by1[i], by2[i]):
            agreed += 1
        else:
            unadjudicated.append(i)
    if unadjudicated:
        raise FreezeError(
            "double-annotated test letters with no adjudication (not in the adjudication log, "
            f"and A1 and A2 do not agree exactly or one is missing): {sorted(unadjudicated)}"
        )

    present = {g.letter_id for g in gadj}
    meta: dict[str, Any] = {
        "version": version,
        "export": export,
        "codebook_version": codebook_version(codebook),
        "annotator_aliases": sorted({g.annotator for g in (*g1, *g2)}),
        "inputs_sha256": {
            "a1": sha256_file(a1),
            **({"a2": sha256_file(a2)} if a2 is not None else {}),
            "adjudicated": sha256_file(adjudicated),
            "adjudication_log": sha256_file(adjudication_log),
            "split_manifest": sha256_file(manifest_dir / f"split-{export}.json"),
            "codebook": sha256_file(codebook),
        },
        "counts": {
            "gold_letters": len(gadj),
            "by_split": {"test": len(gadj), "dev": 0},
            "a1_letters_by_split": {
                "dev": sum(g.letter_id in dev for g in g1),
                "test": sum(g.letter_id in test for g in g1),
            },
            "a2_letters": len(g2),
            "test_letters_in_split": len(test),
            "test_letters_missing_from_gold": len(test - present),
            "deficiencies": sum(len(g.deficiencies) for g in gadj),
            "deficiencies_by_primary_category": _category_counts(gadj),
        },
        "adjudication": {
            "single_annotated": single,
            "double_via_adjudication_log": via_log,
            "double_agreed_without_log": agreed,
            "log_rows": len(log),
            "log_rows_by_decided_by": dict(sorted(Counter(r["decided_by"] for r in log).items())),
        },
    }
    atomic_write_bytes(pre_dir / "A1.jsonl", a1.read_bytes())
    if a2 is not None:
        atomic_write_bytes(pre_dir / "A2.jsonl", a2.read_bytes())
    atomic_write_bytes(gold_path, adjudicated.read_bytes())
    atomic_write_text(meta_path, json.dumps(meta, indent=1, sort_keys=True) + "\n")
    return meta
