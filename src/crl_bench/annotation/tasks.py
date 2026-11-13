"""Label Studio task export: canonical text plus *predictions* (suggestions), never annotations.

Each task carries ``data = {text, letter_id, text_sha256}`` and one prediction whose regions are the
rule-based pre-segmenter's DEFICIENCY proposals, with silver (letter-cited) references attached as
per-region text where a cited reference lies inside a proposed region. Predictions are tagged
``presegmenter-v2`` (regions only) or ``silver-refs-v1`` (regions with silver references), never a
model name. An annotator accepts, edits or deletes them; what they submit is theirs.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from crl_bench.annotation.presegment import Proposal, presegment
from crl_bench.catalogs.fda_guidance import load_guidance_records
from crl_bench.hashing import sha256_text
from crl_bench.io import atomic_write_text
from crl_bench.schemas import ExtractedLetter, ExtractionQuality, LetterRecord, LetterReference

# Label Studio control names; must match annotation/labelstudio/config.xml (a test checks).
TO_NAME = "text"
DEFICIENCY_LABELS = "deficiency"
REQUEST_LABELS = "fda_request"
PRIMARY = "primary_category"
SECONDARY = "secondary_category"
UNREADABLE = "unreadable"
REFERENCES = "references"
NOTE = "note"
ABSTAIN = "ABSTAIN"


def abstain_problem(note: str) -> str | None:
    """Why an abstain note is invalid (codebook: ``ABSTAIN:`` plus one sentence), else None."""
    if not note.startswith("ABSTAIN:"):
        return 'the note must start with "ABSTAIN:"'
    if not note.removeprefix("ABSTAIN:").strip():
        return '"ABSTAIN:" needs one sentence giving the reason'
    return None


RELATION = "relation"

PRESEGMENT_VERSION = "presegmenter-v2"  # bump when presegment.py changes what it proposes
MODEL_PRESEGMENTER = PRESEGMENT_VERSION
MODE_NUMBERED = "numbered"
MODE_HEADINGS = "numbered+headings"
MODEL_SILVER_REFS = "silver-refs-v1"
MAX_SILVER_REFS = 3
REF_SEP = " | "
DEFAULT_OUT = Path("annotation/tasks/tasks.json")


class TaskExportError(ValueError):
    pass


@dataclass(frozen=True)
class CanonicalLetter:
    letter: ExtractedLetter
    letter_date: date | None


def committed_text_hashes(manifest_dir: Path, export: str) -> dict[str, str]:
    """letter_id -> canonical text sha256, from the committed (text-free) extraction manifest."""
    path = manifest_dir / f"extraction-{export}.jsonl"
    return {
        q.letter_id: q.text_sha256
        for q in (
            ExtractionQuality.model_validate_json(x)
            for x in path.read_text("utf-8").splitlines()
            if x
        )
    }


def load_canonical(
    manifest_dir: Path, interim_dir: Path, export: str, letter_ids: set[str] | None = None
) -> dict[str, CanonicalLetter]:
    """Canonical extracted letters (with manifest dates), optionally only ``letter_ids``.

    The canonical text is anchored to the committed extraction manifest: each row's text must hash
    to the manifest's ``text_sha256`` (and to its own recorded hash). It is NOT compared to
    ``LetterRecord.text_sha256`` in the letters manifest: that hashes the RAW openFDA text, a
    different string by design (the canonical text is PDF-derived and normalized, D-013).
    """
    dates: dict[str, date | None] = {}
    manifest = manifest_dir / f"openfda-crl-{export}.jsonl"
    for line in manifest.read_text("utf-8").splitlines():
        rec = LetterRecord.model_validate_json(line)
        dates[rec.letter_id] = rec.letter_date
    committed = committed_text_hashes(manifest_dir, export)
    out: dict[str, CanonicalLetter] = {}
    with (interim_dir / "letters" / export / "extracted.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            row = ExtractedLetter.model_validate_json(line)
            if letter_ids is None or row.letter_id in letter_ids:
                actual = sha256_text(row.text)
                expected = committed.get(row.letter_id)
                if actual != row.text_sha256 or actual != expected:
                    raise TaskExportError(
                        f"letter {row.letter_id}: canonical text hashes to {actual}, but the "
                        f"extracted row says {row.text_sha256} and the committed extraction "
                        f"manifest says {expected}; re-run `crl-bench extract letters`"
                    )
                out[row.letter_id] = CanonicalLetter(row, dates.get(row.letter_id))
    return out


def load_silver_refs(manifest_dir: Path, export: str) -> dict[str, list[LetterReference]]:
    out: dict[str, list[LetterReference]] = defaultdict(list)
    for line in (manifest_dir / f"references-{export}.jsonl").read_text("utf-8").splitlines():
        row = LetterReference.model_validate_json(line)
        out[row.letter_id].append(row)
    return out


def load_guidance_titles(manifest_dir: Path) -> dict[str, str]:
    """Guidance id -> exact catalog title (what a resolver-parseable suggestion must say)."""
    return {r.guidance_id: r.title for r in load_guidance_records(manifest_dir)}


_ACTS = {
    "FD&C Act": "Federal Food, Drug, and Cosmetic Act",
    "PHS Act": "Public Health Service Act",
}


def silver_text(ref: LetterReference, titles: Mapping[str, str]) -> str:
    """A suggested reference string the resolver parses back to the same single target.

    Single resolved targets are written in canonical form (CFR section, ``ICH <code>``, "section X
    of the <Act>", exact catalog title). Anything else stays as written (whitespace collapsed)
    for the annotator to edit into codebook form.
    """
    if ref.status.value == "resolved" and len(ref.targets) == 1:
        target = ref.targets[0]
        kind = ref.ref.kind
        if kind == "ich":
            return f"ICH {target}"
        if kind == "cfr":
            return target
        if kind == "statute":
            for short, full in _ACTS.items():
                if target.startswith(short + " "):
                    return f"section {target[len(short) + 1 :]} of the {full}"
        if kind == "fda_guidance" and target in titles:
            return titles[target]
    return " ".join(ref.ref.raw.split())


def _region_refs(
    proposal: Proposal, refs: list[LetterReference], titles: Mapping[str, str]
) -> list[str]:
    seen: list[str] = []
    for r in sorted(refs, key=lambda r: r.ref.span.start):
        inside = proposal.start <= r.ref.span.start and r.ref.span.end <= proposal.end
        text = silver_text(r, titles)
        if inside and text not in seen:
            seen.append(text)
    return [f"{t}{REF_SEP}named_in_letter" for t in seen[:MAX_SILVER_REFS]]


def build_prediction(
    text: str,
    refs: list[LetterReference],
    titles: Mapping[str, str],
    *,
    headings: bool = False,
) -> dict[str, Any] | None:
    """One Label Studio prediction for a letter, or None when the pre-segmenter proposes nothing.

    The import rebuilds this exact prediction from the canonical text and the references manifest
    to decide each reference's origin; it never trusts the export's ``predictions`` field.
    """
    proposals = presegment(text, headings=headings)
    if not proposals:
        return None
    result: list[dict[str, Any]] = []
    any_refs = False
    for i, p in enumerate(proposals, start=1):
        rid = f"pre-{i}"
        value = {"start": p.start, "end": p.end}
        result.append(
            {
                "id": rid,
                "from_name": DEFICIENCY_LABELS,
                "to_name": TO_NAME,
                "type": "labels",
                "value": {**value, "text": text[p.start : p.end], "labels": ["DEFICIENCY"]},
            }
        )
        lines = _region_refs(p, refs, titles)
        if lines:
            any_refs = True
            result.append(
                {
                    "id": rid,
                    "from_name": REFERENCES,
                    "to_name": TO_NAME,
                    "type": "textarea",
                    "value": {**value, "text": lines},
                }
            )
    return {
        "model_version": MODEL_SILVER_REFS if any_refs else MODEL_PRESEGMENTER,
        "result": result,
    }


def build_task(
    letter: ExtractedLetter,
    refs: list[LetterReference],
    titles: Mapping[str, str],
    *,
    headings: bool = False,
) -> dict[str, Any]:
    pred = build_prediction(letter.text, refs, titles, headings=headings)
    return {
        "data": {
            "text": letter.text,
            "letter_id": letter.letter_id,
            "text_sha256": letter.text_sha256,
            # The import rebuilds the origin baseline with exactly this mode and version.
            "presegment_mode": MODE_HEADINGS if headings else MODE_NUMBERED,
            "presegment_version": PRESEGMENT_VERSION,
        },
        "predictions": [pred] if pred else [],
    }


def export_tasks(
    letter_ids: list[str],
    out: Path,
    *,
    manifest_dir: Path,
    interim_dir: Path,
    export: str,
    headings: bool = False,
) -> int:
    """Write Label Studio tasks for ``letter_ids`` (in the order given) to ``out``."""
    if not letter_ids:
        raise TaskExportError("no letters given; pass --letters <id> ...")
    letters = load_canonical(manifest_dir, interim_dir, export, set(letter_ids))
    missing = [i for i in letter_ids if i not in letters]
    if missing:
        raise TaskExportError(f"no canonical text for letters {missing} in export {export}")
    silver = load_silver_refs(manifest_dir, export)
    titles = load_guidance_titles(manifest_dir)
    tasks = [
        build_task(letters[i].letter, silver.get(i, []), titles, headings=headings)
        for i in letter_ids
    ]
    atomic_write_text(out, json.dumps(tasks, ensure_ascii=False, indent=1) + "\n")
    return len(tasks)
