"""Label Studio task export: canonical text plus *predictions* (suggestions), never annotations.

Each task carries ``data = {text, letter_id, text_sha256}`` and one prediction whose regions are the
rule-based pre-segmenter's DEFICIENCY proposals, with silver (letter-cited) references attached as
per-region text where a cited reference lies inside a proposed region. Predictions are tagged
``presegmenter-v1`` (regions only) or ``silver-refs-v1`` (regions with silver references), never a
model name. An annotator accepts, edits or deletes them; what they submit is theirs.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from crl_bench.annotation.presegment import Proposal, presegment
from crl_bench.io import atomic_write_text
from crl_bench.schemas import ExtractedLetter, LetterRecord, LetterReference

# Label Studio control names; must match annotation/labelstudio/config.xml (a test checks).
TO_NAME = "text"
LABELS = "label"
PRIMARY = "primary_category"
SECONDARY = "secondary_category"
UNREADABLE = "unreadable"
REFERENCES = "references"
NOTE = "note"
ABSTAIN = "ABSTAIN"
RELATION = "relation"

MODEL_PRESEGMENTER = "presegmenter-v1"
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


def load_canonical(
    manifest_dir: Path, interim_dir: Path, export: str, letter_ids: set[str] | None = None
) -> dict[str, CanonicalLetter]:
    """Canonical extracted letters (with manifest dates), optionally only ``letter_ids``."""
    dates: dict[str, date | None] = {}
    manifest = manifest_dir / f"openfda-crl-{export}.jsonl"
    for line in manifest.read_text("utf-8").splitlines():
        rec = LetterRecord.model_validate_json(line)
        dates[rec.letter_id] = rec.letter_date
    out: dict[str, CanonicalLetter] = {}
    with (interim_dir / "letters" / export / "extracted.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            row = ExtractedLetter.model_validate_json(line)
            if letter_ids is None or row.letter_id in letter_ids:
                out[row.letter_id] = CanonicalLetter(row, dates.get(row.letter_id))
    return out


def load_silver_refs(manifest_dir: Path, export: str) -> dict[str, list[LetterReference]]:
    out: dict[str, list[LetterReference]] = defaultdict(list)
    for line in (manifest_dir / f"references-{export}.jsonl").read_text("utf-8").splitlines():
        row = LetterReference.model_validate_json(line)
        out[row.letter_id].append(row)
    return out


def silver_text(ref: LetterReference) -> str:
    """A suggested reference string. Single resolved targets become canonical text; the rest stay
    as written (whitespace collapsed) for the annotator to edit into codebook form."""
    if ref.status.value == "resolved" and len(ref.targets) == 1:
        target = ref.targets[0]
        if ref.ref.kind == "ich":
            return f"ICH {target}"
        if ref.ref.kind in ("cfr", "statute"):
            return target
    return " ".join(ref.ref.raw.split())


def _region_refs(proposal: Proposal, refs: list[LetterReference]) -> list[str]:
    seen: list[str] = []
    for r in sorted(refs, key=lambda r: r.ref.span.start):
        inside = proposal.start <= r.ref.span.start and r.ref.span.end <= proposal.end
        text = silver_text(r)
        if inside and text not in seen:
            seen.append(text)
    return [f"{t}{REF_SEP}named_in_letter" for t in seen[:MAX_SILVER_REFS]]


def build_prediction(text: str, refs: list[LetterReference]) -> dict[str, Any] | None:
    """One Label Studio prediction for a letter, or None when the pre-segmenter proposes nothing."""
    proposals = presegment(text)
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
                "from_name": LABELS,
                "to_name": TO_NAME,
                "type": "labels",
                "value": {**value, "text": text[p.start : p.end], "labels": ["DEFICIENCY"]},
            }
        )
        lines = _region_refs(p, refs)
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


def build_task(letter: ExtractedLetter, refs: list[LetterReference]) -> dict[str, Any]:
    pred = build_prediction(letter.text, refs)
    return {
        "data": {
            "text": letter.text,
            "letter_id": letter.letter_id,
            "text_sha256": letter.text_sha256,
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
) -> int:
    """Write Label Studio tasks for ``letter_ids`` (in the order given) to ``out``."""
    if not letter_ids:
        raise TaskExportError("no letters given; pass --letters <id> ...")
    letters = load_canonical(manifest_dir, interim_dir, export, set(letter_ids))
    missing = [i for i in letter_ids if i not in letters]
    if missing:
        raise TaskExportError(f"no canonical text for letters {missing} in export {export}")
    silver = load_silver_refs(manifest_dir, export)
    tasks = [build_task(letters[i].letter, silver.get(i, [])) for i in letter_ids]
    atomic_write_text(out, json.dumps(tasks, ensure_ascii=False, indent=1) + "\n")
    return len(tasks)
