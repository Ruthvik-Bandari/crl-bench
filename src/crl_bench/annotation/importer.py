"""Import a Label Studio JSON export into typed, validated gold letters.

Everything here checks a human's annotations against the codebook (protocols/annotation.md) and the
canonical letter text. Nothing is inferred or auto-filled: an annotation that breaks a rule is
rejected with an error naming the letter, the region and the rule. Annotators are reduced to an
alias (A1 or A2); Label Studio user ids, emails and timestamps are dropped.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date
from difflib import SequenceMatcher
from itertools import pairwise
from typing import Any, cast

from pydantic import ValidationError

from crl_bench.annotation.presegment import furniture_spans
from crl_bench.annotation.tasks import (
    ABSTAIN,
    NOTE,
    PRIMARY,
    REFERENCES,
    SECONDARY,
    UNREADABLE,
    CanonicalLetter,
)
from crl_bench.schemas import (
    AnnotatorAlias,
    Category,
    CharSpan,
    CitationStatus,
    GoldDeficiency,
    GoldFdaRequest,
    GoldLetter,
    GoldReference,
    ReferenceOrigin,
    ReferenceSource,
    ResolvedReference,
)

Resolver = Callable[[str, date | None], ResolvedReference]

EDIT_RATIO = 0.85  # a reference this similar to a prediction (not equal) is an edit of it
_REF_LINE = re.compile(r"^(?P<text>.*\S)\s*\|\s*(?P<source>named_in_letter|annotator_chosen)$")


class AnnotationImportError(ValueError):
    """An annotation breaks a codebook rule or does not match the canonical letter."""


@dataclass
class _Region:
    rid: str
    label: str
    start: int
    end: int
    quote: str
    fields: dict[str, dict[str, Any]]


def _fail(letter: str, region: str, rule: str, detail: str) -> AnnotationImportError:
    where = f"region {region}" if region else "letter"
    return AnnotationImportError(f"letter {letter}, {where}: codebook rule [{rule}]: {detail}")


def _norm(s: str) -> str:
    return " ".join(s.split()).casefold().strip(" .;,")


def reference_origin(text: str, predicted: list[str]) -> ReferenceOrigin:
    """Compare a final reference with the predictions shown for its region.

    Exactly equal to one: ``prediction_accepted``. Equal after whitespace/case/punctuation
    normalization, or at least ``EDIT_RATIO`` similar: ``prediction_edited``. Otherwise (or with
    no prediction): ``annotator_added``.
    """
    if text in predicted:
        return "prediction_accepted"
    n = _norm(text)
    for p in predicted:
        if n == _norm(p) or SequenceMatcher(None, n, _norm(p)).ratio() >= EDIT_RATIO:
            return "prediction_edited"
    return "annotator_added"


def _lines(item: dict[str, Any] | None) -> list[str]:
    if not item:
        return []
    raw = item.get("value", {}).get("text", [])
    parts = [raw] if isinstance(raw, str) else list(raw)
    return [ln.strip() for p in parts for ln in str(p).splitlines() if ln.strip()]


def _regions(results: list[dict[str, Any]], letter: str) -> tuple[dict[str, _Region], list[Any]]:
    """Group per-region result items by region id; also return the relation items."""
    regions: dict[str, _Region] = {}
    relations = [r for r in results if r.get("type") == "relation"]
    for r in results:
        if r.get("type") == "labels":
            v = r["value"]
            labels = v.get("labels", [])
            if len(labels) != 1 or labels[0] not in ("DEFICIENCY", "FDA_REQUEST"):
                raise _fail(
                    letter,
                    str(r.get("id")),
                    "labels",
                    f"span label must be one of DEFICIENCY, FDA_REQUEST, got {labels}",
                )
            regions[str(r["id"])] = _Region(
                str(r["id"]), labels[0], int(v["start"]), int(v["end"]), v.get("text", ""), {}
            )
    for r in results:
        if (
            r.get("type") in ("labels", "relation")
            or "id" not in r
            or "start" not in r.get("value", {})
        ):
            continue
        rid = str(r["id"])
        if rid not in regions:
            raise _fail(letter, rid, "span", f"field {r.get('from_name')!r} has no labeled span")
        regions[rid].fields[str(r.get("from_name"))] = r
    return regions, relations


def _check_span(reg: _Region, text: str, letter: str, furniture: list[tuple[int, int]]) -> None:
    name = f"{reg.label} {reg.rid} [{reg.start}:{reg.end}]"
    if not 0 <= reg.start < reg.end <= len(text):
        raise _fail(letter, name, "exact span", f"offsets outside the letter (length {len(text)})")
    if text[reg.start : reg.end] != reg.quote:
        raise _fail(
            letter,
            name,
            "exact span",
            "text[start:end] != the labeled quote; offsets or letter text changed "
            f"(letter has {text[reg.start : reg.end][:60]!r}, export has {reg.quote[:60]!r})",
        )
    body = text[reg.start : reg.end]
    first = reg.start + (len(body) - len(body.lstrip()))
    last = reg.end - 1 - (len(body) - len(body.rstrip()))
    for pos, edge in ((first, "starts"), (last, "ends")):
        if any(a <= pos < b for a, b in furniture):
            raise _fail(
                letter,
                name,
                "no page headers or footers",
                f"span {edge} on a page header/footer line ({text[pos : pos + 40]!r})",
            )


def _predicted_refs(
    task: dict[str, Any], ann: dict[str, Any]
) -> dict[str, tuple[CharSpan, list[str]]]:
    """Per prediction region id: its span and its reference texts (the part before ' | ')."""
    preds = cast("list[dict[str, Any]]", task.get("predictions") or [])
    parent = ann.get("parent_prediction")
    chosen = [p for p in preds if p.get("id") == parent] if parent is not None else []
    out: dict[str, tuple[CharSpan, list[str]]] = {}
    for p in chosen or preds:
        res = p.get("result", [])
        for r in res:
            if r.get("type") == "labels" and "DEFICIENCY" in r["value"].get("labels", []):
                key = f"{p.get('id')}:{r['id']}"
                out[key] = (CharSpan(start=r["value"]["start"], end=r["value"]["end"]), [])
        for r in res:
            key = f"{p.get('id')}:{r.get('id')}"
            if r.get("type") == "textarea" and r.get("from_name") == REFERENCES and key in out:
                for ln in _lines(r):
                    m = _REF_LINE.match(ln)
                    out[key][1].append(m["text"].strip() if m else ln)
    return out


def _matching_prediction(
    reg: _Region, predicted: dict[str, tuple[CharSpan, list[str]]]
) -> list[str]:
    best: tuple[float, list[str]] = (0.0, [])
    for span, refs in predicted.values():
        inter = min(reg.end, span.end) - max(reg.start, span.start)
        union = max(reg.end, span.end) - min(reg.start, span.start)
        if inter > 0 and inter / union > best[0]:
            best = (inter / union, refs)
    return best[1]


def _resolve(text: str, on: date | None, resolver: Resolver) -> tuple[CitationStatus, list[str]]:
    res = resolver(text, on)
    return res.status, list(res.targets)


def _deficiency(
    reg: _Region,
    letter: str,
    name: str,
    predicted_refs: list[str],
    on: date | None,
    resolver: Resolver,
) -> tuple[Category, Category | None, bool, list[GoldReference], str]:
    def cat(field: str, required: bool) -> Category | None:
        choices = reg.fields.get(field, {}).get("value", {}).get("choices", [])
        if not choices:
            if required:
                raise _fail(
                    letter,
                    name,
                    "primary_category is required",
                    "primary_category is missing (required even if UNREADABLE: give a best guess)",
                )
            return None
        if len(choices) != 1:
            raise _fail(letter, name, f"{field} is single-choice", f"got {choices}")
        try:
            return Category(choices[0])
        except ValueError as exc:
            raise _fail(
                letter, name, field, f"{choices[0]!r} is not one of the 11 categories"
            ) from exc

    primary = cat(PRIMARY, True)
    secondary = cat(SECONDARY, False)
    if primary is None:  # unreachable: cat() raises when a required field is missing
        raise _fail(letter, name, "primary_category is required", "missing")
    if secondary == primary:
        raise _fail(
            letter,
            name,
            "secondary_category differs from primary",
            f"both are {primary.value!r}; leave the secondary empty",
        )
    unread_choices = reg.fields.get(UNREADABLE, {}).get("value", {}).get("choices", [])
    unreadable = "UNREADABLE" in unread_choices
    ref_lines = _lines(reg.fields.get(REFERENCES))
    if len(ref_lines) > 3:
        raise _fail(
            letter, name, "references: 0 to 3 entries", f"{len(ref_lines)} references given"
        )
    refs: list[GoldReference] = []
    for ln in ref_lines:
        m = _REF_LINE.match(ln)
        if m is None:
            raise _fail(
                letter,
                name,
                "references: text plus source",
                f"line {ln!r} must be '<text> | named_in_letter' or '<text> | annotator_chosen'",
            )
        text = m["text"].strip()
        status, targets = _resolve(text, on, resolver)
        refs.append(
            GoldReference(
                text=text,
                source=cast("ReferenceSource", m["source"]),
                origin=reference_origin(text, predicted_refs),
                status=status,
                targets=targets,
            )
        )
    note = "\n".join(_lines(reg.fields.get(NOTE)))
    return primary, secondary, unreadable, refs, note


def parse_task(
    task: dict[str, Any],
    canonical: Mapping[str, CanonicalLetter],
    alias: AnnotatorAlias,
    resolver: Resolver,
) -> GoldLetter | None:
    """One exported task to a ``GoldLetter``; None when the task has no submitted annotation."""
    data = task.get("data", {})
    letter = str(data.get("letter_id", ""))
    if letter not in canonical:
        raise _fail(letter or "?", "", "letter id", "task letter_id is not a canonical letter")
    canon = canonical[letter]
    text = canon.letter.text
    if data.get("text_sha256") != canon.letter.text_sha256:
        raise _fail(
            letter,
            "",
            "text integrity",
            f"task text_sha256 {data.get('text_sha256')} != canonical "
            f"{canon.letter.text_sha256}; the letter text changed since export",
        )
    anns = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
    if not anns:
        return None
    if len(anns) > 1:
        raise _fail(
            letter,
            "",
            "one annotation per annotator",
            f"{len(anns)} submitted annotations; export a single annotator's work",
        )
    ann = anns[0]
    results = ann.get("result", [])
    regions, relations = _regions(results, letter)
    furniture = furniture_spans(text)
    deficiencies = {i: r for i, r in regions.items() if r.label == "DEFICIENCY"}
    requests = {i: r for i, r in regions.items() if r.label == "FDA_REQUEST"}
    for reg in regions.values():
        _check_span(reg, text, letter, furniture)
    ordered = sorted(deficiencies.values(), key=lambda r: (r.start, r.end))
    for a, b in pairwise(ordered):
        if b.start < a.end:
            raise _fail(
                letter,
                f"DEFICIENCY {b.rid} [{b.start}:{b.end}]",
                "one item, one deficiency",
                f"overlaps DEFICIENCY {a.rid} [{a.start}:{a.end}]; never merge or split items",
            )
    # Links: FDA_REQUEST -> DEFICIENCY.
    parent_of: dict[str, str] = {}
    for rel in relations:
        f, t = str(rel.get("from_id")), str(rel.get("to_id"))
        if f in deficiencies and t in requests:
            raise _fail(
                letter,
                f"DEFICIENCY {f}",
                "relation FDA_REQUEST -> DEFICIENCY",
                f"relation points from the DEFICIENCY to FDA_REQUEST {t}; reverse it",
            )
        if f in requests and t in deficiencies:
            if f in parent_of:
                raise _fail(
                    letter,
                    f"FDA_REQUEST {f}",
                    "one ask, one deficiency",
                    "linked to more than one DEFICIENCY",
                )
            parent_of[f] = t
        else:
            raise _fail(
                letter,
                "",
                "relation FDA_REQUEST -> DEFICIENCY",
                f"relation {f} -> {t} does not join an FDA_REQUEST to a DEFICIENCY",
            )
    asks: dict[str, list[GoldFdaRequest]] = {i: [] for i in deficiencies}
    for rid, req in requests.items():
        name = f"FDA_REQUEST {rid} [{req.start}:{req.end}]"
        if rid not in parent_of:
            raise _fail(
                letter,
                name,
                "FDA_REQUEST linked to its DEFICIENCY",
                "no relation to a DEFICIENCY; link it",
            )
        d = deficiencies[parent_of[rid]]
        if req.start < d.start or req.end > d.end:
            raise _fail(
                letter,
                name,
                "FDA_REQUEST inside its DEFICIENCY",
                f"lies outside DEFICIENCY {d.rid} [{d.start}:{d.end}]",
            )
        asks[d.rid].append(
            GoldFdaRequest(span=CharSpan(start=req.start, end=req.end), quote=req.quote)
        )
    predicted = _predicted_refs(task, ann)
    golds: list[GoldDeficiency] = []
    for reg in ordered:
        name = f"DEFICIENCY {reg.rid} [{reg.start}:{reg.end}]"
        primary, secondary, unreadable, refs, note = _deficiency(
            reg, letter, name, _matching_prediction(reg, predicted), canon.letter_date, resolver
        )
        try:
            golds.append(
                GoldDeficiency(
                    span=CharSpan(start=reg.start, end=reg.end),
                    quote=reg.quote,
                    primary_category=primary,
                    secondary_category=secondary,
                    unreadable=unreadable,
                    references=refs,
                    fda_requests=sorted(asks[reg.rid], key=lambda a: a.span.start),
                    note=note,
                )
            )
        except ValidationError as exc:
            raise _fail(letter, name, "codebook section 2", str(exc)) from exc
    abstain = (
        " ".join(
            " ".join(
                _lines(next((r for r in results if r.get("from_name") == ABSTAIN), None))
            ).split()
        )
        or None
    )
    return GoldLetter(
        letter_id=letter,
        text_sha256=canon.letter.text_sha256,
        annotator=alias,
        deficiencies=golds,
        abstain_note=abstain,
    )


def import_export(
    export: list[dict[str, Any]],
    canonical: Mapping[str, CanonicalLetter],
    alias: AnnotatorAlias,
    resolver: Resolver,
) -> tuple[list[GoldLetter], int]:
    """All annotated tasks as gold letters, plus the number of tasks without an annotation."""
    out: list[GoldLetter] = []
    skipped = 0
    seen: set[str] = set()
    for task in export:
        gold = parse_task(task, canonical, alias, resolver)
        if gold is None:
            skipped += 1
            continue
        if gold.letter_id in seen:
            raise _fail(gold.letter_id, "", "one annotation per letter", "letter appears twice")
        seen.add(gold.letter_id)
        out.append(gold)
    return out, skipped
