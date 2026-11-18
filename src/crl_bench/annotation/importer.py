"""Import a Label Studio JSON export into typed, validated gold letters.

Everything here checks a human's annotations against the codebook (protocols/annotation.md) and the
canonical letter text. Nothing is inferred or auto-filled: an annotation that breaks a rule is
rejected with an error naming the letter, the region and the rule. Annotators are reduced to an
alias (A1 or A2); Label Studio user ids, emails and timestamps are dropped.

Reference ``origin`` is computed against a baseline rebuilt here from our own artifacts (the
canonical text and the references manifest, via ``build_prediction``), never from the export's
``predictions`` field.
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

from crl_bench.annotation.assist import is_assisted
from crl_bench.annotation.presegment import furniture_edge, furniture_spans
from crl_bench.annotation.tasks import (
    ABSTAIN,
    DEFICIENCY_LABELS,
    MODE_HEADINGS,
    MODE_NUMBERED,
    NOTE,
    PRESEGMENT_VERSION,
    PRIMARY,
    REFERENCES,
    REQUEST_LABELS,
    SECONDARY,
    UNREADABLE,
    CanonicalLetter,
    abstain_problem,
    build_prediction,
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
    LetterReference,
    ReferenceOrigin,
    ReferenceSource,
    ResolvedReference,
)

Resolver = Callable[[str, date | None], ResolvedReference]

EDIT_RATIO = 0.85  # an unresolved prediction this similar to a final reference was edited
_REF_LINE = re.compile(r"^(?P<text>.*\S)\s*\|\s*(?P<source>named_in_letter|annotator_chosen)$")
_PER_REGION = (PRIMARY, SECONDARY, UNREADABLE, REFERENCES, NOTE)
_LABEL_OF = {DEFICIENCY_LABELS: "DEFICIENCY", REQUEST_LABELS: "FDA_REQUEST"}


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


@dataclass(frozen=True)
class _Pred:
    text: str
    status: CitationStatus
    targets: frozenset[str]


def _fail(letter: str, region: str, rule: str, detail: str) -> AnnotationImportError:
    where = f"region {region}" if region else "letter"
    return AnnotationImportError(f"letter {letter}, {where}: codebook rule [{rule}]: {detail}")


def _norm(s: str) -> str:
    return " ".join(s.split()).casefold()


# D-022: the pilot round stays unassisted (D-023 item 4).
PILOT_LETTERS = frozenset(
    {
        "crl-bla761427-20251212",
        "crl-bla761451-20251010",
        "crl-nda210605-20180517",
        "crl-nda214581-20210212",
        "crl-nda215029-20240711",
    }
)


def assign_origins(
    finals: list[tuple[str, frozenset[str]]], preds: list[_Pred]
) -> tuple[list[ReferenceOrigin], list[str]]:
    """Origin of each final reference (text, resolved targets) against the shown predictions.

    accepted: equal to a prediction after whitespace and case normalization.
    edited: the same non-empty target set as a prediction; or the prediction was ambiguous and the
    final targets are a subset of its candidates; or the prediction was unresolved and the texts
    are at least ``EDIT_RATIO`` similar.
    added: anything else. Each prediction matches at most one final reference; predictions left
    over are returned as rejected.
    """
    used: set[int] = set()
    origins: list[ReferenceOrigin | None] = [None] * len(finals)
    for i, (text, _) in enumerate(finals):
        for j, p in enumerate(preds):
            if j not in used and _norm(text) == _norm(p.text):
                used.add(j)
                origins[i] = "prediction_accepted"
                break
    for i, (text, targets) in enumerate(finals):
        if origins[i] is not None:
            continue
        for j, p in enumerate(preds):
            if j in used:
                continue
            same = bool(targets) and targets == p.targets
            inside = p.status is CitationStatus.AMBIGUOUS and bool(targets) and targets <= p.targets
            close = (
                p.status is CitationStatus.UNRESOLVED
                and SequenceMatcher(None, _norm(text), _norm(p.text)).ratio() >= EDIT_RATIO
            )
            if same or inside or close:
                used.add(j)
                origins[i] = "prediction_edited"
                break
    done: list[ReferenceOrigin] = [o or "annotator_added" for o in origins]
    return done, [p.text for j, p in enumerate(preds) if j not in used]


def _lines(item: dict[str, Any] | None) -> list[str]:
    if not item:
        return []
    raw = item.get("value", {}).get("text", [])
    parts = [raw] if isinstance(raw, str) else list(raw)
    return [ln.strip() for p in parts for ln in str(p).splitlines() if ln.strip()]


def _regions(
    results: list[dict[str, Any]], letter: str
) -> tuple[dict[str, _Region], list[dict[str, Any]], dict[str, Any] | None]:
    """Group result items: spans by region id, per-region fields attached by id, relations,
    and the letter-level ABSTAIN item."""
    regions: dict[str, _Region] = {}
    relations: list[dict[str, Any]] = []
    abstain: dict[str, Any] | None = None
    for r in results:
        if r.get("type") == "relation":
            relations.append(r)
        elif r.get("from_name") == ABSTAIN:
            abstain = r
        elif r.get("type") == "labels":
            rid, name = str(r["id"]), str(r.get("from_name"))
            v = r["value"]
            if name not in _LABEL_OF or v.get("labels") != [_LABEL_OF[name]]:
                raise _fail(
                    letter,
                    rid,
                    "labels",
                    f"control {name!r} must label exactly {_LABEL_OF.get(name)!r}, "
                    f"got {v.get('labels')}",
                )
            if rid in regions:
                raise _fail(letter, rid, "labels", "region id appears twice")
            regions[rid] = _Region(
                rid, _LABEL_OF[name], int(v["start"]), int(v["end"]), v.get("text", ""), {}
            )
    for r in results:
        if r.get("type") in ("labels", "relation") or r.get("from_name") == ABSTAIN:
            continue
        name = str(r.get("from_name"))
        if name not in _PER_REGION:
            raise _fail(letter, "", "controls", f"unknown control {name!r} in the export")
        rid = str(r.get("id"))
        if rid not in regions:
            raise _fail(letter, rid, "span", f"field {name!r} refers to an unknown region id")
        regions[rid].fields[name] = r
    return regions, relations, abstain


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
            f"(letter has {text[reg.start : reg.end][:60]!r}, export has {reg.quote[:60]!r}). "
            'If the quote is empty, the Text tag lacks saveTextResult="yes"',
        )
    hit = furniture_edge(text, reg.start, reg.end, furniture)
    if hit is not None:
        edge, pos = hit
        raise _fail(
            letter,
            name,
            "no page headers or footers",
            f"span {edge} on a page header/footer line ({text[pos : pos + 40]!r})",
        )


def _baseline(
    task: dict[str, Any],
    ann: dict[str, Any],
    canon: CanonicalLetter,
    silver: Mapping[str, list[LetterReference]],
    titles: Mapping[str, str],
    resolver: Resolver,
) -> list[tuple[CharSpan, list[_Pred]]]:
    """The predictions the annotator was shown, rebuilt from our artifacts.

    Empty when the export shows no prediction was attached to the task. Fails loudly when it was
    but the rebuild finds none (the references manifest or the pre-segmenter changed). For an
    assisted task (D-023) the predictions shown were Claude's, so there is no rule-based baseline
    (empty); a reference A1 took from Claude is ``annotator_added`` here and is reported as
    accepted by `assist-stats`."""
    letter = canon.letter.letter_id
    data = task["data"]
    mode, version = data.get("presegment_mode"), data.get("presegment_version")
    if mode not in (MODE_NUMBERED, MODE_HEADINGS) or version is None:
        raise _fail(
            letter,
            "",
            "origin baseline",
            "task data lacks presegment_mode/presegment_version, so the suggestions the annotator "
            "saw cannot be rebuilt; re-export the tasks with `annotate export-tasks`",
        )
    if version != PRESEGMENT_VERSION:
        raise _fail(
            letter,
            "",
            "origin baseline",
            f"tasks were made with pre-segmenter {version}, this code is {PRESEGMENT_VERSION}; "
            "check out the version that exported them",
        )
    if is_assisted(task):
        # D-023: the predictions shown were Claude's, not the rules'. No rule-based baseline
        # applies, so every reference is ``annotator_added``; `assist-stats` measures acceptance
        # against Claude's suggestions.
        return []
    shown = bool(task.get("predictions")) or ann.get("parent_prediction") is not None
    if not shown:
        return []
    pred = build_prediction(
        canon.letter.text, silver.get(letter, []), titles, headings=mode == MODE_HEADINGS
    )
    if pred is None:
        raise _fail(
            letter,
            "",
            "origin baseline",
            "the export carries predictions but none can be rebuilt from the canonical text and "
            "the references manifest; the pre-segmenter or manifest changed since export",
        )
    out: list[tuple[CharSpan, list[_Pred]]] = []
    result = pred["result"]
    for r in result:
        if r["type"] == "labels":
            v = r["value"]
            texts = next(
                (_lines(t) for t in result if t["type"] == "textarea" and t["id"] == r["id"]),
                [],
            )
            preds = []
            for ln in texts:
                m = _REF_LINE.match(ln)
                text = m["text"].strip() if m else ln
                res = resolver(text, canon.letter_date)
                preds.append(_Pred(text, res.status, frozenset(res.targets)))
            out.append((CharSpan(start=v["start"], end=v["end"]), preds))
    return out


def _matching(reg: _Region, baseline: list[tuple[CharSpan, list[_Pred]]]) -> list[_Pred]:
    best: tuple[float, list[_Pred]] = (0.0, [])
    for span, preds in baseline:
        inter = min(reg.end, span.end) - max(reg.start, span.start)
        union = max(reg.end, span.end) - min(reg.start, span.start)
        if inter > 0 and inter / union > best[0]:
            best = (inter / union, preds)
    return best[1]


def _category(reg: _Region, letter: str, name: str, field: str) -> Category | None:
    choices = reg.fields.get(field, {}).get("value", {}).get("choices", [])
    if not choices:
        return None
    if len(choices) != 1:
        raise _fail(letter, name, f"{field} is single-choice", f"got {choices}")
    try:
        return Category(choices[0])
    except ValueError as exc:
        raise _fail(letter, name, field, f"{choices[0]!r} is not one of the 11 categories") from exc


def _deficiency(
    reg: _Region,
    letter: str,
    asks: list[GoldFdaRequest],
    baseline: list[_Pred],
    on: date | None,
    resolver: Resolver,
) -> GoldDeficiency:
    name = f"DEFICIENCY {reg.rid} [{reg.start}:{reg.end}]"
    primary = _category(reg, letter, name, PRIMARY)
    if primary is None:
        raise _fail(
            letter,
            name,
            "primary_category is required",
            "primary_category is missing (required even if UNREADABLE: give a best guess)",
        )
    secondary = _category(reg, letter, name, SECONDARY)
    if secondary == primary:
        raise _fail(
            letter,
            name,
            "secondary_category differs from primary",
            f"both are {primary.value!r}; leave the secondary empty",
        )
    unreadable = "UNREADABLE" in reg.fields.get(UNREADABLE, {}).get("value", {}).get("choices", [])
    ref_lines = _lines(reg.fields.get(REFERENCES))
    if len(ref_lines) > 3:
        raise _fail(
            letter, name, "references: 0 to 3 entries", f"{len(ref_lines)} references given"
        )
    parsed: list[tuple[str, str, ResolvedReference]] = []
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
        parsed.append((text, m["source"], resolver(text, on)))
    origins, rejected = assign_origins(
        [(t, frozenset(res.targets)) for t, _, res in parsed], baseline
    )
    refs = [
        GoldReference(
            text=t,
            source=cast("ReferenceSource", src),
            origin=o,
            status=res.status,
            targets=list(res.targets),
        )
        for (t, src, res), o in zip(parsed, origins, strict=True)
    ]
    try:
        return GoldDeficiency(
            span=CharSpan(start=reg.start, end=reg.end),
            quote=reg.quote,
            primary_category=primary,
            secondary_category=secondary,
            unreadable=unreadable,
            references=refs,
            fda_requests=sorted(asks, key=lambda a: a.span.start),
            note="\n".join(_lines(reg.fields.get(NOTE))),
            rejected_predictions=rejected,
        )
    except ValidationError as exc:
        raise _fail(letter, name, "codebook section 2", str(exc)) from exc


def _links(
    letter: str,
    relations: list[dict[str, Any]],
    deficiencies: dict[str, _Region],
    requests: dict[str, _Region],
) -> dict[str, str]:
    """request id -> deficiency id. Either drawing direction is accepted when unambiguous."""
    parent: dict[str, str] = {}
    for rel in relations:
        a, b = str(rel.get("from_id")), str(rel.get("to_id"))
        if a in requests and b in deficiencies:
            req, dfc = a, b
        elif a in deficiencies and b in requests:
            req, dfc = b, a
        else:
            raise _fail(
                letter,
                "",
                "relation FDA_REQUEST -> DEFICIENCY",
                f"relation {a} -> {b} does not join an FDA_REQUEST to a DEFICIENCY",
            )
        if parent.get(req, dfc) != dfc:
            raise _fail(
                letter,
                f"FDA_REQUEST {req}",
                "one ask, one deficiency",
                "linked to more than one DEFICIENCY",
            )
        parent[req] = dfc
    return parent


def parse_task(
    task: dict[str, Any],
    canonical: Mapping[str, CanonicalLetter],
    alias: AnnotatorAlias,
    resolver: Resolver,
    silver: Mapping[str, list[LetterReference]],
    titles: Mapping[str, str],
) -> GoldLetter | None:
    """One exported task to a ``GoldLetter``; None when the task has no submitted annotation."""
    data = task["data"]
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
    regions, relations, abstain_item = _regions(ann.get("result", []), letter)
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
    parent = _links(letter, relations, deficiencies, requests)
    asks: dict[str, list[GoldFdaRequest]] = {i: [] for i in deficiencies}
    for rid, req in requests.items():
        name = f"FDA_REQUEST {rid} [{req.start}:{req.end}]"
        if rid not in parent:
            raise _fail(
                letter, name, "FDA_REQUEST linked to its DEFICIENCY", "no relation; link it"
            )
        d = deficiencies[parent[rid]]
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
    baseline = _baseline(task, ann, canon, silver, titles, resolver)
    golds = [
        _deficiency(
            reg, letter, asks[reg.rid], _matching(reg, baseline), canon.letter_date, resolver
        )
        for reg in ordered
    ]
    abstain = " ".join(" ".join(_lines(abstain_item)).split()) or None
    if abstain is not None:
        problem = abstain_problem(abstain)
        if problem is not None:
            raise _fail(letter, "", "abstain note", problem)
        if golds:
            raise _fail(
                letter,
                "",
                "abstain note",
                f"letter has {len(golds)} deficiencies and an ABSTAIN note; an unreadable or "
                "incomplete letter has no spans",
            )
    return GoldLetter(
        letter_id=letter,
        text_sha256=canon.letter.text_sha256,
        annotator=alias,
        deficiencies=golds,
        abstain_note=abstain,
    )


def _task_letter(task: Any) -> str:
    data = task.get("data") if isinstance(task, dict) else None
    return str(data.get("letter_id", "?")) if isinstance(data, dict) else "?"


def letter_ids_in(export: object) -> set[str]:
    """Letter ids of every task in an export; a clean error when the export is not a task list."""
    if not isinstance(export, list) or not all(isinstance(t, dict) for t in export):
        raise AnnotationImportError("malformed Label Studio export: expected a JSON list of tasks")
    if not export:
        raise AnnotationImportError("the Label Studio export is empty ([]): nothing to import")
    return {_task_letter(t) for t in export}


def import_export(
    export: object,
    canonical: Mapping[str, CanonicalLetter],
    alias: AnnotatorAlias,
    resolver: Resolver,
    silver: Mapping[str, list[LetterReference]],
    titles: Mapping[str, str],
    check_letters: frozenset[str] = frozenset(),
) -> tuple[list[GoldLetter], int]:
    """All annotated tasks as gold letters, plus the number of tasks without an annotation.

    An assisted export is refused for a pilot letter (D-022) and for A2, except (D-024) A2 on a
    letter of the committed check-sample manifest (``check_letters``): there A2 reviews the AI
    suggestions on purpose."""
    if not isinstance(export, list) or not all(isinstance(t, dict) for t in export):
        raise AnnotationImportError("malformed Label Studio export: expected a JSON list of tasks")
    if not export:
        raise AnnotationImportError("the Label Studio export is empty ([]): nothing to import")
    for task in export:
        lid = _task_letter(task)
        if not is_assisted(task):
            continue
        if lid in PILOT_LETTERS:
            raise AnnotationImportError(
                f"letter {lid}: assisted export (D-023) cannot be imported as a pilot letter "
                "(D-022); the pilot stays unassisted"
            )
        if alias == "A2" and lid not in check_letters:
            raise AnnotationImportError(
                f"letter {lid}: assisted export (D-023) cannot be imported as A2 unless the "
                "letter is in the check-sample manifest (D-024); A2 stays unassisted elsewhere"
            )
    out: list[GoldLetter] = []
    skipped = 0
    seen: set[str] = set()
    for n, task in enumerate(export):
        try:
            gold = parse_task(task, canonical, alias, resolver, silver, titles)
        except AnnotationImportError:
            raise
        except (KeyError, TypeError, AttributeError, ValueError, IndexError) as exc:
            raise AnnotationImportError(
                f"malformed Label Studio export (task #{n}, letter {_task_letter(task)}): "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        if gold is None:
            skipped += 1
            continue
        if gold.letter_id in seen:
            raise _fail(gold.letter_id, "", "one annotation per letter", "letter appears twice")
        seen.add(gold.letter_id)
        out.append(gold)
    return out, skipped
