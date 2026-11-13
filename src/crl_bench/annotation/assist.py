"""LLM-assisted pre-annotation (D-023): Claude's suggestions as Label Studio predictions.

Suggestions are a JSONL (one object per letter) naming spans by exact anchor quotes; code locates
them in the canonical text. They become predictions tagged ``claude-assist-v1`` in a copy of the
tasks file. A1 reviews all of them; what A1 submits is A1's. Nothing here prints letter text:
reports carry letter ids, indexes and reasons only. Suggestion text is untrusted data.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, Self

from pydantic import Field, ValidationError, model_validator

from crl_bench.annotation.presegment import furniture_spans
from crl_bench.annotation.tasks import (
    ABSTAIN,
    DEFICIENCY_LABELS,
    NOTE,
    PRIMARY,
    REF_SEP,
    REFERENCES,
    REQUEST_LABELS,
    SECONDARY,
    TO_NAME,
    UNREADABLE,
)
from crl_bench.schemas import Category, NonEmptyStr, Sha256, _Model

MODEL_ASSIST = "claude-assist-v1"
MAX_REFS = 3


class AssistError(ValueError):
    """A suggestions file or tasks file that cannot be used (no letter text in the message)."""


class SuggestedRef(_Model):
    text: NonEmptyStr
    source: Literal["named_in_letter", "annotator_chosen"]

    @model_validator(mode="after")
    def _one_line(self) -> Self:
        if "\n" in self.text or "\r" in self.text:
            raise ValueError("reference text must be one line")
        return self


class SuggestedDeficiency(_Model):
    start_anchor: NonEmptyStr
    end_anchor: NonEmptyStr
    requests: list[NonEmptyStr] = Field(default_factory=list)
    primary_category: Category
    secondary_category: Category | None = None
    unreadable: bool = False
    references: Annotated[list[SuggestedRef], Field(max_length=MAX_REFS)] = Field(
        default_factory=list
    )
    note: str | None = None

    @model_validator(mode="after")
    def _codebook(self) -> Self:
        if self.secondary_category == self.primary_category:
            raise ValueError("secondary_category must differ from primary_category")
        return self


class LetterSuggestions(_Model):
    letter_id: NonEmptyStr
    text_sha256: Sha256
    suggester: Literal["claude-assist-v1"]
    abstain: bool = False
    abstain_note: str | None = None
    # Validated one by one (``validate_deficiency``) so one bad suggestion drops only itself.
    deficiencies: list[Any] = Field(default_factory=list)

    @model_validator(mode="after")
    def _abstain(self) -> Self:
        if self.abstain and self.deficiencies:
            raise ValueError("an abstaining letter has no deficiencies")
        if self.abstain != (self.abstain_note is not None):
            raise ValueError("abstain_note is required if and only if abstain is true")
        if self.abstain_note is not None and not self.abstain_note.startswith("ABSTAIN: "):
            raise ValueError('abstain_note must read "ABSTAIN: <one sentence>"')
        return self


@dataclass(frozen=True)
class Dropped:
    letter_id: str
    index: str  # "2" for deficiency 2, "2.1" for its request 1 (both 1-based)
    reason: str


@dataclass(frozen=True)
class Located:
    index: int  # 1-based position in the suggestions file
    start: int
    end: int
    requests: list[tuple[int, int]]
    spec: SuggestedDeficiency


def _errors(exc: ValidationError) -> str:
    """Field paths and error types only; pydantic's own message would echo the input."""
    return "; ".join(
        f"{'.'.join(map(str, e['loc'])) or 'object'}: {e['type']}" for e in exc.errors()
    )


def load_suggestions(path: Path) -> dict[str, LetterSuggestions]:
    out: dict[str, LetterSuggestions] = {}
    for n, line in enumerate(path.read_text("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = LetterSuggestions.model_validate_json(line)
        except ValidationError as exc:
            raise AssistError(f"{path} line {n}: {_errors(exc)}") from None
        if row.letter_id in out:
            raise AssistError(f"{path} line {n}: letter {row.letter_id} appears twice")
        out[row.letter_id] = row
    return out


def _count(text: str, needle: str, lo: int, hi: int) -> int:
    """Occurrences of ``needle`` fully inside ``text[lo:hi]``, overlapping ones included."""
    n, pos = 0, text.find(needle, lo, hi)
    while pos >= 0:
        n += 1
        pos = text.find(needle, pos + 1, hi)
    return n


def locate(text: str, sug: LetterSuggestions) -> tuple[list[Located], list[Dropped], list[Dropped]]:
    """Locate a letter's suggestions in ``text``: (kept, dropped with a reason, warnings).

    An anchor or request matching more than once is placed at the first match in reading order
    (after the cursor) and reported as a warning, never silently."""
    kept: list[Located] = []
    dropped: list[Dropped] = []
    warnings: list[Dropped] = []
    furniture = furniture_spans(text)

    def on_furniture(a: int, b: int) -> bool:
        body = text[a:b]
        first = a + len(body) - len(body.lstrip())
        last = b - 1 - (len(body) - len(body.rstrip()))
        return any(x <= p < y for x, y in furniture for p in (first, last))

    cursor = 0
    for i, raw in enumerate(sug.deficiencies, start=1):
        try:
            spec = SuggestedDeficiency.model_validate(raw)
        except ValidationError as exc:
            dropped.append(Dropped(sug.letter_id, str(i), f"codebook field rules: {_errors(exc)}"))
            continue
        n_start = _count(text, spec.start_anchor, cursor, len(text))
        if n_start == 0:
            dropped.append(
                Dropped(sug.letter_id, str(i), "start_anchor not found after the previous span")
            )
            continue
        if n_start > 1:
            warnings.append(
                Dropped(
                    sug.letter_id,
                    str(i),
                    f"start_anchor matched {n_start} times after the cursor; placed at first",
                )
            )
        start = text.find(spec.start_anchor, cursor)
        n_end = _count(text, spec.end_anchor, start, len(text))
        if n_end == 0:
            dropped.append(Dropped(sug.letter_id, str(i), "end_anchor not found after the start"))
            continue
        if n_end > 1:
            warnings.append(
                Dropped(
                    sug.letter_id,
                    str(i),
                    f"end_anchor matched {n_end} times after the start; placed at first",
                )
            )
        e = text.find(spec.end_anchor, start)
        end = e + len(spec.end_anchor)
        if on_furniture(start, end):
            dropped.append(Dropped(sug.letter_id, str(i), "span edge on a page header or footer"))
            continue
        spans: list[tuple[int, int]] = []
        for j, req in enumerate(spec.requests, start=1):
            rs = text.find(req, start, end)
            if rs < 0:
                dropped.append(Dropped(sug.letter_id, f"{i}.{j}", "request not inside its span"))
            elif (rs, rs + len(req)) in spans or on_furniture(rs, rs + len(req)):
                dropped.append(Dropped(sug.letter_id, f"{i}.{j}", "duplicate or on furniture"))
            else:
                n_req = _count(text, req, start, end)
                if n_req > 1:
                    warnings.append(
                        Dropped(
                            sug.letter_id,
                            f"{i}.{j}",
                            f"request matched {n_req} times in its span; placed at first",
                        )
                    )
                spans.append((rs, rs + len(req)))
        kept.append(Located(i, start, end, sorted(spans), spec))
        cursor = end
    return kept, dropped, warnings


def _result(
    rid: str, name: str, kind: str, start: int, end: int, quote: str, **value: Any
) -> dict[str, Any]:
    base: dict[str, Any] = {"start": start, "end": end}
    if kind in ("labels", "choices"):
        base["text"] = quote
    return {
        "id": rid,
        "from_name": name,
        "to_name": TO_NAME,
        "type": kind,
        "value": {**base, **value},
    }


def build_assist_prediction(
    text: str, sug: LetterSuggestions, located: list[Located]
) -> dict[str, Any]:
    """The Label Studio prediction (same result format as ``tasks.build_prediction``)."""
    res: list[dict[str, Any]] = []
    for d in located:
        did = f"ast-d{d.index}"
        q = text[d.start : d.end]
        s, e = d.start, d.end
        res.append(_result(did, DEFICIENCY_LABELS, "labels", s, e, q, labels=["DEFICIENCY"]))
        s_ = d.spec
        res.append(_result(did, PRIMARY, "choices", s, e, q, choices=[s_.primary_category.value]))
        if s_.secondary_category is not None:
            res.append(
                _result(did, SECONDARY, "choices", s, e, q, choices=[s_.secondary_category.value])
            )
        if s_.unreadable:
            res.append(_result(did, UNREADABLE, "choices", s, e, q, choices=["UNREADABLE"]))
        if s_.references:
            lines = [f"{r.text}{REF_SEP}{r.source}" for r in s_.references]
            res.append(_result(did, REFERENCES, "textarea", s, e, q, text=lines))
        if s_.note:
            res.append(_result(did, NOTE, "textarea", s, e, q, text=[s_.note]))
        for j, (rs, re_) in enumerate(d.requests, start=1):
            rid = f"ast-r{d.index}-{j}"
            res.append(
                _result(
                    rid, REQUEST_LABELS, "labels", rs, re_, text[rs:re_], labels=["FDA_REQUEST"]
                )
            )
            res.append({"from_id": rid, "to_id": did, "type": "relation", "direction": "right"})
    if sug.abstain:
        note = sug.abstain_note or ""
        res.append(
            {
                "id": "ast-abstain",
                "from_name": ABSTAIN,
                "to_name": TO_NAME,
                "type": "textarea",
                "value": {"text": [note]},
            }
        )
    return {"model_version": MODEL_ASSIST, "result": res}


def is_assisted(task: dict[str, Any]) -> bool:
    """Whether Claude's predictions were attached. A Label Studio export keeps only prediction
    ids, not their model_version, so the merge also marks the task ``meta`` (kept by Label Studio,
    outside ``data``)."""
    meta = task.get("meta")
    return isinstance(meta, dict) and meta.get("assist") == MODEL_ASSIST


@dataclass(frozen=True)
class MergeReport:
    assisted: list[str]
    rule_based: list[str]  # no (usable) suggestion: kept their rule-based prediction
    unknown: list[str]  # suggestions for letters not in the tasks file
    dropped: list[Dropped]
    warnings: list[Dropped]


def merge(
    tasks: list[dict[str, Any]], suggestions: dict[str, LetterSuggestions]
) -> tuple[list[dict[str, Any]], MergeReport]:
    out: list[dict[str, Any]] = []
    assisted: list[str] = []
    rule_based: list[str] = []
    dropped: list[Dropped] = []
    warnings: list[Dropped] = []
    seen: set[str] = set()
    for task in tasks:
        data = task["data"]
        lid = str(data["letter_id"])
        seen.add(lid)
        sug = suggestions.get(lid)
        if sug is None:
            rule_based.append(lid)
            out.append(task)
            continue
        if sug.text_sha256 != data["text_sha256"]:
            raise AssistError(
                f"letter {lid}: suggestions were made for text {sug.text_sha256}, the task has "
                f"{data['text_sha256']}; refusing to merge"
            )
        located, drops, warns = locate(data["text"], sug)
        dropped.extend(drops)
        warnings.extend(warns)
        if not located and not sug.abstain:
            rule_based.append(lid)
            out.append(task)
            continue
        assisted.append(lid)
        out.append(
            {
                **task,
                "meta": {**(task.get("meta") or {}), "assist": MODEL_ASSIST},
                "predictions": [build_assist_prediction(data["text"], sug, located)],
            }
        )
    unknown = sorted(set(suggestions) - seen)
    return out, MergeReport(assisted, rule_based, unknown, dropped, warnings)


def load_tasks(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text("utf-8"))
    ok = isinstance(data, list) and all(
        isinstance(t, dict) and isinstance(t.get("data"), dict) for t in data
    )
    if not ok:
        raise AssistError(f"{path}: expected a JSON list of Label Studio tasks")
    return data  # type: ignore[no-any-return]
