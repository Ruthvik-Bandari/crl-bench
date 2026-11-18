"""AI-assisted silver labels (D-024): the claude-assist-v1 suggestions as final labels.

Neither team member has regulatory expertise and no expert is available before the deadline, so the
final labels of the gold sample are the AI suggestions exactly as shown in the assisted task file,
not human or expert gold. This module turns them into ``GoldLetter`` rows (annotator ``SILVER``),
validated against the canonical letters with the importer's own span rules, and draws the seeded
sample of letters that two non-experts check (they measure quality; they never change a label).

Nothing here prints letter text: errors name letter ids, regions and rules only.
"""

from __future__ import annotations

import json
import random
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import ValidationError

from crl_bench.annotation.assist import is_assisted
from crl_bench.annotation.assist_stats import shown_suggestions
from crl_bench.annotation.importer import (
    _REF_LINE,
    AnnotationImportError,
    Resolver,
    _check_span,
    _Region,
)
from crl_bench.annotation.presegment import furniture_spans
from crl_bench.annotation.sample import sample_path
from crl_bench.annotation.split import load_split, split_path
from crl_bench.annotation.tasks import ABSTAIN, CanonicalLetter, abstain_problem
from crl_bench.hashing import sha256_file, sha256_text
from crl_bench.io import atomic_write_text
from crl_bench.schemas import (
    Category,
    CharSpan,
    GoldDeficiency,
    GoldFdaRequest,
    GoldLetter,
    GoldReference,
    ReferenceSource,
)

LABEL_SOURCE = "ai_assisted_silver"
LABELS_LINE = "AI-assisted silver (D-024), not expert gold"
# D-024 amendment (2026-11-18): the human check is dropped; the labels are AI-only.
LABEL_SOURCE_AI = "ai_only_silver"
LABELS_LINE_AI = "AI-only silver (D-024 amendment), no human validation"
AI_DISCLOSURE = (
    "AI-only labels: no human validation (D-024 amendment). The reviewers and annotators are the "
    "same model family as the labeler, so their errors are correlated and agreement overstates "
    "accuracy. The evaluated models (Qwen2.5-14B, Mistral-Small-24B) are not Claude."
)
HUMAN_CHECK = ("A1", "A2")
AI_CHECK = ("AI1", "AI2")
CHECK_SEED = 20261118  # the date of D-024; recorded in protocols/decisions.md
CHECK_N = 10


SilverAlias = Literal["SILVER", "AI1", "AI2"]


class SilverError(ValueError):
    """A silver file, check manifest or task file that cannot be used (no letter text inside)."""


def _fail(letter: str, where: str, detail: str) -> SilverError:
    return SilverError(f"letter {letter}{', ' + where if where else ''}: {detail}")


@dataclass(frozen=True)
class SilverReport:
    letters: int
    abstained: list[str]
    deficiencies: int
    requests: int
    references: int
    unassisted: list[str]  # tasks with no claude-assist-v1 prediction: they get no silver label


def _abstain(task: dict[str, Any]) -> str | None:
    pred: dict[str, Any] = next(
        (p for p in task.get("predictions", []) if p.get("model_version") == "claude-assist-v1"),
        {},
    )
    for r in pred.get("result", []):
        if r.get("from_name") == ABSTAIN:
            return " ".join(" ".join(r["value"]["text"]).split()) or None
    return None


def silver_letter(
    task: dict[str, Any],
    canon: CanonicalLetter,
    resolver: Resolver,
    alias: SilverAlias = "SILVER",
) -> GoldLetter:
    """One assisted task to a SILVER ``GoldLetter``; every span is checked as the importer does."""
    data = task["data"]
    lid = canon.letter.letter_id
    text, sha = canon.letter.text, canon.letter.text_sha256
    if data.get("text_sha256") != sha or sha256_text(str(data.get("text", ""))) != sha:
        raise _fail(lid, "text integrity", "the task text is not the canonical letter text")
    furniture = furniture_spans(text)
    shown = shown_suggestions(task)
    items: list[GoldDeficiency] = []
    try:
        for n, s in enumerate(shown, start=1):
            if s.primary is None:
                raise _fail(lid, f"suggestion {n}", "primary_category is missing")
            for lo, hi in [(s.start, s.end), *s.requests]:
                _check_span(
                    _Region("s", "DEFICIENCY", lo, hi, text[lo:hi], {}), text, lid, furniture
                )
            refs: list[GoldReference] = []
            for ref_text, src in s.refs:
                m = _REF_LINE.match(f"{ref_text} | {src}")
                if m is None:
                    raise _fail(lid, f"suggestion {n}", "a reference lacks a valid source")
                res = resolver(ref_text, canon.letter_date)
                refs.append(
                    GoldReference(
                        text=ref_text,
                        source=cast("ReferenceSource", src),
                        origin="ai_suggested",
                        status=res.status,
                        targets=list(res.targets),
                    )
                )
            items.append(
                GoldDeficiency(
                    span=CharSpan(start=s.start, end=s.end),
                    quote=text[s.start : s.end],
                    primary_category=Category(s.primary),
                    secondary_category=Category(s.secondary) if s.secondary else None,
                    unreadable=s.unreadable,
                    references=refs,
                    fda_requests=[
                        GoldFdaRequest(span=CharSpan(start=a, end=b), quote=text[a:b])
                        for a, b in sorted(set(s.requests))
                    ],
                    note=s.note or "",
                )
            )
    except (AnnotationImportError, ValidationError, ValueError) as exc:
        if isinstance(exc, SilverError):
            raise
        raise _fail(lid, "", f"invalid suggestion: {type(exc).__name__}: {exc}") from None
    items.sort(key=lambda d: (d.span.start, d.span.end))
    for a, b in pairwise(items):
        if b.span.start < a.span.end:
            raise _fail(lid, f"[{b.span.start}:{b.span.end}]", "overlaps the previous suggestion")
    abstain = _abstain(task)
    if abstain is not None:
        problem = abstain_problem(abstain)
        if problem is not None:
            raise _fail(lid, "abstain note", problem)
        if items:
            raise _fail(lid, "abstain note", "an abstaining letter has no deficiencies")
    return GoldLetter(
        letter_id=lid,
        text_sha256=sha,
        annotator=alias,
        deficiencies=items,
        abstain_note=abstain,
    )


def build_silver(
    tasks: list[dict[str, Any]],
    canonical: Mapping[str, CanonicalLetter],
    resolver: Resolver,
    alias: SilverAlias = "SILVER",
) -> tuple[list[GoldLetter], SilverReport]:
    """Silver letters for every assisted task; tasks without suggestions are only reported."""
    out: list[GoldLetter] = []
    unassisted: list[str] = []
    for task in tasks:
        lid = str(task["data"].get("letter_id", "?"))
        if lid not in canonical:
            raise _fail(lid, "", "not a canonical letter")
        if not is_assisted(task):
            unassisted.append(lid)
            continue
        out.append(silver_letter(task, canonical[lid], resolver, alias))
    ids = [g.letter_id for g in out]
    if len(ids) != len(set(ids)):
        raise SilverError("a letter appears twice in the assisted tasks")
    rep = SilverReport(
        letters=len(out),
        abstained=[g.letter_id for g in out if g.abstain_note],
        deficiencies=sum(len(g.deficiencies) for g in out),
        requests=sum(len(d.fda_requests) for g in out for d in g.deficiencies),
        references=sum(len(d.references) for g in out for d in g.deficiencies),
        unassisted=sorted(unassisted),
    )
    return out, rep


# --- the check sample --------------------------------------------------------------------------


def check_path(manifest_dir: Path, export: str) -> Path:
    return manifest_dir / f"silver-check-{export}.json"


def draw_check(sample_ids: list[str], n: int, seed: int) -> list[str]:
    """``n`` letters of the gold sample, by seed alone: the same inputs always give the same ids."""
    pool = sorted(sample_ids)
    if not 0 < n <= len(pool):
        raise SilverError(f"--n must be between 1 and the sample size {len(pool)}, got {n}")
    return sorted(random.Random(f"{seed}/silver-check").sample(pool, n))  # noqa: S311 - sampling


def write_check(
    manifest_dir: Path, export: str, *, n: int, seed: int, force: bool = False
) -> tuple[Path, dict[str, Any]]:
    sp = sample_path(manifest_dir, export)
    if not sp.is_file():
        raise SilverError(f"missing {sp}; run `crl-bench gold sample` first")
    sample = json.loads(sp.read_text("utf-8"))
    split = load_split(manifest_dir, export)
    if not set(sample["letter_ids"]) <= set(split["letter_ids"]["test"]):
        raise SilverError("the gold sample contains letters outside the test split")
    result: dict[str, Any] = {
        "decision": "D-024",
        "export": export,
        "rule": (
            f"random.Random('{seed}/silver-check').sample(sorted(gold-sample letter ids), {n}), "
            "ids sorted; no person picks letters"
        ),
        "seed": seed,
        "n": n,
        "sample_sha256": sha256_file(sp),
        "split_sha256": sha256_file(split_path(manifest_dir, export)),
        "letter_ids": draw_check(list(sample["letter_ids"]), n, seed),
    }
    path = check_path(manifest_dir, export)
    text = json.dumps(result, indent=1, sort_keys=True) + "\n"
    if path.is_file() and path.read_text("utf-8") != text and not force:
        raise SilverError(
            f"{path} exists and differs; the check sample is fixed (--force to redraw)"
        )
    atomic_write_text(path, text)
    return path, result


def load_check(manifest_dir: Path, export: str) -> dict[str, Any]:
    """The committed check manifest, re-verified against the gold sample it was drawn from."""
    path = check_path(manifest_dir, export)
    if not path.is_file():
        raise SilverError(f"missing {path}; run `crl-bench annotate silver-sample` first")
    try:
        data: dict[str, Any] = json.loads(path.read_text("utf-8"))
        sample = json.loads(sample_path(manifest_dir, export).read_text("utf-8"))
    except (OSError, ValueError) as exc:
        raise SilverError(f"{path.name}: unreadable manifest ({exc})") from exc
    if data.get("sample_sha256") != sha256_file(sample_path(manifest_dir, export)):
        raise SilverError("the check sample was drawn from a different gold sample")
    ids = data.get("letter_ids")
    if not isinstance(ids, list) or not set(ids) <= set(sample["letter_ids"]):
        raise SilverError("the check sample has letters outside the gold sample")
    return data


def check_ids(manifest_dir: Path, export: str) -> frozenset[str]:
    """Check-sample letter ids, or none when no manifest exists yet (the importer then refuses
    every assisted A2 export)."""
    if not check_path(manifest_dir, export).is_file():
        return frozenset()
    return frozenset(load_check(manifest_dir, export)["letter_ids"])


def subset_tasks(
    tasks: list[dict[str, Any]], ids: frozenset[str] | set[str] | list[str]
) -> list[dict[str, Any]]:
    """The assisted tasks of ``ids``, in file order; every id must be present and assisted."""
    want = set(ids)
    out = [t for t in tasks if str(t["data"].get("letter_id")) in want]
    missing = sorted(want - {str(t["data"]["letter_id"]) for t in out})
    if missing:
        raise SilverError(f"check letters missing from the assisted tasks: {missing}")
    plain = sorted(str(t["data"]["letter_id"]) for t in out if not is_assisted(t))
    if plain:
        raise SilverError(f"check letters without claude-assist-v1 suggestions: {plain}")
    return out
