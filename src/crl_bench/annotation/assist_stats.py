"""Text-free statistics on how A1 treated the Claude suggestions (D-023, item 5).

Only letter ids and counts are produced; no quote, span text or reference text leaves this module.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any

from crl_bench.annotation.assist import (
    MODEL_ASSIST,
    AssistError,
    LetterSuggestions,
    is_assisted,
    locate,
)
from crl_bench.annotation.importer import AnnotationImportError, _lines, _links, _regions
from crl_bench.annotation.tasks import (
    DEFICIENCY_LABELS,
    NOTE,
    PRIMARY,
    REFERENCES,
    REQUEST_LABELS,
    SECONDARY,
    UNREADABLE,
)
from crl_bench.schemas import GoldLetter

MATCH_IOU = 0.5
_REF_MATCH = 0.6
# --- statistics -----------------------------------------------------------------------------


def iou(a: tuple[int, int], b: tuple[int, int]) -> float:
    inter = min(a[1], b[1]) - max(a[0], b[0])
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if inter > 0 and union > 0 else 0.0


def match_spans(
    suggested: list[tuple[int, int]], final: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    """One-to-one (suggested idx, final idx) pairs with IoU >= 0.5, best overlap first."""
    pairs = sorted(
        (
            (iou(s, f), i, j)
            for i, s in enumerate(suggested)
            for j, f in enumerate(final)
            if iou(s, f) >= MATCH_IOU
        ),
        key=lambda p: (-p[0], p[1], p[2]),
    )
    used_s: set[int] = set()
    used_f: set[int] = set()
    out: list[tuple[int, int]] = []
    for _, i, j in pairs:
        if i not in used_s and j not in used_f:
            used_s.add(i)
            used_f.add(j)
            out.append((i, j))
    return out


def _norm(s: str) -> str:
    return " ".join(s.split()).casefold()


def match_refs(
    suggested: Sequence[tuple[str, str]], final: Sequence[tuple[str, str]]
) -> tuple[Counter[str], list[tuple[int, int]]]:
    """Reference counts (accepted, edited, deleted, added) and the exactly-accepted pairs."""
    n: Counter[str] = Counter()
    used_s: set[int] = set()
    used_f: set[int] = set()
    accepted: list[tuple[int, int]] = []
    for j, (ft, fs) in enumerate(final):
        for i, (st, ss) in enumerate(suggested):
            if i not in used_s and (_norm(ft), fs) == (_norm(st), ss):
                used_s.add(i)
                used_f.add(j)
                accepted.append((i, j))
                n["accepted"] += 1
                break
    for j, (ft, _) in enumerate(final):
        if j in used_f:
            continue
        for i, (st, _) in enumerate(suggested):
            close = SequenceMatcher(None, _norm(ft), _norm(st)).ratio() >= _REF_MATCH
            if i not in used_s and (close or _norm(ft) == _norm(st)):
                used_s.add(i)
                used_f.add(j)
                n["edited"] += 1
                break
    n["deleted"] += len(suggested) - len(used_s)
    n["added"] += len(final) - len(used_f)
    return n, accepted


def parse_ref_lines(lines: list[str]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for ln in lines:
        text, sep, src = ln.rpartition("|")
        out.append((text.strip(), src.strip()) if sep else (ln.strip(), ""))
    return out


@dataclass(frozen=True)
class Shown:
    """One suggested deficiency as A1 saw it, read from the prediction in the assisted task."""

    start: int
    end: int
    requests: list[tuple[int, int]]
    primary: str | None
    refs: list[tuple[str, str]]
    secondary: str | None = None
    unreadable: bool = False
    note: str | None = None


def shown_suggestions(task: dict[str, Any]) -> list[Shown]:
    """The Claude suggestions stored in the assisted task's prediction (not regenerated)."""
    preds = [p for p in task.get("predictions", []) if p.get("model_version") == MODEL_ASSIST]
    if len(preds) != 1:
        raise AssistError(
            f"letter {task['data'].get('letter_id')}: expected one {MODEL_ASSIST} prediction"
        )
    res = preds[0].get("result", [])
    defs = {r["id"]: r for r in res if r.get("from_name") == DEFICIENCY_LABELS and "id" in r}
    reqs: dict[str, list[tuple[int, int]]] = {i: [] for i in defs}
    parent = {r["from_id"]: r["to_id"] for r in res if r.get("type") == "relation"}
    for r in res:
        if r.get("from_name") == REQUEST_LABELS and parent.get(r.get("id")) in reqs:
            reqs[parent[r["id"]]].append((r["value"]["start"], r["value"]["end"]))
    out: list[Shown] = []
    for did, d in defs.items():
        own = [r for r in res if r.get("id") == did]
        primary = next(
            (r["value"]["choices"][0] for r in own if r.get("from_name") == PRIMARY), None
        )
        lines: list[str] = next(
            (r["value"]["text"] for r in own if r.get("from_name") == REFERENCES), []
        )
        secondary = next(
            (r["value"]["choices"][0] for r in own if r.get("from_name") == SECONDARY), None
        )
        unreadable = any(r.get("from_name") == UNREADABLE for r in own)
        note_lines: list[str] = next(
            (r["value"]["text"] for r in own if r.get("from_name") == NOTE), []
        )
        out.append(
            Shown(
                d["value"]["start"],
                d["value"]["end"],
                sorted(reqs[did]),
                primary,
                parse_ref_lines(lines),
                secondary,
                unreadable,
                "\n".join(note_lines) or None,
            )
        )
    return sorted(out, key=lambda x: x.start)


def _raw_counts(sug: LetterSuggestions) -> tuple[int, int]:
    """Deficiencies and requests Claude proposed, before anything was dropped at merge."""
    rows = [d for d in sug.deficiencies if isinstance(d, dict)]
    return len(sug.deficiencies), sum(
        len(d["requests"]) for d in rows if isinstance(d.get("requests"), list)
    )


@dataclass
class AssistStats:
    per_letter: dict[str, Counter[str]] = field(default_factory=dict)
    # Suggestions dropped at merge, per letter: (deficiencies, requests). Includes letters whose
    # suggestions were all dropped (they appear in ``unassisted``).
    dropped: dict[str, tuple[int, int]] = field(default_factory=dict)
    # Anchors/requests that matched more than once and were placed at the first match, per letter.
    ambiguous: dict[str, int] = field(default_factory=dict)
    unannotated: list[str] = field(default_factory=list)
    unassisted: list[str] = field(default_factory=list)
    gold_given: bool = False

    def total(self) -> Counter[str]:
        out: Counter[str] = Counter()
        for c in self.per_letter.values():
            out.update(c)
        return out


def _final(task: dict[str, Any]) -> dict[str, Any] | None:
    anns = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
    if len(anns) > 1:
        raise AssistError(
            f"letter {task['data'].get('letter_id')}: several annotations; export one annotator"
        )
    return anns[0] if anns else None


def _letter(
    located: list[Shown],
    ann: dict[str, Any],
    letter: str,
    gold: GoldLetter | None,
) -> Counter[str]:
    n: Counter[str] = Counter()
    try:
        regions, relations, _ = _regions(ann.get("result", []), letter)
        parent = _links(
            letter,
            relations,
            {k: v for k, v in regions.items() if v.label == "DEFICIENCY"},
            {k: v for k, v in regions.items() if v.label == "FDA_REQUEST"},
        )
    except AnnotationImportError as exc:
        raise AssistError(str(exc)) from None
    fin_d = sorted((r for r in regions.values() if r.label == "DEFICIENCY"), key=lambda r: r.start)
    fin_r = [r for r in regions.values() if r.label == "FDA_REQUEST"]
    sug_spans = [(d.start, d.end) for d in located]
    fin_spans = [(r.start, r.end) for r in fin_d]
    pairs = match_spans(sug_spans, fin_spans)
    n["d_suggested"], n["d_final"] = len(located), len(fin_d)
    n["d_unchanged"] = sum(sug_spans[i] == fin_spans[j] for i, j in pairs)
    n["d_edited"] = len(pairs) - n["d_unchanged"]
    n["d_deleted"] = len(located) - len(pairs)
    n["d_added"] = len(fin_d) - len(pairs)

    sug_reqs = [s for d in located for s in d.requests]
    fin_reqs = [(r.start, r.end) for r in fin_r]
    rp = match_spans(sug_reqs, fin_reqs)
    n["r_suggested"], n["r_final"] = len(sug_reqs), len(fin_reqs)
    n["r_unchanged"] = sum(sug_reqs[i] == fin_reqs[j] for i, j in rp)
    n["r_edited"] = len(rp) - n["r_unchanged"]
    n["r_deleted"] = len(sug_reqs) - len(rp)
    n["r_added"] = len(fin_reqs) - len(rp)
    n["r_unlinked_final"] = sum(1 for r in fin_r if r.rid not in parent)

    matched_s = {i for i, _ in pairs}
    matched_f = {j for _, j in pairs}
    for i, d in enumerate(located):
        if i not in matched_s:
            n["ref_deleted"] += len(d.refs)
    for j, r in enumerate(fin_d):
        if j not in matched_f:
            n["ref_added"] += len(_lines(r.fields.get(REFERENCES)))
    gold_by_span = {(g.span.start, g.span.end): g for g in gold.deficiencies} if gold else {}
    for i, j in pairs:
        spec, reg = located[i], fin_d[j]
        chosen = reg.fields.get(PRIMARY, {}).get("value", {}).get("choices", [])
        n["primary_kept" if chosen == [spec.primary] else "primary_changed"] += 1
        sug = spec.refs
        fin = parse_ref_lines(_lines(reg.fields.get(REFERENCES)))
        counts, accepted = match_refs(sug, fin)
        n["ref_accepted"] += counts["accepted"]
        n["ref_edited"] += counts["edited"]
        n["ref_deleted"] += counts["deleted"]
        n["ref_added"] += counts["added"]
        g = gold_by_span.get((reg.start, reg.end))
        if g is not None:
            for _, fj in accepted:
                if fj < len(g.references) and g.references[fj].origin == "annotator_added":
                    n["annotator_added_claude"] += 1
    if gold is not None:
        n["annotator_added_total"] = sum(
            r.origin == "annotator_added" for g in gold.deficiencies for r in g.references
        )
    n["notes_final"] = sum(1 for r in fin_d if r.fields.get(NOTE))
    return n


def compute_stats(
    export: list[dict[str, Any]],
    tasks: list[dict[str, Any]],
    suggestions: Mapping[str, LetterSuggestions],
    gold: Mapping[str, GoldLetter] | None = None,
) -> AssistStats:
    by_id = {str(t["data"]["letter_id"]): t for t in tasks}
    out = AssistStats(gold_given=gold is not None)
    for task in export:
        lid = str(task["data"].get("letter_id", "?"))
        base = by_id.get(lid)
        if base is None:
            raise AssistError(f"letter {lid}: not in the assisted tasks file")
        ann = _final(task)
        if ann is None:
            out.unannotated.append(lid)
            continue
        sug = suggestions.get(lid)
        if sug is not None and sug.text_sha256 != base["data"]["text_sha256"]:
            raise AssistError(f"letter {lid}: text hash differs between suggestions and tasks")
        raw_d, raw_r = _raw_counts(sug) if sug is not None else (0, 0)
        if not is_assisted(base):
            out.unassisted.append(lid)
            if raw_d:
                out.dropped[lid] = (raw_d, raw_r)
            continue
        if base["data"]["text_sha256"] != task["data"].get("text_sha256"):
            raise AssistError(f"letter {lid}: text hash differs between tasks and export")
        located = shown_suggestions(base)
        if sug is not None:
            shown_r = sum(len(d.requests) for d in located)
            if len(located) > raw_d or shown_r > raw_r:
                raise AssistError(
                    f"letter {lid}: the tasks show more suggestions than the suggestions file "
                    "holds; the file changed after the merge"
                )
            if (raw_d - len(located)) or (raw_r - shown_r):
                out.dropped[lid] = (raw_d - len(located), raw_r - shown_r)
        if sug is not None:
            n_amb = len(locate(base["data"]["text"], sug)[2])
            if n_amb:
                out.ambiguous[lid] = n_amb
        out.per_letter[lid] = _letter(located, ann, lid, gold.get(lid) if gold else None)
    return out


def _row(label: str, c: Mapping[str, int], keys: list[str]) -> str:
    return f"| {label} | " + " | ".join(str(c.get(k, 0)) for k in keys) + " |"


def render(stats: AssistStats) -> str:
    groups = [
        ("Deficiencies", ["d_suggested", "d_unchanged", "d_edited", "d_deleted", "d_added"]),
        ("FDA requests", ["r_suggested", "r_unchanged", "r_edited", "r_deleted", "r_added"]),
        ("References", ["ref_accepted", "ref_edited", "ref_deleted", "ref_added"]),
        ("Primary category (matched deficiencies)", ["primary_kept", "primary_changed"]),
    ]
    heads = {
        "d_suggested": "suggested",
        "r_suggested": "suggested",
        "d_unchanged": "unchanged",
        "r_unchanged": "unchanged",
        "d_edited": "edited",
        "r_edited": "edited",
        "d_deleted": "deleted",
        "r_deleted": "deleted",
        "d_added": "A1-added",
        "r_added": "A1-added",
        "ref_accepted": "accepted",
        "ref_edited": "edited",
        "ref_deleted": "deleted",
        "ref_added": "added",
        "primary_kept": "kept",
        "primary_changed": "changed",
    }
    total = stats.total()
    lines = [
        "# Annotation assist statistics (D-023, claude-assist-v1)",
        "",
        "Text-free: letter ids and counts only. Spans match one-to-one at IoU >= 0.5; "
        "`unchanged` means identical offsets, `edited` a match with different offsets. "
        "Reference `edited` means the same text with another source, or text at least "
        f"{_REF_MATCH:.0%} similar.",
        "",
        f"Letters analysed: {len(stats.per_letter)}. Not annotated yet: {len(stats.unannotated)}. "
        f"Without Claude suggestions (rule-based only): {len(stats.unassisted)}.",
        "",
    ]
    for title, keys in groups:
        lines += [f"## {title}", "", "| letter | " + " | ".join(heads[k] for k in keys) + " |"]
        lines.append("|---|" + "---|" * len(keys))
        lines += [_row(lid, c, keys) for lid, c in sorted(stats.per_letter.items())]
        lines += [_row("**all**", total, keys), ""]
    lines += ["## References accepted from Claude but recorded as annotator_added", ""]
    if stats.gold_given:
        lines.append(
            f"{total['annotator_added_claude']} of {total['annotator_added_total']} final "
            "`annotator_added` references were Claude suggestions A1 accepted unchanged "
            "(an assisted import has no rule-based baseline, so every reference is "
            "`annotator_added`; accepted/edited/deleted above are measured against Claude)."
        )
    else:
        lines.append("Not computed: pass `--gold` (the `annotate import` output for this export).")
    nd, nr = (sum(v[i] for v in stats.dropped.values()) for i in (0, 1))
    lines += [
        "",
        "## Suggestions dropped at merge",
        "",
        f"Claude proposed {total['d_suggested'] + nd} deficiencies and "
        f"{total['r_suggested'] + nr} requests in all; {nd} deficiencies and {nr} requests "
        "were dropped at merge (anchor not found or ambiguous, codebook field rules, page "
        "furniture), so A1 never saw them, and the `suggested` columns exclude them. "
        "A1-added counts include any that A1 re-added.",
    ]
    if stats.dropped:
        lines += ["", "| letter | deficiencies dropped | requests dropped |", "|---|---|---|"]
        lines += [f"| {k} | {a} | {b} |" for k, (a, b) in sorted(stats.dropped.items())]
    na = sum(stats.ambiguous.values())
    lines += [
        "",
        "## Ambiguous anchors placed at the first match",
        "",
        f"{na} anchors or requests matched more than once and were placed at the first match "
        "in reading order (reported by `assist-merge`; recomputed here from the suggestions "
        "and the task text). A1 saw them placed there.",
    ]
    if stats.ambiguous:
        lines += ["", "| letter | ambiguous placements |", "|---|---|"]
        lines += [f"| {k} | {v} |" for k, v in sorted(stats.ambiguous.items())]
    if stats.unannotated:
        lines += ["", "Not annotated: " + ", ".join(sorted(stats.unannotated))]
    if stats.unassisted:
        lines += ["", "Rule-based only: " + ", ".join(sorted(stats.unassisted))]
    return "\n".join(lines) + "\n"
