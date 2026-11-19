"""Gold freeze: validate annotator files and the adjudicated set, then write the frozen gold.

Refuses (nothing written) unless all of these hold (D-016):

* every file passes the GoldLetter schema; each letter's ``text_sha256`` equals the canonical
  letter's (which is itself anchored to the committed extraction manifest); every deficiency and
  FDA-request span matches its quote in the canonical text and neither starts nor ends on a page
  header/footer line; deficiencies are in letter order and do not overlap (the importer's rules,
  re-checked because the adjudicated file is hand-edited);
* the canonical-text anchor is intact: the extraction meta pins the quality manifest, and the
  extracted rows carry the meta's extractor version;
* the gold sample was drawn from this split (sha) and every sample letter is in A1 and in the
  adjudicated file; nothing outside the sample is (A1, A2, adjudicated); A2 is exactly the double
  list; the adjudicated file is test-only;
* adjudication is checked per ITEM: single letters equal A1; in a double letter every field of an
  item that differs from A1 (and every added or removed item) needs its own log row, every
  disagreement ``compute_agreement`` finds has a row, a row is accepted only when it is required
  and its ``final_label`` equals the adjudicated value (``references`` and ``fda_requests`` are
  JSON lists); the log parses with the codebook header and its ``codebook_version`` equals the
  codebook's;
* the optional dev gold holds only dev-split letters (no adjudication needed) and shares no letter
  with the test gold.

Outputs ``gold-<v>-test.jsonl``, ``gold-<v>-dev.jsonl`` (when given), ``gold-<v>.meta.json`` and
the pre-adjudication A1/A2 copies. It never tags; the caller runs the printed ``git tag``.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
import tempfile
from collections import Counter
from collections.abc import Iterable
from itertools import pairwise
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from crl_bench.annotation.presegment import furniture_edge, furniture_spans
from crl_bench.annotation.sample import sample_path
from crl_bench.annotation.silver import (
    AI_CHECK,
    HUMAN_CHECK,
    LABEL_SOURCE,
    LABEL_SOURCE_AI,
    LABELS_LINE,
    LABELS_LINE_AI,
    SilverError,
    load_check,
)
from crl_bench.annotation.split import load_split, load_split_letters, split_path
from crl_bench.annotation.tasks import (
    CanonicalLetter,
    abstain_problem,
    committed_text_hashes,
    load_canonical,
)
from crl_bench.evaluation.agreement import AgreementError, compute_agreement, match_spans
from crl_bench.hashing import sha256_file
from crl_bench.io import atomic_write_bytes
from crl_bench.schemas import ExtractionMeta, GoldDeficiency, GoldLetter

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


MAX_IDS = 10


def _ids(items: Iterable[str]) -> str:
    """An id list for an error message: the first ten, then "+N more"."""
    xs = list(items)
    return str(xs) if len(xs) <= MAX_IDS else f"{xs[:MAX_IDS]} +{len(xs) - MAX_IDS} more"


def version_dir(out_dir: Path, version: str) -> Path:
    """Everything a freeze writes lives in ``<out>/<version>/`` (published by one rename)."""
    return out_dir / version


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
    dup = sorted(i for i, c in Counter(g.letter_id for g in out).items() if c > 1)
    if dup:
        raise FreezeError(f"{label}: duplicate letters {_ids(dup)}")
    wrong = sorted(g.letter_id for g in out if alias is not None and g.annotator != alias)
    if wrong:
        raise FreezeError(f"{label}: letters not annotated by {alias}: {_ids(wrong)}")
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


def _check_text(golds: list[GoldLetter], label: str, canon: dict[str, CanonicalLetter]) -> None:
    """Each letter's sha and every deficiency / FDA-request span and quote vs the canonical text."""
    for g in golds:
        c = canon.get(g.letter_id)
        if c is None:
            raise FreezeError(f"{label}: letter {g.letter_id} has no canonical text")
        if g.text_sha256 != c.letter.text_sha256:
            raise FreezeError(
                f"{label}: letter {g.letter_id} text_sha256 {g.text_sha256} != canonical "
                f"{c.letter.text_sha256}"
            )
        text = c.letter.text
        furniture = furniture_spans(text)
        for n, d in enumerate(g.deficiencies, start=1):
            spans = [(f"{g.letter_id}#d{n}", d.span, d.quote)]
            spans += [(f"{g.letter_id}#d{n} request", r.span, r.quote) for r in d.fda_requests]
            for name, span, quote in spans:
                if (
                    not 0 <= span.start < span.end <= len(text)
                    or text[span.start : span.end] != quote
                ):
                    raise FreezeError(
                        f"{label}: {name} [{span.start}:{span.end}] does not match its quote "
                        "in the canonical text"
                    )
                hit = furniture_edge(text, span.start, span.end, furniture)
                if hit is not None:
                    raise FreezeError(
                        f"{label}: {name} [{span.start}:{span.end}] {hit[0]} on a page "
                        f"header/footer line ({text[hit[1] : hit[1] + 40]!r})"
                    )
        problem = abstain_problem(g.abstain_note) if g.abstain_note else None
        if problem is not None:
            raise FreezeError(f"{label}: letter {g.letter_id} abstain note: {problem}")
        # the importer's structural rules, re-applied because the adjudicated file is hand-edited
        for n, (a, b) in enumerate(pairwise(g.deficiencies), start=1):
            if (b.span.start, b.span.end) < (a.span.start, a.span.end):
                raise FreezeError(
                    f"{label}: {g.letter_id}#d{n + 1} [{b.span.start}:{b.span.end}] is listed "
                    f"after #d{n} [{a.span.start}:{a.span.end}]; deficiencies must be in letter "
                    "order (gold item ids follow file position)"
                )
            if b.span.start < a.span.end:
                raise FreezeError(
                    f"{label}: {g.letter_id}#d{n + 1} [{b.span.start}:{b.span.end}] overlaps "
                    f"#d{n} [{a.span.start}:{a.span.end}]; one item, one deficiency"
                )


def _category_counts(golds: list[GoldLetter]) -> dict[str, int]:
    c = Counter(d.primary_category.value for g in golds for d in g.deficiencies)
    return dict(sorted(c.items()))


def _anchor(manifest_dir: Path, export: str) -> dict[str, Any]:
    """Pin the canonical text: extraction meta -> quality manifest -> per-letter hashes."""
    quality = manifest_dir / f"extraction-{export}.jsonl"
    meta_path = manifest_dir / f"extraction-{export}.meta.json"
    meta = ExtractionMeta.model_validate_json(meta_path.read_text("utf-8"))
    if meta.manifest_sha256 != sha256_file(quality):
        raise FreezeError(
            f"{meta_path.name} pins quality manifest {meta.manifest_sha256}, but "
            f"{quality.name} hashes to {sha256_file(quality)}; the extraction changed"
        )
    pairs = sorted(committed_text_hashes(manifest_dir, export).items())
    digest = hashlib.sha256("\n".join(f"{i} {h}" for i, h in pairs).encode()).hexdigest()
    return {
        "letters_extractor_version": meta.letters_extractor_version,
        "extraction_meta_sha256": sha256_file(meta_path),
        "extraction_manifest_sha256": sha256_file(quality),
        "text_sha256_digest": digest,
        "letters_in_digest": len(pairs),
    }


ITEM = "item"
_FIELDS = (
    "span",
    "primary_category",
    "secondary_category",
    "unreadable",
    "references",
    "fda_requests",
    "note",
)
_LOG_FIELDS = {*_FIELDS, ITEM, "abstain_note"}


def _fmt(field: str, d: GoldDeficiency) -> str:
    """The value a log row's ``final_label`` must carry for a deficiency field."""
    if field == "span":
        return f"{d.span.start}:{d.span.end}"
    if field == "primary_category":
        return d.primary_category.value
    if field == "secondary_category":
        return d.secondary_category.value if d.secondary_category else ""
    if field == "unreadable":
        return str(d.unreadable).lower()
    if field == "references":
        return json.dumps([r.text for r in d.references], ensure_ascii=False)
    if field == "fda_requests":
        return json.dumps([f"{r.span.start}:{r.span.end}" for r in d.fda_requests])
    return d.note


def _same_json_list(field: str, final: str, expected: str) -> bool:
    """references and fda_requests labels are JSON lists: compare the values, not the spelling."""
    if field not in ("references", "fda_requests"):
        return False
    try:
        return bool(json.loads(final) == json.loads(expected))
    except ValueError:
        return False


def _diff_fields(a: GoldDeficiency, b: GoldDeficiency) -> list[str]:
    """Fields that differ, ignoring ``rejected_predictions`` (an import-computed audit field)."""
    out = [f for f in _FIELDS if getattr(a, f) != getattr(b, f)]
    if a.quote != b.quote and "span" not in out:
        out.append("span")
    return out


def _check_adjudication(
    a1: dict[str, GoldLetter],
    a2: dict[str, GoldLetter],
    adj: dict[str, GoldLetter],
    double: set[str],
    log: list[dict[str, str]],
    family_of: dict[str, str],
) -> dict[str, int]:
    """Per-ITEM adjudication check (D-016 item 8).

    Single letters must equal A1. For double letters, adjudicated deficiencies are matched to A1's
    by span IoU >= 0.5; every differing field of a matched pair needs a log row (item_id = A1's
    ``<letter>#dN``, field = codebook field name); every unmatched adjudicated deficiency (item_id
    = ``<letter>#A2:dN`` when it matches an A2 item, else ``<letter>#new<k>``) and every
    unmatched A1 one (A1's id) needs a row with field ``item``; every disagreement
    ``compute_agreement`` finds needs a row; a row is accepted only if one of those requires
    it, its item exists, and its ``final_label`` equals the adjudicated value.
    """
    for lid, g in adj.items():
        if lid not in double and not _same_labels(g, a1[lid]):
            raise FreezeError(
                f"letter {lid}: not double-annotated, so the adjudicated labels must equal A1's"
            )
    if double:
        try:
            res = compute_agreement(
                [a1[i] for i in sorted(double)],
                [a2[i] for i in sorted(double)],
                family_of,
                n_resamples=2,
            )
        except AgreementError as exc:
            raise FreezeError(f"agreement could not be computed: {exc}") from exc
        disagree: set[str] = set()
        for d in res.disagreements:
            if d.item_a1:
                disagree.add(d.item_a1)
            elif d.item_a2:
                disagree.add(d.item_a2.replace("#d", "#A2:d"))
        disagree |= {*res.abstain_only_a1, *res.abstain_only_a2}
    else:
        disagree = set()

    required: dict[tuple[str, str], str] = {}  # (item_id, field) -> expected final_label
    state: dict[str, tuple[GoldDeficiency | None, str]] = {}  # item_id -> (adjudicated, state)
    for lid in sorted(double):
        d1, d2, da = a1[lid].deficiencies, a2[lid].deficiencies, adj[lid].deficiencies
        m1 = {i: j for i, j, _ in match_spans([d.span for d in da], [d.span for d in d1])}
        m2 = {i: j for i, j, _ in match_spans([d.span for d in da], [d.span for d in d2])}
        k = 0
        for i in range(1, len(d1) + 1):
            state[f"{lid}#d{i}"] = (None, "removed")
        for j in range(1, len(d2) + 1):
            state[f"{lid}#A2:d{j}"] = (None, "removed")
        for ai, dd in enumerate(da):
            if ai in m2:
                state[f"{lid}#A2:d{m2[ai] + 1}"] = (dd, "kept" if ai in m1 else "added")
        for ai, dd in enumerate(da):
            if ai in m1:
                i1 = m1[ai]
                item = f"{lid}#d{i1 + 1}"
                state[item] = (dd, "kept")
                for f in _diff_fields(dd, d1[i1]):
                    required[(item, f)] = _fmt(f, dd)
            elif ai in m2:
                item = f"{lid}#A2:d{m2[ai] + 1}"
                state[item] = (dd, "added")
                required[(item, ITEM)] = "added"
            else:
                k += 1
                item = f"{lid}#new{k}"
                state[item] = (dd, "added")
                required[(item, ITEM)] = "added"
        for i in range(len(d1)):
            if i not in m1.values():
                required[(f"{lid}#d{i + 1}", ITEM)] = "removed"
        if adj[lid].abstain_note != a1[lid].abstain_note:
            required[(lid, "abstain_note")] = adj[lid].abstain_note or ""
    valid = {*state, *double}

    seen: set[tuple[str, str]] = set()
    for r in log:
        item, field, final = r["item_id"], r["field"], r["final_label"]
        if item not in valid:
            raise FreezeError(f"adjudication log row {item}: refers to no existing item")
        if field not in _LOG_FIELDS:
            raise FreezeError(
                f"adjudication log row {item}: unknown field {field!r}; use one of "
                f"{sorted(_LOG_FIELDS)}"
            )
        key = (item, field)
        if key not in required and item not in disagree:
            raise FreezeError(
                f"adjudication log row {item}/{field}: spurious; the adjudicated labels do not "
                "change this field and A1 and A2 do not disagree on this item"
            )
        if key in required:
            expected = required[key]
        elif (
            item in double
        ):  # a letter-level row (abstain disagreement): its only field is the note
            if field != "abstain_note":
                raise FreezeError(
                    f"adjudication log row {item}/{field}: a letter-level row can only carry "
                    "field 'abstain_note'"
                )
            expected = adj[item].abstain_note or ""
        elif field == ITEM:
            expected = state[item][1] if item in state else final
        elif (cur := state[item][0] if item in state else None) is not None:
            expected = _fmt(field, cur) if field in _FIELDS else final
        elif field in _FIELDS:
            raise FreezeError(
                f"adjudication log row {item}/{field}: the item was removed, so it has no "
                "adjudicated value; log it with field 'item' and final_label 'removed'"
            )
        else:
            expected = final
        if final != expected and not _same_json_list(field, final, expected):
            raise FreezeError(
                f"adjudication log row {item}/{field}: final_label {final!r} != adjudicated "
                f"value {expected!r}"
            )
        seen.add(key)
    unlogged = sorted(f"{i}/{f}" for i, f in required if (i, f) not in seen)
    if unlogged:
        raise FreezeError(
            f"adjudicated labels change A1 without a log row (item_id/field): {_ids(unlogged)}"
        )
    needed = {i for i in disagree if i in valid}
    missing = sorted(needed - {r["item_id"] for r in log})
    if missing:
        raise FreezeError(
            f"disagreements with no row in the adjudication log (item_id): {_ids(missing)}"
        )
    changed = {i.split("#", 1)[0] for i, _ in required}
    logged = {r["item_id"].split("#", 1)[0] for r in log}
    return {
        "single_annotated": sum(lid not in double for lid in adj),
        "double_agreed_no_log": sum(lid in double and lid not in logged for lid in adj),
        "double_via_log": sum(lid in double and lid in logged for lid in adj),
        "double_changed_from_a1": len(changed),
    }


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
    dev_gold: Path | None = None,
) -> dict[str, Any]:
    if not _VERSION.match(version):
        raise FreezeError(f"--version must look like v1 or v1.1, got {version!r}")
    final_dir = version_dir(out_dir, version)
    if final_dir.exists():
        raise FreezeError(f"version {version} is already frozen ({final_dir} exists); refusing")

    split = load_split(manifest_dir, export)
    dev, test = set(split["letter_ids"]["dev"]), set(split["letter_ids"]["test"])
    sp = sample_path(manifest_dir, export)
    if not sp.is_file():
        raise FreezeError(f"missing {sp}; run `crl-bench gold sample` first")
    try:
        sample = json.loads(sp.read_text("utf-8"))
    except ValueError as exc:
        raise FreezeError(f"{sp} is not valid JSON text: {exc}") from exc
    if sample["split_sha256"] != sha256_file(split_path(manifest_dir, export)):
        raise FreezeError("the gold sample was drawn from a different split manifest")
    in_sample, double = set(sample["letter_ids"]), set(sample["double_annotate"])
    if not in_sample <= test:
        raise FreezeError("the gold sample contains letters outside the test split")
    anchor = _anchor(manifest_dir, export)

    g1 = _load_gold(a1, "A1", "A1")
    g2 = _load_gold(a2, "A2", "A2") if a2 is not None else []
    gadj = _load_gold(adjudicated, "adjudicated", None)
    gdev = _load_gold(dev_gold, "dev gold", None) if dev_gold is not None else []
    for golds, label in ((g1, "A1"), (g2, "A2"), (gadj, "adjudicated")):
        in_dev = sorted(g.letter_id for g in golds if g.letter_id in dev)
        if in_dev:
            raise FreezeError(f"{label}: dev letters must not be in the test gold: {_ids(in_dev)}")
        outside = sorted(g.letter_id for g in golds if g.letter_id not in in_sample)
        if outside:
            raise FreezeError(f"{label}: letters outside the gold sample: {_ids(outside)}")
    not_dev = sorted(g.letter_id for g in gdev if g.letter_id not in dev)
    if not_dev:
        raise FreezeError(f"dev gold: letters not in the dev split: {_ids(not_dev)}")
    both = sorted({g.letter_id for g in gdev} & {g.letter_id for g in gadj})
    if both:
        raise FreezeError(f"dev gold and test gold share letters: {_ids(both)}")
    for golds, label, want in ((g1, "A1", in_sample), (gadj, "adjudicated", in_sample)):
        gone = sorted(want - {g.letter_id for g in golds})
        if gone:
            raise FreezeError(f"{label} is missing sample letters: {_ids(gone)}")
    if {g.letter_id for g in g2} != double:
        raise FreezeError(
            "A2 must hold exactly the double-annotation list; "
            f"missing {_ids(sorted(double - {g.letter_id for g in g2}))}, "
            f"not on the list {_ids(sorted({g.letter_id for g in g2} - double))}"
        )

    needed = {g.letter_id for g in (*g1, *g2, *gadj, *gdev)}
    canonical = load_canonical(manifest_dir, interim_dir, export, needed)
    for golds, label in ((g1, "A1"), (g2, "A2"), (gadj, "adjudicated"), (gdev, "dev gold")):
        _check_text(golds, label, canonical)
    stale = sorted(
        i
        for i, c in canonical.items()
        if c.letter.extractor_version != anchor["letters_extractor_version"]
    )
    if stale:
        raise FreezeError(
            f"extracted rows {_ids(stale)} were made by a different extractor than the committed "
            f"meta ({anchor['letters_extractor_version']}); re-run `crl-bench extract letters`"
        )

    log = read_adjudication_log(adjudication_log)
    book = codebook_version(codebook)
    wrong_version = sorted({r["codebook_version"].lstrip("v") for r in log} - {book})
    if wrong_version:
        raise FreezeError(
            f"adjudication log codebook_version {wrong_version} must equal the codebook's {book}"
        )
    family_of = {lt.letter_id: lt.family_id for lt in load_split_letters(manifest_dir, export)}
    counts = _check_adjudication(
        {g.letter_id: g for g in g1},
        {g.letter_id: g for g in g2},
        {g.letter_id: g for g in gadj},
        double,
        log,
        family_of,
    )

    inputs = {
        "a1": sha256_file(a1),
        **({"a2": sha256_file(a2)} if a2 is not None else {}),
        "adjudicated": sha256_file(adjudicated),
        **({"dev_gold": sha256_file(dev_gold)} if dev_gold is not None else {}),
        "adjudication_log": sha256_file(adjudication_log),
        "split_manifest": sha256_file(split_path(manifest_dir, export)),
        "sample_manifest": sha256_file(sp),
        "codebook": sha256_file(codebook),
    }
    meta: dict[str, Any] = {
        "version": version,
        "export": export,
        "codebook_version": book,
        "annotator_aliases": sorted({g.annotator for g in (*g1, *g2, *gdev)}),
        "anchor": anchor,
        "sample_sha256": inputs["sample_manifest"],
        "split_sha256": inputs["split_manifest"],
        "inputs_sha256": inputs,
        "outputs_sha256": {
            "test": inputs["adjudicated"],
            **({"dev": inputs["dev_gold"]} if dev_gold is not None else {}),
        },
        "counts": {
            "test_gold_letters": len(gadj),
            "dev_gold_letters": len(gdev),
            "sample_letters": len(in_sample),
            "double_letters": len(double),
            "test_letters_not_in_sample": len(test - in_sample),
            "test_deficiencies": sum(len(g.deficiencies) for g in gadj),
            "test_deficiencies_by_primary_category": _category_counts(gadj),
            "dev_deficiencies_by_primary_category": _category_counts(gdev),
        },
        "adjudication": {
            **counts,
            "log_rows": len(log),
            "log_rows_by_decided_by": dict(sorted(Counter(r["decided_by"] for r in log).items())),
        },
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=out_dir, prefix=f".freeze-{version}-"))
    try:
        (tmp / "pre-adjudication").mkdir()
        atomic_write_bytes(tmp / "pre-adjudication" / "A1.jsonl", a1.read_bytes())
        if a2 is not None:
            atomic_write_bytes(tmp / "pre-adjudication" / "A2.jsonl", a2.read_bytes())
        atomic_write_bytes(tmp / f"gold-{version}-test.jsonl", adjudicated.read_bytes())
        if dev_gold is not None:
            atomic_write_bytes(tmp / f"gold-{version}-dev.jsonl", dev_gold.read_bytes())
        atomic_write_bytes(
            tmp / f"gold-{version}.meta.json",
            (json.dumps(meta, indent=1, sort_keys=True) + "\n").encode(),
        )
        tmp.chmod(0o755)  # mkdtemp makes 0700; the published version dir is a normal directory
        (tmp / "pre-adjudication").chmod(0o755)
        tmp.rename(final_dir)  # one rename publishes every output at once
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return meta


def freeze_silver(
    *,
    silver: Path,
    check_a1: Path,
    check_a2: Path,
    check_report: Path,
    version: str,
    out_dir: Path,
    manifest_dir: Path,
    interim_dir: Path,
    export: str,
    codebook: Path,
    dev_gold: Path | None = None,
) -> dict[str, Any]:
    """Freeze AI-assisted silver labels (D-024). Final test labels = the silver file; there is no
    A1/A2/adjudication requirement. The two check imports and the check report are recorded, not
    applied: no correction changes a silver label. Same layout, version rules and tag mechanics
    (``gold-<v>``) as ``freeze``; the meta states ``label_source: "ai_assisted_silver"`` (human
    check files A1/A2) or ``"ai_only_silver"`` (blind AI check files AI1/AI2; D-024 amendment)."""
    if not _VERSION.match(version):
        raise FreezeError(f"--version must look like v1 or v1.1, got {version!r}")
    final_dir = version_dir(out_dir, version)
    if final_dir.exists():
        raise FreezeError(f"version {version} is already frozen ({final_dir} exists); refusing")
    split = load_split(manifest_dir, export)
    dev, test = set(split["letter_ids"]["dev"]), set(split["letter_ids"]["test"])
    sp = sample_path(manifest_dir, export)
    if not sp.is_file():
        raise FreezeError(f"missing {sp}; run `crl-bench gold sample` first")
    sample = json.loads(sp.read_text("utf-8"))
    if sample["split_sha256"] != sha256_file(split_path(manifest_dir, export)):
        raise FreezeError("the gold sample was drawn from a different split manifest")
    in_sample = set(sample["letter_ids"])
    if not in_sample <= test:
        raise FreezeError("the gold sample contains letters outside the test split")
    try:
        check = load_check(manifest_dir, export)
    except SilverError as exc:
        raise FreezeError(str(exc)) from exc
    check_set = set(check["letter_ids"])
    anchor = _anchor(manifest_dir, export)

    gs = _load_gold(silver, "silver", "SILVER")
    # Human check files (A1, A2) or blind AI re-annotation files (AI1, AI2; D-024 amendment).
    g1 = _load_gold(check_a1, "check 1", None)
    g2 = _load_gold(check_a2, "check 2", None)
    got = ({g.annotator for g in g1}, {g.annotator for g in g2})
    kind = next(
        (w for w in (HUMAN_CHECK, AI_CHECK) if got == ({w[0]}, {w[1]})),
        None,
    )
    if kind is None:
        raise FreezeError(
            "check files must be annotated A1 and A2 (human) or AI1 and AI2 (AI); got "
            f"{sorted(got[0])} and {sorted(got[1])}"
        )
    ai = kind == AI_CHECK
    gdev = _load_gold(dev_gold, "dev gold", None) if dev_gold is not None else []
    if {g.letter_id for g in gs} != in_sample:
        have = {g.letter_id for g in gs}
        raise FreezeError(
            "silver must hold exactly the gold sample; "
            f"missing {_ids(sorted(in_sample - have))}, "
            f"not in the sample {_ids(sorted(have - in_sample))}"
        )
    for golds, label in ((g1, "check 1"), (g2, "check 2")):
        if {g.letter_id for g in golds} != check_set:
            raise FreezeError(
                f"{label} must hold exactly the check sample ({len(check_set)} letters)"
            )
    not_dev = sorted(g.letter_id for g in gdev if g.letter_id not in dev)
    if not_dev:
        raise FreezeError(f"dev gold: letters not in the dev split: {_ids(not_dev)}")
    if not check_report.is_file():
        raise FreezeError(
            f"check report {check_report} does not exist; run `annotate silver-check`"
        )
    report_text = check_report.read_text("utf-8")
    for name, path in (("silver", silver), ("check 1", check_a1), ("check 2", check_a2)):
        if sha256_file(path) not in report_text:
            raise FreezeError(
                f"the check report was not made from this {name} file (sha256 absent)"
            )

    canonical = load_canonical(
        manifest_dir, interim_dir, export, {g.letter_id for g in (*gs, *g1, *g2, *gdev)}
    )
    for golds, label in ((gs, "silver"), (g1, "check 1"), (g2, "check 2"), (gdev, "dev gold")):
        _check_text(golds, label, canonical)
    stale = sorted(
        i
        for i, c in canonical.items()
        if c.letter.extractor_version != anchor["letters_extractor_version"]
    )
    if stale:
        raise FreezeError(
            f"extracted rows {_ids(stale)} were made by a different extractor than the committed "
            f"meta ({anchor['letters_extractor_version']}); re-run `crl-bench extract letters`"
        )
    inputs = {
        "silver": sha256_file(silver),
        "check_a1": sha256_file(check_a1),
        "check_a2": sha256_file(check_a2),
        "check_report": sha256_file(check_report),
        **({"dev_gold": sha256_file(dev_gold)} if dev_gold is not None else {}),
        "split_manifest": sha256_file(split_path(manifest_dir, export)),
        "sample_manifest": sha256_file(sp),
        "check_manifest": sha256_file(manifest_dir / f"silver-check-{export}.json"),
        "codebook": sha256_file(codebook),
    }
    meta: dict[str, Any] = {
        "version": version,
        "export": export,
        "label_source": LABEL_SOURCE_AI if ai else LABEL_SOURCE,
        "label_source_statement": f"Labels: {LABELS_LINE_AI if ai else LABELS_LINE}",
        "decision": "D-024 amendment" if ai else "D-024",
        "codebook_version": codebook_version(codebook),
        "annotator_aliases": sorted({g.annotator for g in (*gs, *g1, *g2, *gdev)}),
        "anchor": anchor,
        "sample_sha256": inputs["sample_manifest"],
        "split_sha256": inputs["split_manifest"],
        "check_report_sha256": inputs["check_report"],
        "inputs_sha256": inputs,
        "outputs_sha256": {
            "test": inputs["silver"],
            **({"dev": inputs["dev_gold"]} if dev_gold is not None else {}),
        },
        "counts": {
            "test_gold_letters": len(gs),
            "dev_gold_letters": len(gdev),
            "sample_letters": len(in_sample),
            "check_letters": len(check_set),
            "test_letters_not_in_sample": len(test - in_sample),
            "test_deficiencies": sum(len(g.deficiencies) for g in gs),
            "test_deficiencies_by_primary_category": _category_counts(gs),
            "dev_deficiencies_by_primary_category": _category_counts(gdev),
        },
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=out_dir, prefix=f".freeze-{version}-"))
    try:
        (tmp / "check").mkdir()
        atomic_write_bytes(tmp / "check" / f"{kind[0]}.jsonl", check_a1.read_bytes())
        atomic_write_bytes(tmp / "check" / f"{kind[1]}.jsonl", check_a2.read_bytes())
        atomic_write_bytes(tmp / "check" / "silver-check.md", check_report.read_bytes())
        atomic_write_bytes(tmp / f"gold-{version}-test.jsonl", silver.read_bytes())
        if dev_gold is not None:
            atomic_write_bytes(tmp / f"gold-{version}-dev.jsonl", dev_gold.read_bytes())
        atomic_write_bytes(
            tmp / f"gold-{version}.meta.json",
            (json.dumps(meta, indent=1, sort_keys=True) + "\n").encode(),
        )
        tmp.chmod(0o755)
        (tmp / "check").chmod(0o755)
        tmp.rename(final_dir)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return meta


_HUMAN_ANNOTATORS = frozenset({"A1", "A2"})
_AI_ANNOTATORS = frozenset({"SILVER", "AI1", "AI2"})


def labels_line(golds: Iterable[GoldLetter], version_meta: dict[str, Any] | None = None) -> str:
    """The label-source statement a score report header prints; AI labels are never called human.

    A frozen meta decides first. Without one the annotators decide: A1/A2 only is human gold
    (D-016); SILVER, AI1 and AI2 only is AI-only silver (D-024a); a mix is refused."""
    source = (version_meta or {}).get("label_source")
    if source == LABEL_SOURCE_AI:
        return f"Labels: {LABELS_LINE_AI}"
    if source == LABEL_SOURCE:
        return f"Labels: {LABELS_LINE}"
    found = {g.annotator for g in golds}
    humans, machines = found & _HUMAN_ANNOTATORS, found & _AI_ANNOTATORS
    if humans and machines:
        raise GoldError(
            f"gold mixes human and AI annotators: {sorted(found)}; "
            "a score report cannot name one label source"
        )
    if machines:
        return f"Labels: {LABELS_LINE_AI}"
    return "Labels: human gold (A1/A2, adjudicated; D-016)"


def frozen_meta(version: str, gold_dir: Path = Path("data/gold")) -> dict[str, Any] | None:
    """The frozen meta of ``version`` (None when unreadable; ``load_gold`` reports that)."""
    try:
        data = json.loads(
            (version_dir(gold_dir, version) / f"gold-{version}.meta.json").read_text("utf-8")
        )
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


class GoldError(ValueError):
    pass


def load_gold(
    version: str, split: str, *, gold_dir: Path = Path("data/gold"), manifest_dir: Path
) -> list[GoldLetter]:
    """Frozen gold of one split (``test`` or ``dev``); there is no combined view.

    Re-checks that the file is the one frozen (sha), that the split manifest still hashes to the
    value in the meta, and that every letter id belongs to that split.
    """
    if split not in ("test", "dev"):
        raise GoldError(f"split must be 'test' or 'dev', got {split!r}; there is no 'all'")
    vdir = version_dir(gold_dir, version)
    meta = json.loads((vdir / f"gold-{version}.meta.json").read_text("utf-8"))
    path = vdir / f"gold-{version}-{split}.jsonl"
    if not path.is_file():
        raise GoldError(f"{path} does not exist")
    if sha256_file(path) != meta["outputs_sha256"].get(split):
        raise GoldError(f"{path.name} does not match the sha frozen in the meta")
    sp = split_path(manifest_dir, meta["export"])
    if sha256_file(sp) != meta["split_sha256"]:
        raise GoldError(f"{sp.name} changed since the freeze; the split is part of the gold")
    allowed = set(load_split(manifest_dir, meta["export"])["letter_ids"][split])
    golds = _load_gold(path, f"gold {split}", None)
    stray = sorted(g.letter_id for g in golds if g.letter_id not in allowed)
    if stray:
        raise GoldError(f"{path.name}: letters not in the {split} split: {stray}")
    return golds
