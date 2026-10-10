"""Gold freeze: validate annotator files and the adjudicated set, then write the frozen gold.

Refuses (nothing written) unless all of these hold (D-016):

* every file passes the GoldLetter schema; each letter's ``text_sha256`` equals the canonical
  letter's (which is itself anchored to the committed extraction manifest); every deficiency and
  FDA-request span matches its quote in the canonical text;
* the canonical-text anchor is intact: the extraction meta pins the quality manifest, and the
  extracted rows carry the meta's extractor version;
* the gold sample was drawn from this split (sha) and every sample letter is in A1 and in the
  adjudicated file; nothing outside the sample is (A1, A2, adjudicated); A2 is exactly the double
  list; the adjudicated file is test-only;
* for each double letter, every disagreement ``compute_agreement`` finds has a row in the
  adjudication log; wherever there are no log rows (agreed double letters, single letters) the
  adjudicated labels equal A1's; the log parses with the codebook header and its
  ``codebook_version`` equals the codebook's;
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
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from crl_bench.annotation.sample import sample_path
from crl_bench.annotation.split import load_split, load_split_letters, split_path
from crl_bench.annotation.tasks import CanonicalLetter, committed_text_hashes, load_canonical
from crl_bench.evaluation.agreement import AgreementError, compute_agreement
from crl_bench.hashing import sha256_file
from crl_bench.io import atomic_write_bytes
from crl_bench.schemas import ExtractionMeta, GoldLetter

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
    dup = sorted(i for i, c in Counter(g.letter_id for g in out).items() if c > 1)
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


def _log_letters(log: list[dict[str, str]]) -> set[str]:
    return {r["item_id"].split("#", 1)[0] for r in log}


def _check_adjudication(
    a1: dict[str, GoldLetter],
    a2: dict[str, GoldLetter],
    adj: dict[str, GoldLetter],
    double: set[str],
    log: list[dict[str, str]],
    family_of: dict[str, str],
) -> dict[str, int]:
    logged_items = {r["item_id"] for r in log}
    logged_letters = _log_letters(log)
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
        missing = sorted(
            {
                item
                for d in res.disagreements
                for item in [d.item_a1 or d.item_a2]
                if item is not None and item not in logged_items
            }
            | {
                lid
                for lid in (*res.abstain_only_a1, *res.abstain_only_a2)
                if lid not in logged_items
            }
        )
        if missing:
            raise FreezeError(
                f"disagreements with no row in the adjudication log (item_id): {missing}"
            )
    via_log = agreed = single = 0
    for lid, g in adj.items():
        if lid in logged_letters and lid in double:
            via_log += 1
            continue
        if not _same_labels(g, a1[lid]):
            raise FreezeError(
                f"letter {lid}: adjudicated labels differ from A1 but the adjudication log has "
                "no row for it; every change needs a decision"
            )
        if lid in double:
            agreed += 1
        else:
            single += 1
    return {"single_annotated": single, "double_agreed_no_log": agreed, "double_via_log": via_log}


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
    test_path = out_dir / f"gold-{version}-test.jsonl"
    dev_out = out_dir / f"gold-{version}-dev.jsonl"
    meta_path = out_dir / f"gold-{version}.meta.json"
    pre_dir = out_dir / "pre-adjudication" / version
    existing = [p for p in (test_path, dev_out, meta_path, pre_dir) if p.exists()]
    if existing:
        raise FreezeError(f"version {version} is already frozen ({existing[0]} exists); refusing")

    split = load_split(manifest_dir, export)
    dev, test = set(split["letter_ids"]["dev"]), set(split["letter_ids"]["test"])
    sp = sample_path(manifest_dir, export)
    if not sp.is_file():
        raise FreezeError(f"missing {sp}; run `crl-bench gold sample` first")
    sample = json.loads(sp.read_text("utf-8"))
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
            raise FreezeError(f"{label}: dev letters must not be in the test gold: {in_dev}")
        outside = sorted(g.letter_id for g in golds if g.letter_id not in in_sample)
        if outside:
            raise FreezeError(f"{label}: letters outside the gold sample: {outside}")
    not_dev = sorted(g.letter_id for g in gdev if g.letter_id not in dev)
    if not_dev:
        raise FreezeError(f"dev gold: letters not in the dev split: {not_dev}")
    both = sorted({g.letter_id for g in gdev} & {g.letter_id for g in gadj})
    if both:
        raise FreezeError(f"dev gold and test gold share letters: {both}")
    for golds, label, want in ((g1, "A1", in_sample), (gadj, "adjudicated", in_sample)):
        gone = sorted(want - {g.letter_id for g in golds})
        if gone:
            raise FreezeError(f"{label} is missing sample letters: {gone}")
    if {g.letter_id for g in g2} != double:
        raise FreezeError(
            "A2 must hold exactly the double-annotation list; "
            f"missing {sorted(double - {g.letter_id for g in g2})}, "
            f"not on the list {sorted({g.letter_id for g in g2} - double)}"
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
            f"extracted rows {stale} were made by a different extractor than the committed "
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
        (tmp / "pre" / version).mkdir(parents=True)
        atomic_write_bytes(tmp / "pre" / version / "A1.jsonl", a1.read_bytes())
        if a2 is not None:
            atomic_write_bytes(tmp / "pre" / version / "A2.jsonl", a2.read_bytes())
        atomic_write_bytes(tmp / test_path.name, adjudicated.read_bytes())
        if dev_gold is not None:
            atomic_write_bytes(tmp / dev_out.name, dev_gold.read_bytes())
        atomic_write_bytes(
            tmp / meta_path.name, (json.dumps(meta, indent=1, sort_keys=True) + "\n").encode()
        )
        (out_dir / "pre-adjudication").mkdir(exist_ok=True)
        (tmp / "pre" / version).rename(pre_dir)
        for p in (test_path, dev_out, meta_path):
            if (tmp / p.name).exists():
                (tmp / p.name).rename(p)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return meta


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
    meta = json.loads((gold_dir / f"gold-{version}.meta.json").read_text("utf-8"))
    path = gold_dir / f"gold-{version}-{split}.jsonl"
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
