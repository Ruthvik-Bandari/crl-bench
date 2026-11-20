"""The 60-plan human audit of T4 remediation plans (proposal section 5.3): sampling, the
blinded rater files, validation and the agreement and verifier-validation statistics.

Blindness (C-11). Raters see only ``audit-01``... ids, passages in a per-plan display
permutation, and no model, condition, trial, stratum or verifier flag. The only id-to-cell map is
the git-ignored key file; the committed manifest holds audit ids, aggregate strata counts, the
double list and the shas, and nothing that links an audit id to a condition or stratum.

The audit validates the verifier threshold; it never changes it (X1, D-007): the human
``unsupported_claim`` flag is compared with the verifier's flag at the locked tau and across tau.
"""

from __future__ import annotations

import csv
import io
import math
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Final, Literal

from pydantic import ValidationError

from crl_bench.hashing import sha256_text
from crl_bench.io import atomic_write_text
from crl_bench.schemas import NonEmptyStr, Sha256, _Model

PLAN_VALUES: Final = ("yes", "partly", "no")
FLAG_VALUES: Final = ("true", "false")
PLAN_COLUMNS: Final = ("audit_id", "addresses", "correct_under_cited", "actionable")
ACTION_COLUMNS: Final = ("audit_id", "action_idx", "unsupported_claim", "incorrect_claim")
PLAN_QUESTIONS: Final = ("addresses", "correct_under_cited", "actionable")
ACTION_FLAGS: Final = ("unsupported_claim", "incorrect_claim")
DEFAULT_SEED: Final = 20261013
DEFAULT_N: Final = 60
DEFAULT_DOUBLE: Final = 20
VERSION: Final = "v1"


class AuditError(ValueError):
    """The audit cannot be drawn, exported, imported or reported."""


@dataclass(frozen=True)
class AuditCandidate:
    cache_key: str
    model: str
    condition: str
    item_id: str
    letter_id: str
    family_id: str
    n_actions: int

    @property
    def stratum(self) -> str:
        return f"{self.model}/{self.condition}"


class KeyEntry(_Model):
    cache_key: Sha256
    model: NonEmptyStr
    condition: NonEmptyStr
    item_id: NonEmptyStr
    letter_id: NonEmptyStr
    family_id: NonEmptyStr
    n_actions: int


class AuditKey(_Model):
    """Git-ignored: the only map from an audit id to its run, model and condition."""

    entries: dict[str, KeyEntry]


class AuditManifest(_Model):
    """Committed, text-free, and deliberately without any audit-id-to-stratum link."""

    version: NonEmptyStr
    matrix: NonEmptyStr
    seed: int
    n: int
    n_double: int
    strata_counts: dict[str, int]  # aggregate: plans per model/condition stratum
    audit_ids: list[NonEmptyStr]
    double: list[NonEmptyStr]  # the plans rater 2 also labels
    key_sha256: Sha256
    lock_sha256: Sha256
    source_cells_sha256: Sha256
    display_order: NonEmptyStr  # how passages are permuted for display (reproducible)


def manifest_path(manifest_dir: Path) -> Path:
    return manifest_dir / f"audit-{VERSION}.json"


def key_path(annotation_dir: Path) -> Path:
    return annotation_dir / "audit" / f"key-{VERSION}.json"


def packet_path(annotation_dir: Path, rater: str) -> Path:
    return annotation_dir / "audit" / f"packet-{rater}.md"


def plans_sheet(annotation_dir: Path, rater: str) -> Path:
    return annotation_dir / f"audit-plans-{rater}.csv"


def actions_sheet(annotation_dir: Path, rater: str) -> Path:
    return annotation_dir / f"audit-actions-{rater}.csv"


def _rng(seed: str) -> random.Random:
    return random.Random(seed)  # noqa: S311  (reproducible sampling, not security)


# --- drawing ---------------------------------------------------------------------------------


def _equal_quota(avail: Mapping[str, int], n: int) -> dict[str, int]:
    """Equal shares by largest remainder, a stratum capped at what it has; the surplus of a
    short stratum goes to the others."""
    quota = dict.fromkeys(avail, 0)
    open_ = sorted(avail)
    left = n
    while left > 0 and open_:
        share, extra = divmod(left, len(open_))
        for i, s in enumerate(open_):
            quota[s] += min(share + (1 if i < extra else 0), avail[s] - quota[s])
        left = n - sum(quota.values())
        open_ = [s for s in open_ if quota[s] < avail[s]]
        if left > 0 and not open_:
            raise AuditError(f"only {sum(quota.values())} eligible plans for {n}")
    return quota


def _one_per_family(cands: Sequence[AuditCandidate], k: int, seed: str) -> list[AuditCandidate]:
    """``k`` plans, at most one per family until every family has had one (seeded)."""
    by_fam: dict[str, list[AuditCandidate]] = defaultdict(list)
    for c in sorted(cands, key=lambda c: c.cache_key):
        by_fam[c.family_id].append(c)
    fams = sorted(by_fam)
    _rng(f"{seed}:families").shuffle(fams)
    for f in fams:
        _rng(f"{seed}:items:{f}").shuffle(by_fam[f])
    out: list[AuditCandidate] = []
    rnd = 0
    while len(out) < k:
        took = False
        for f in fams:
            if len(by_fam[f]) > rnd and len(out) < k:
                out.append(by_fam[f][rnd])
                took = True
        if not took:
            raise AuditError("not enough plans in a stratum")
        rnd += 1
    return out


def draw_audit(
    cands: Sequence[AuditCandidate], n: int, double: int, seed: int
) -> tuple[dict[str, AuditCandidate], list[str]]:
    """(audit id -> candidate, the double list of audit ids). Equal allocation over the
    model x condition strata, one plan per family before any repeats, ids from a seeded
    shuffle across strata, the double list proportional per stratum."""
    strata: dict[str, list[AuditCandidate]] = defaultdict(list)
    for c in cands:
        strata[c.stratum].append(c)
    if not strata:
        raise AuditError("no eligible plans")
    quota = _equal_quota({s: len(v) for s, v in strata.items()}, n)
    chosen: list[AuditCandidate] = []
    for s in sorted(strata):
        chosen += _one_per_family(strata[s], quota[s], f"{seed}:{s}")
    order = sorted(chosen, key=lambda c: c.cache_key)
    _rng(f"{seed}:ids").shuffle(order)
    width = max(2, len(str(n)))
    ids = {f"audit-{i:0{width}d}": c for i, c in enumerate(order, 1)}
    counts = {s: sum(c.stratum == s for c in chosen) for s in sorted(strata)}
    share = {s: k * double / n for s, k in counts.items()}
    take = {s: math.floor(v) for s, v in share.items()}
    for s in sorted(share, key=lambda s: (-(share[s] - take[s]), s))[: double - sum(take.values())]:
        take[s] += 1
    dbl: list[str] = []
    for s in sorted(counts):
        members = sorted(a for a, c in ids.items() if c.stratum == s)
        dbl += _rng(f"{seed}:double:{s}").sample(members, take[s])
    return ids, sorted(dbl)


def display_permutation(passage_ids: Sequence[str], seed: int, audit_id: str) -> list[str]:
    """The passages in a per-plan display order: the same seeded rule for every plan, so
    neither a passage's rank nor an inserted gold passage's position can reveal the condition."""
    out = list(passage_ids)
    _rng(f"{seed}:display:{audit_id}").shuffle(out)
    return out


def packet_order(ids: Sequence[str], key: AuditKey, seed: int, attempts: int = 200) -> list[str]:
    """The plans in packet order: sorted, then seeded re-shuffles (bounded, deterministic) until
    no two plans of one deficiency item sit next to each other; the best attempt if that is
    impossible."""
    base = sorted(ids)

    def clashes(order: Sequence[str]) -> int:
        return sum(key.entries[a].item_id == key.entries[b].item_id for a, b in pairwise(order))

    best, best_clashes = base, clashes(base)
    for attempt in range(attempts):
        if best_clashes == 0:
            break
        cand = list(base)
        _rng(f"{seed}:packet:{attempt}").shuffle(cand)
        c = clashes(cand)
        if c < best_clashes:
            best, best_clashes = cand, c
    return best


def source_sha(cache_keys: Sequence[str]) -> str:
    return sha256_text("\n".join(sorted(set(cache_keys))))


# --- sheets ----------------------------------------------------------------------------------


def write_sheet(
    path: Path, columns: Sequence[str], keys: Sequence[tuple[str, ...]], n_key: int
) -> None:
    """Blank rows for ``keys`` (the first ``n_key`` columns); values typed earlier are kept."""
    kept: dict[tuple[str, ...], list[str]] = {}
    if path.exists():
        with path.open(encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                vals = [row.get(c, "") for c in columns[n_key:]]
                if any(vals):
                    kept[tuple(row[c] for c in columns[:n_key])] = vals
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(columns)
    for k in sorted(keys):
        w.writerow([*k, *kept.get(k, [""] * (len(columns) - n_key))])
    atomic_write_text(path, buf.getvalue())


def read_sheet(path: Path, columns: Sequence[str]) -> list[dict[str, str]]:
    try:
        with path.open(encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            if tuple(reader.fieldnames or ()) != tuple(columns):
                raise AuditError(f"{path.name}: columns must be {list(columns)}")
            return [{k: v.strip() for k, v in r.items()} for r in reader]
    except FileNotFoundError:
        raise AuditError(f"{path}: no sheet; run `audit export` first") from None


def validate_plans(rows: Sequence[Mapping[str, str]], expected: Sequence[str], who: str) -> None:
    ids = [r["audit_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise AuditError(f"{who}: duplicate audit ids")
    missing, extra = sorted(set(expected) - set(ids)), sorted(set(ids) - set(expected))
    if missing or extra:
        raise AuditError(f"{who}: {len(missing)} plan(s) missing, {len(extra)} unexpected")
    bad = sum(r[q] not in PLAN_VALUES for r in rows for q in PLAN_QUESTIONS)
    if bad:
        raise AuditError(f"{who}: {bad} answer(s) outside {', '.join(PLAN_VALUES)}")


def validate_actions(
    rows: Sequence[Mapping[str, str]], expected: Sequence[tuple[str, int]], who: str
) -> None:
    try:
        got = [(r["audit_id"], int(r["action_idx"])) for r in rows]
    except ValueError:
        raise AuditError(f"{who}: action_idx must be an integer") from None
    if len(set(got)) != len(got):
        raise AuditError(f"{who}: duplicate action rows")
    missing, extra = set(expected) - set(got), set(got) - set(expected)
    if missing or extra:
        raise AuditError(f"{who}: {len(missing)} action row(s) missing, {len(extra)} unexpected")
    bad = sum(r[f] not in FLAG_VALUES for r in rows for f in ACTION_FLAGS)
    if bad:
        raise AuditError(f"{who}: {bad} flag(s) outside true/false")


def load_manifest(path: Path) -> AuditManifest:
    try:
        return AuditManifest.model_validate_json(path.read_text("utf-8"))
    except FileNotFoundError:
        raise AuditError(f"{path}: no audit draw; run `audit sample` first") from None
    except (OSError, ValueError, ValidationError):
        raise AuditError(f"{path}: unreadable audit manifest") from None


def load_key(path: Path, manifest: AuditManifest) -> AuditKey:
    """The key, checked against the sha the committed manifest holds."""
    from crl_bench.hashing import sha256_file

    try:
        actual = sha256_file(path)
    except FileNotFoundError:
        raise AuditError(f"{path}: no audit key (git-ignored; made by `audit sample`)") from None
    if actual != manifest.key_sha256:
        raise AuditError("the audit key does not match the manifest's key sha256")
    try:
        return AuditKey.model_validate_json(path.read_text("utf-8"))
    except (OSError, ValueError, ValidationError):
        raise AuditError(f"{path}: unreadable audit key") from None


# --- statistics ------------------------------------------------------------------------------


def bacc_and_kappa(pairs: Sequence[tuple[bool, bool]]) -> tuple[float | None, float | None]:
    """(balanced accuracy, Cohen's kappa) of predicted (second) against human (first) flags."""
    from crl_bench.evaluation.agreement import cohen_kappa

    pos = [p for h, p in pairs if h]
    neg = [p for h, p in pairs if not h]
    bacc = (
        None
        if not pos or not neg
        else (sum(pos) / len(pos) + sum(not p for p in neg) / len(neg)) / 2
    )
    return bacc, cohen_kappa(list(pairs)).kappa


Role = Literal["R1", "R2"]
