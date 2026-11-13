"""The verifier dev set: a frozen sample of (action, claim) units, human labels, and the
threshold fitted on them (D-007: disjoint from the 60-plan audit and from test letters).

Pure logic and file formats; the orchestration is in ``cli_support``. Committed files are
text-free: unit ids, claim shas, chunk ids, labels. The rater packet (quotes, actions, claims,
passages) is git-ignored and carries no model, condition, trial, basis or score.

A unit is one claim of one action of one T4 RAG record, with at least one in-context citation,
from trials 0 and 1 of a dev-split run; at most 2 claims per (condition, item) (C-6). Unit id:
``<cache_key>:a<i>:c<j>``.

tau* (C-10): over the grid ``step .. 1-step`` the threshold that maximises balanced accuracy
(TPR + TNR) / 2 of ``score >= tau`` against the R1 label (supported = positive). Ties go to the
tau nearest 0.5, then the lower. ``unclear`` units are excluded and counted.
"""

from __future__ import annotations

import csv
import io
import json
import math
import random
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

from pydantic import ValidationError

from crl_bench.evaluation.agreement import BootstrapCI, cluster_bootstrap
from crl_bench.hashing import sha256_text
from crl_bench.io import atomic_write_text
from crl_bench.schemas import NonEmptyStr, Sha256, _Model

LABELS: Final = ("supported", "not_supported", "unclear")
RULES: Final = ("V1", "V2", "V3", "V4", "V5")
SHEET_COLUMNS: Final = ("unit_id", "label", "rule")
DEFAULT_SEED: Final = 20261012
FULL_N: Final = 200
OVERLAP_SHARE: Final = 0.2
MAX_CLAIMS_PER_ITEM: Final = 2
TRIALS: Final = (0, 1)
SMOKE_LABEL: Final = "v1-smoke"
FULL_LABEL: Final = "v1"


class DevsetError(ValueError):
    """The dev set cannot be drawn, read, labelled or used."""


class DevsetUnit(_Model):
    unit_id: NonEmptyStr
    item_id: NonEmptyStr  # the deficiency item (counts toward the 2-claim cap on extension)
    claim_sha256: Sha256
    cited_in_context: list[NonEmptyStr]
    stratum: NonEmptyStr  # "<condition>/<basis>"
    letter_id: NonEmptyStr
    family_id: NonEmptyStr


class DevsetManifest(_Model):
    label: NonEmptyStr
    matrix: NonEmptyStr
    model: NonEmptyStr
    seed: int
    requested_n: int
    n: int
    shortfall: int  # requested_n - n (a smoke draw records why it is short)
    source_cells_sha256: Sha256  # the cache keys of the records the units were drawn from
    salt_sha256: Sha256  # sha256 of the git-ignored salt that keys the rater id shuffle
    units: list[DevsetUnit]
    overlap: list[NonEmptyStr]  # unit ids the second rater also labels


@dataclass(frozen=True)
class Candidate:
    unit: DevsetUnit
    condition: str
    item_id: str

    @property
    def key(self) -> tuple[str, str]:
        return (self.condition, self.item_id)


def label_for(n: int) -> str:
    return FULL_LABEL if n >= FULL_N else SMOKE_LABEL


def manifest_path(manifest_dir: Path, label: str) -> Path:
    return manifest_dir / f"verifier-devset-{label}.json"


def lock_path(manifest_dir: Path, label: str) -> Path:
    return manifest_dir / f"verifier-threshold-{label}.json"


def sheet_path(annotation_dir: Path, label: str, rater: str) -> Path:
    """Keyed by dev set: labels typed for one draw can never leak into another's sheet."""
    return annotation_dir / f"verifier-dev-labels-{label}-{rater}.csv"


def packet_path(annotation_dir: Path, label: str, rater: str) -> Path:
    return annotation_dir / "verifier" / f"packet-{label}-{rater}.md"


# --- drawing ---------------------------------------------------------------------------------


def _rng(seed: str) -> random.Random:
    return random.Random(seed)  # noqa: S311  (reproducible sampling, not security)


def _largest_remainder(sizes: Mapping[str, int], need: int) -> dict[str, int]:
    total = sum(sizes.values())
    quota = {k: need * v / total for k, v in sizes.items()}
    out = {k: math.floor(q) for k, q in quota.items()}
    left = need - sum(out.values())
    for k in sorted(quota, key=lambda k: (-(quota[k] - out[k]), k))[:left]:
        out[k] += 1
    return out


def draw(
    candidates: Sequence[Candidate], n: int, seed: int, taken: Sequence[DevsetUnit] = ()
) -> list[Candidate]:
    """``n - len(taken)`` more units. Per (condition, item) at most 2 claims in all; strata by
    condition x basis, sized by largest remainder; seeded and independent of input order."""
    need = n - len(taken)
    if need <= 0:
        return []
    taken_ids = {u.unit_id for u in taken}
    used: dict[tuple[str, str], int] = defaultdict(int)
    for u in taken:  # earlier draws count even if their record is no longer a candidate
        used[(u.stratum.split("/", 1)[0], u.item_id)] += 1
    groups: dict[tuple[str, str], list[Candidate]] = defaultdict(list)
    for c in sorted(candidates, key=lambda c: c.unit.unit_id):
        if c.unit.unit_id not in taken_ids:
            groups[c.key].append(c)
    pool: list[Candidate] = []
    for key in sorted(groups):
        room = MAX_CLAIMS_PER_ITEM - used[key]
        items = groups[key]
        if room <= 0:
            continue
        if len(items) > room:
            items = sorted(
                _rng(f"{seed}:item:{key}").sample(items, room),
                key=lambda c: c.unit.unit_id,
            )
        pool += items
    if len(pool) < need:
        raise DevsetError(
            f"only {len(pool)} eligible units for the {need} still needed; lower --n "
            "(the manifest then records the shortfall)"
        )
    strata: dict[str, list[Candidate]] = defaultdict(list)
    for c in pool:
        strata[c.unit.stratum].append(c)
    quota = _largest_remainder({k: len(v) for k, v in strata.items()}, need)
    chosen: list[Candidate] = []
    for k in sorted(strata):
        chosen += _rng(f"{seed}:stratum:{k}").sample(strata[k], quota[k])
    return sorted(chosen, key=lambda c: c.unit.unit_id)


def salt_path(annotation_dir: Path, label: str) -> Path:
    return annotation_dir / "verifier" / f"salt-{label}.txt"


def load_salt(annotation_dir: Path, man: DevsetManifest) -> str:
    """The git-ignored salt behind the opaque ids; refuses when it is missing or is not the one
    the manifest committed (without it the id mapping cannot be reproduced)."""
    path = salt_path(annotation_dir, man.label)
    try:
        salt = path.read_text("utf-8").strip()
    except FileNotFoundError:
        raise DevsetError(
            f"{path}: no salt (git-ignored; made by `verify devset sample`)"
        ) from None
    if sha256_text(salt) != man.salt_sha256:
        raise DevsetError(f"{path.name} does not match the manifest's salt_sha256")
    return salt


def opaque_ids(man: DevsetManifest, rater: str, salt: str) -> dict[str, str]:
    """The rater's opaque id (``U001`` ...) -> unit id, from a seeded shuffle of the rater's
    units. Raters see only these ids: the unit id embeds a run cache key and the manifest names
    each unit's stratum (condition and basis), so neither may reach a rater (C-11). The shuffle is
    keyed by a git-ignored salt: the committed seed alone cannot reproduce the mapping."""
    ids = sorted(u.unit_id for u in man.units) if rater == "R1" else sorted(man.overlap)
    order = list(ids)
    _rng(f"{man.seed}:{salt}:order:{rater}").shuffle(order)
    return {f"U{n:03d}": uid for n, uid in enumerate(order, 1)}


def draw_overlap(unit_ids: Sequence[str], seed: int, tag: str) -> list[str]:
    k = math.ceil(OVERLAP_SHARE * len(unit_ids))
    return sorted(_rng(f"{seed}:overlap:{tag}").sample(sorted(unit_ids), k))


def source_sha(cache_keys: Sequence[str]) -> str:
    return sha256_text("\n".join(sorted(set(cache_keys))))


def render_manifest(m: DevsetManifest) -> str:
    return m.model_dump_json(indent=2) + "\n"


def load_manifest(path: Path) -> DevsetManifest:
    try:
        return DevsetManifest.model_validate_json(path.read_text("utf-8"))
    except FileNotFoundError:
        raise DevsetError(f"{path}: no such dev set; draw it with `verify devset sample`") from None
    except (OSError, ValueError, ValidationError) as exc:
        raise DevsetError(f"{path}: unreadable dev set manifest ({type(exc).__name__})") from None


def write_frozen(path: Path, text: str, what: str) -> Literal["wrote", "unchanged"]:
    """Never overwrite: identical bytes are a no-op, other bytes refuse."""
    if path.exists():
        if path.read_text("utf-8") == text:
            return "unchanged"
        raise DevsetError(f"{path.name} exists with other content; {what} is frozen")
    atomic_write_text(path, text)
    return "wrote"


# --- label sheets ----------------------------------------------------------------------------


def write_sheet(path: Path, unit_ids: Sequence[str]) -> None:
    """Blank labels; labels and rules already typed for a unit are kept on re-export."""
    kept: dict[str, tuple[str, str]] = {}
    if path.exists():
        with path.open(encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                if row.get("label"):
                    kept[row["unit_id"]] = (row["label"], row.get("rule", ""))
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(SHEET_COLUMNS)
    for u in sorted(unit_ids):
        label, rule = kept.get(u, ("", ""))
        w.writerow([u, label, rule])
    atomic_write_text(path, buf.getvalue())


def read_sheet(path: Path) -> dict[str, tuple[str, str]]:
    """unit id -> (label, rule); refuses a malformed sheet."""
    try:
        with path.open(encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            if tuple(reader.fieldnames or ()) != SHEET_COLUMNS:
                raise DevsetError(f"{path.name}: columns must be {list(SHEET_COLUMNS)}")
            rows = list(reader)
    except FileNotFoundError:
        raise DevsetError(f"{path}: no label sheet; run `verify devset export` first") from None
    out: dict[str, tuple[str, str]] = {}
    for r in rows:
        if r["unit_id"] in out:
            raise DevsetError(f"{path.name}: duplicate unit {r['unit_id']}")
        out[r["unit_id"]] = (r["label"].strip(), r["rule"].strip())
    return out


def validate_sheet(sheet: Mapping[str, tuple[str, str]], expected: Sequence[str], who: str) -> None:
    """Every expected unit present and nothing else; labels in the set; rules V1-V5 or blank."""
    missing = sorted(set(expected) - sheet.keys())
    extra = sorted(sheet.keys() - set(expected))
    if missing or extra:
        raise DevsetError(f"{who}: {len(missing)} unit(s) missing, {len(extra)} unexpected")
    bad = sorted(u for u, (lab, _) in sheet.items() if lab not in LABELS)
    if bad:
        raise DevsetError(f"{who}: {len(bad)} unit(s) without a valid label ({', '.join(LABELS)})")
    wrong = sorted(u for u, (_, rule) in sheet.items() if rule and rule not in RULES)
    if wrong:
        raise DevsetError(f"{who}: {len(wrong)} unit(s) with a rule outside {', '.join(RULES)}")
    no_v3 = sorted(u for u, (lab, rule) in sheet.items() if lab == "unclear" and rule != "V3")
    if no_v3:
        raise DevsetError(f"{who}: {len(no_v3)} unclear unit(s) without rule V3")


# --- tau* ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Scored:
    unit_id: str
    family: str
    score: float
    label: Literal["supported", "not_supported"]


def grid(step: float) -> list[float]:
    n = round(1 / step)
    return [round(i * step, 10) for i in range(1, n)]


def confusion(units: Sequence[Scored], tau: float) -> tuple[int, int, int, int]:
    """(tp, fp, tn, fn) of ``score >= tau`` against the label."""
    tp = sum(u.score >= tau and u.label == "supported" for u in units)
    fp = sum(u.score >= tau and u.label == "not_supported" for u in units)
    fn = sum(u.score < tau and u.label == "supported" for u in units)
    tn = sum(u.score < tau and u.label == "not_supported" for u in units)
    return tp, fp, tn, fn


def balanced_accuracy(units: Sequence[Scored], tau: float) -> float | None:
    tp, fp, tn, fn = confusion(units, tau)
    if tp + fn == 0 or tn + fp == 0:
        return None
    return (tp / (tp + fn) + tn / (tn + fp)) / 2


def _tie_key(t: float, b: float) -> tuple[float, float, float]:
    return (b, -round(abs(t - 0.5), 10), -t)


def fit_tau(units: Sequence[Scored], step: float) -> tuple[float, float]:
    """(tau*, BAcc at tau*). Ties: nearest 0.5, then the lower tau."""
    best: tuple[float, float] | None = None
    for t in grid(step):
        b = balanced_accuracy(units, t)
        if b is not None:
            b = round(b, 12)
        if b is None:
            raise DevsetError("both supported and not_supported labels are needed to fit tau")
        # round the distance: on the 0.01 grid 0.41 and 0.59 differ in the last float bits
        if best is None or _tie_key(t, b) > _tie_key(best[0], best[1]):
            best = (t, b)
    if best is None:
        raise DevsetError("empty threshold grid")
    return best


def bacc_ci(units: Sequence[Scored], tau: float, n_resamples: int) -> BootstrapCI:
    clusters: dict[str, list[Scored]] = defaultdict(list)
    for u in units:
        clusters[u.family].append(u)
    stat: Callable[[list[Scored]], float | None] = lambda us: balanced_accuracy(us, tau)  # noqa: E731
    return cluster_bootstrap(clusters, stat, n_resamples=n_resamples)


def sensitivity(
    units: Sequence[Scored], step: float = 0.05
) -> list[tuple[float, float | None, float | None, float | None, float]]:
    """(tau, BAcc, precision, recall, supported share) at each tau of a coarse grid."""
    rows = []
    for t in grid(step):
        tp, fp, _tn, fn = confusion(units, t)
        pos = tp + fp
        rows.append(
            (
                t,
                balanced_accuracy(units, t),
                tp / pos if pos else None,
                tp / (tp + fn) if tp + fn else None,
                sum(u.score >= t for u in units) / len(units),
            )
        )
    return rows


def render_json(obj: Mapping[str, object]) -> str:
    return json.dumps(obj, indent=2, sort_keys=True) + "\n"
