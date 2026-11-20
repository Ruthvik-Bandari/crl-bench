"""The gold sample: a seeded, family-whole, stratified subset of the TEST letters (D-016).

Annotating all test letters would be about 2.75x the proposal's workload, so the annotators label a
fixed sample. The sample is a prefix of a pre-drawn ``family_order``: per stratum the test
families are shuffled with the seed, and the strata are interleaved by largest remainder (each
step takes the stratum whose letter share is furthest behind), so every prefix keeps the stratum
proportions. ``--extend-to N`` appends further families from the same order and never redraws.

The double-annotation list is ``round(double_frac * sample letters)`` per stratum, drawn from the
SAMPLE with a seeded shuffle. On an extension the existing double letters are kept and only the
shortfall is drawn from the new letters. Letters outside the sample are ``test-unannotated``.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from crl_bench.annotation.presegment import presegment
from crl_bench.annotation.split import (
    SPLIT_DEFAULT_SEED,
    SplitError,
    SplitLetter,
    load_split,
    load_split_letters,
    split_path,
    stratum_key,
)
from crl_bench.annotation.tasks import load_canonical
from crl_bench.hashing import sha256_file
from crl_bench.io import atomic_write_text

SPLIT_NAMES = ("dev", "test", "sample", "double")


def sample_path(manifest_dir: Path, export: str) -> Path:
    return manifest_dir / f"gold-sample-{export}.json"


def _count(n: int, frac: float) -> int:
    return int(n * frac + 0.5)


def family_order(
    test_letters: list[SplitLetter], seed: int
) -> tuple[list[str], dict[str, str], dict[str, list[str]]]:
    """(order, family -> stratum, family -> sorted letter ids) for the test families."""
    by_family: dict[str, list[SplitLetter]] = defaultdict(list)
    for lt in test_letters:
        by_family[lt.family_id].append(lt)
    strata: dict[str, list[str]] = defaultdict(list)
    stratum_of: dict[str, str] = {}
    for fam in sorted(by_family):
        counts: dict[str, int] = defaultdict(int)
        for lt in by_family[fam]:
            counts[stratum_key(lt.source_archive, lt.text_source)] += 1
        key = min(counts, key=lambda k: (-counts[k], k))
        stratum_of[fam] = key
        strata[key].append(fam)
    queues: dict[str, list[str]] = {}
    for key in sorted(strata):
        pool = list(strata[key])
        random.Random(f"{seed}/sample/families/{key}").shuffle(pool)  # noqa: S311 - sampling
        queues[key] = pool
    letters_of = {f: sorted(lt.letter_id for lt in ls) for f, ls in by_family.items()}
    weight = {k: sum(len(letters_of[f]) for f in v) for k, v in strata.items()}
    total = sum(weight.values())
    taken = dict.fromkeys(queues, 0)
    placed = 0
    order: list[str] = []
    while any(queues.values()):
        # largest remainder: the stratum whose letters taken fall furthest below its share of
        # the letters placed once its next family is added (large families wait their turn)
        def remainder(k: str) -> tuple[float, str]:
            size = len(letters_of[queues[k][0]])
            share = weight[k] / total
            return (share * (placed + size) - (taken[k] + size), k)  # noqa: B023

        key = max((k for k in sorted(queues) if queues[k]), key=remainder)
        fam = queues[key].pop(0)
        order.append(fam)
        taken[key] += len(letters_of[fam])
        placed += len(letters_of[fam])
    return order, stratum_of, letters_of


def _draw_double(
    sample_by_stratum: dict[str, list[str]],
    existing: list[str],
    double_frac: float,
    seed: int,
) -> list[str]:
    keep = set(existing)
    out = list(existing)
    for key in sorted(sample_by_stratum):
        letters = sample_by_stratum[key]
        need = _count(len(letters), double_frac) - sum(i in keep for i in letters)
        if need <= 0:
            continue
        pool = sorted(i for i in letters if i not in keep)
        random.Random(f"{seed}/sample/double/{key}/{len(keep)}").shuffle(pool)  # noqa: S311
        out += pool[:need]
    return out


def build_sample(
    test_letters: list[SplitLetter],
    *,
    export: str,
    seed: int,
    target_letters: int,
    double_frac: float,
    split_sha256: str,
    proposals: dict[str, int],
    previous: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not 0 <= double_frac <= 1:
        raise SplitError("--double-frac must be between 0 and 1")
    order, stratum_of, letters_of = family_order(test_letters, seed)
    n_total = sum(len(v) for v in letters_of.values())
    if target_letters > n_total:
        raise SplitError(f"--letters {target_letters} exceeds the {n_total} test letters")
    if previous is not None:
        n_prev = len(previous["sample_families"])
        if previous["family_order"] != order or previous["sample_families"] != order[:n_prev]:
            raise SplitError("the stored family_order or sample no longer matches this seed/split")
    sample: list[str] = []
    n = 0
    for fam in order:
        if n >= target_letters:
            break
        # stop on the prefix closest to the target (ties go to the smaller one)
        if n + len(letters_of[fam]) - target_letters > target_letters - n:
            break
        sample.append(fam)
        n += len(letters_of[fam])
    letter_ids = [i for fam in sample for i in letters_of[fam]]
    by_stratum: dict[str, list[str]] = defaultdict(list)
    for fam in sample:
        by_stratum[stratum_of[fam]] += letters_of[fam]
    double = _draw_double(
        by_stratum, list(previous["double_annotate"]) if previous else [], double_frac, seed
    )
    extensions: list[dict[str, Any]] = list(previous["extensions"]) if previous else []
    if previous is not None:
        extensions.append(
            {
                "from_letters": previous["counts"]["sample_letters"],
                "to_letters": len(letter_ids),
                "appended_families": sample[len(previous["sample_families"]) :],
            }
        )
    in_double = set(double)
    strata: dict[str, Any] = {}
    for key in sorted(set(stratum_of.values())):
        test_f = [f for f, k in stratum_of.items() if k == key]
        ids = by_stratum.get(key, [])
        strata[key] = {
            "test_families": len(test_f),
            "test_letters": sum(len(letters_of[f]) for f in test_f),
            "sample_families": sum(stratum_of[f] == key for f in sample),
            "sample_letters": len(ids),
            "double_letters": sum(i in in_double for i in ids),
            "presegment_proposals": sum(proposals.get(i, 0) for i in ids),
        }
    return {
        "export": export,
        "seed": seed,
        "split_sha256": split_sha256,
        "target_letters": target_letters,
        "double_frac": double_frac,
        "rule": "family-whole prefix of family_order (test families shuffled per stratum with "
        f"random.Random(f'{seed}/sample/families/<stratum>'), strata interleaved by largest "
        "remainder on letter shares), the prefix whose letter count is closest to target_letters "
        "(ties to the smaller); "
        "double_annotate = round(double_frac * sample letters) per stratum drawn from the sample "
        f"with random.Random(f'{seed}/sample/double/<stratum>/<kept>'); extension is append-only",
        "family_order": order,
        "sample_families": sample,
        "letter_ids": letter_ids,
        "double_annotate": sorted(double),
        "strata": strata,
        "counts": {
            "test_families": len(order),
            "test_letters": n_total,
            "sample_families": len(sample),
            "sample_letters": len(letter_ids),
            "double_annotate": len(double),
            "presegment_proposals": sum(proposals.get(i, 0) for i in letter_ids),
        },
        "extensions": extensions,
    }


def _dump(result: dict[str, Any]) -> str:
    return json.dumps(result, indent=1, sort_keys=True) + "\n"


def _draw(
    manifest_dir: Path,
    interim_dir: Path,
    export: str,
    split: dict[str, Any],
    test_letters: list[SplitLetter],
    letters: int,
    double_frac: float,
    seed: int,
    previous: dict[str, Any] | None = None,
) -> dict[str, Any]:
    split_sha = sha256_file(split_path(manifest_dir, export))
    if previous is not None and previous["split_sha256"] != split_sha:
        raise SplitError("the split manifest changed since the sample was drawn")
    test_ids = set(split["letter_ids"]["test"])
    canon = load_canonical(manifest_dir, interim_dir, export, test_ids)
    proposals = {i: len(presegment(c.letter.text)) for i, c in canon.items()}
    return build_sample(
        test_letters,
        export=export,
        seed=seed,
        target_letters=letters,
        double_frac=double_frac,
        split_sha256=split_sha,
        proposals=proposals,
        previous=previous,
    )


def write_sample(
    manifest_dir: Path,
    interim_dir: Path,
    export: str,
    *,
    letters: int,
    double_frac: float = 0.2,
    seed: int = SPLIT_DEFAULT_SEED,
    extend_to: int | None = None,
    force: bool = False,
) -> tuple[Path, dict[str, Any]]:
    split = load_split(manifest_dir, export)
    test_ids = set(split["letter_ids"]["test"])
    test_letters = [
        lt for lt in load_split_letters(manifest_dir, export) if lt.letter_id in test_ids
    ]
    path = sample_path(manifest_dir, export)
    previous = json.loads(path.read_text("utf-8")) if path.is_file() else None
    if extend_to is not None:
        if previous is None:
            raise SplitError(f"--extend-to needs an existing {path}; run `gold sample` first")
        if previous["seed"] != seed or previous["double_frac"] != double_frac:
            raise SplitError("--extend-to must use the stored seed and double-frac")
        have = previous["counts"]["sample_letters"]
        if extend_to <= have:
            raise SplitError(f"--extend-to {extend_to} is not above the current {have} letters")
        letters = extend_to
    elif previous is not None and not force:
        same_args = (
            previous["seed"] == seed
            and previous["target_letters"] == letters
            and previous["double_frac"] == double_frac
            and previous["split_sha256"] == sha256_file(split_path(manifest_dir, export))
        )
        # Different arguments refuse without reading data/interim (works on a clean clone);
        # identical arguments re-draw, so drifted inputs are caught rather than called unchanged.
        if same_args and _dump(
            _draw(
                manifest_dir, interim_dir, export, split, test_letters, letters, double_frac, seed
            )
        ) == path.read_text("utf-8"):
            return path, previous
        raise SplitError(
            f"{path} exists and differs from the sample these arguments produce; nothing was "
            "written. Use --extend-to N to grow it (append-only) or --force for a deliberate "
            "re-draw"
        )
    else:
        previous = None
    result = _draw(
        manifest_dir, interim_dir, export, split, test_letters, letters, double_frac, seed, previous
    )
    atomic_write_text(path, _dump(result))
    return path, result


def split_letter_ids(manifest_dir: Path, export: str, name: str) -> list[str]:
    """Letter ids of ``dev``, ``test``, ``sample`` or ``double`` in manifest order."""
    if name not in SPLIT_NAMES:
        raise SplitError(f"--split must be one of {', '.join(SPLIT_NAMES)}, got {name!r}")
    if name in ("dev", "test"):
        ids: list[str] = load_split(manifest_dir, export)["letter_ids"][name]
        return ids
    path = sample_path(manifest_dir, export)
    if not path.is_file():
        raise SplitError(f"missing {path}; run `crl-bench gold sample` first")
    data = json.loads(path.read_text("utf-8"))
    out: list[str] = data["letter_ids"] if name == "sample" else data["double_annotate"]
    return out
