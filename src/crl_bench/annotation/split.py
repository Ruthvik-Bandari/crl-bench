"""Family-level dev/test split and the seeded double-annotation list (D-006, D-015 item 10).

Everything here is text-free: it reads the letters manifest, the extraction quality manifest and
the dev-families manifest, and writes ``split-<export>.json``.

Rules (controller ruling, PR 5 Task 4):

* Families listed in the dev-families manifest are always dev.
* The other included, usable letters are split by family, stratified by (source_archive x
  text_source) of each family's majority stratum (ties broken by the sorted stratum key). Within a
  stratum the families are sorted, shuffled with the seed, and ``round(n * test_frac)`` of them go
  to test. A family is never split across dev and test.
* The double-annotation list is ``round(n * double_frac)`` letters per stratum, drawn from TEST
  letters only (never dev, codebook section 6), with its own seeded shuffle.
"""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from crl_bench.hashing import sha256_file
from crl_bench.io import atomic_write_text
from crl_bench.schemas import ExtractionQuality, LetterRecord

SPLIT_DEFAULT_SEED = 20261010
SPLIT_NAMES = ("dev", "test", "double")


class SplitError(ValueError):
    pass


@dataclass(frozen=True)
class SplitLetter:
    letter_id: str
    family_id: str
    source_archive: str
    text_source: str


def stratum_key(archive: str, text_source: str) -> str:
    return f"{archive}/{text_source}"


def split_path(manifest_dir: Path, export: str) -> Path:
    return manifest_dir / f"split-{export}.json"


def load_split_letters(manifest_dir: Path, export: str) -> list[SplitLetter]:
    """Included letters whose extraction is usable, from the committed manifests."""
    quality = {
        q.letter_id: q
        for q in (
            ExtractionQuality.model_validate_json(x)
            for x in (manifest_dir / f"extraction-{export}.jsonl").read_text("utf-8").splitlines()
            if x
        )
    }
    out: list[SplitLetter] = []
    for line in (manifest_dir / f"openfda-crl-{export}.jsonl").read_text("utf-8").splitlines():
        rec = LetterRecord.model_validate_json(line)
        q = quality.get(rec.letter_id)
        if rec.exclusion is None and q is not None and q.usable:
            out.append(SplitLetter(rec.letter_id, rec.family_id, rec.source_archive, q.text_source))
    return sorted(out, key=lambda r: r.letter_id)


def _count(n: int, frac: float) -> int:
    return int(n * frac + 0.5)


def build_split(
    letters: list[SplitLetter],
    dev_family_ids: set[str],
    *,
    export: str,
    seed: int = SPLIT_DEFAULT_SEED,
    test_frac: float = 0.5,
    double_frac: float = 0.2,
) -> dict[str, Any]:
    if not (0 <= test_frac <= 1 and 0 <= double_frac <= 1):
        raise SplitError("--test-frac and --double-frac must be between 0 and 1")
    letters = sorted(letters, key=lambda r: r.letter_id)
    by_family: dict[str, list[SplitLetter]] = defaultdict(list)
    for lt in letters:
        by_family[lt.family_id].append(lt)
    unknown = sorted(dev_family_ids - by_family.keys())
    if unknown:
        raise SplitError(f"dev families not among the included usable letters: {unknown}")

    def family_stratum(fam: str) -> str:
        counts = Counter(stratum_key(lt.source_archive, lt.text_source) for lt in by_family[fam])
        return min(counts, key=lambda k: (-counts[k], k))  # majority, ties by sorted key

    strata_fams: dict[str, list[str]] = defaultdict(list)
    for fam in sorted(by_family):
        strata_fams[family_stratum(fam)].append(fam)

    rng = random.Random(f"{seed}/families")  # noqa: S311 - sampling, not security
    test_fams: set[str] = set()
    for key in sorted(strata_fams):
        pool = [f for f in strata_fams[key] if f not in dev_family_ids]
        rng.shuffle(pool)
        test_fams.update(pool[: _count(len(pool), test_frac)])

    letter_ids: dict[str, list[str]] = {"dev": [], "test": []}
    for lt in letters:
        letter_ids["test" if lt.family_id in test_fams else "dev"].append(lt.letter_id)

    rng = random.Random(f"{seed}/double")  # noqa: S311 - sampling, not security
    double: set[str] = set()
    for key in sorted(strata_fams):
        pool = sorted(
            lt.letter_id for fam in strata_fams[key] if fam in test_fams for lt in by_family[fam]
        )
        rng.shuffle(pool)
        double.update(pool[: _count(len(pool), double_frac)])

    strata: dict[str, Any] = {}
    for key in sorted(strata_fams):
        fams = strata_fams[key]
        n_letters = sum(len(by_family[f]) for f in fams)
        test_l = sum(len(by_family[f]) for f in fams if f in test_fams)
        strata[key] = {
            "families": len(fams),
            "letters": n_letters,
            "forced_dev_families": sum(f in dev_family_ids for f in fams),
            "dev_families": sum(f not in test_fams for f in fams),
            "test_families": sum(f in test_fams for f in fams),
            "dev_letters": n_letters - test_l,
            "test_letters": test_l,
            "double_letters": sum(
                lt.letter_id in double for f in fams if f in test_fams for lt in by_family[f]
            ),
        }
    return {
        "export": export,
        "seed": seed,
        "test_frac": test_frac,
        "double_frac": double_frac,
        "rule": "family-level; dev families forced to dev; stratified by source_archive/text_source"
        " of each family's majority stratum; double_annotate drawn from test letters only",
        "forced_dev_families": sorted(dev_family_ids),
        "counts": {
            "families": len(by_family),
            "letters": len(letters),
            "dev_letters": len(letter_ids["dev"]),
            "test_letters": len(letter_ids["test"]),
            "double_annotate": len(double),
        },
        "strata": strata,
        "dev_families": sorted(f for f in by_family if f not in test_fams),
        "test_families": sorted(test_fams),
        "letter_ids": letter_ids,
        "double_annotate": sorted(double),
    }


def write_split(
    manifest_dir: Path,
    export: str,
    *,
    seed: int = SPLIT_DEFAULT_SEED,
    test_frac: float = 0.5,
    double_frac: float = 0.2,
) -> tuple[Path, dict[str, Any]]:
    dev_path = manifest_dir / f"dev-families-{export}.json"
    dev = json.loads(dev_path.read_text("utf-8"))
    result = build_split(
        load_split_letters(manifest_dir, export),
        set(dev["family_ids"]),
        export=export,
        seed=seed,
        test_frac=test_frac,
        double_frac=double_frac,
    )
    result["dev_families_sha256"] = sha256_file(dev_path)
    path = split_path(manifest_dir, export)
    atomic_write_text(path, json.dumps(result, indent=1, sort_keys=True) + "\n")
    return path, result


def load_split(manifest_dir: Path, export: str) -> dict[str, Any]:
    path = split_path(manifest_dir, export)
    if not path.is_file():
        raise SplitError(f"missing {path}; run `crl-bench gold split` first")
    data: dict[str, Any] = json.loads(path.read_text("utf-8"))
    return data


def split_letter_ids(manifest_dir: Path, export: str, name: str) -> list[str]:
    """Letter ids of ``dev``, ``test`` or ``double`` in manifest order."""
    if name not in SPLIT_NAMES:
        raise SplitError(f"--split must be one of {', '.join(SPLIT_NAMES)}, got {name!r}")
    data = load_split(manifest_dir, export)
    ids: list[str] = data["double_annotate"] if name == "double" else data["letter_ids"][name]
    return ids
