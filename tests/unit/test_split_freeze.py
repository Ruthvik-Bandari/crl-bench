"""Family split, double-annotation list, gold freeze, `--split` export (synthetic, offline)."""

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from crl_bench.annotation.freeze import LOG_HEADER, FreezeError, freeze
from crl_bench.annotation.split import (
    SplitError,
    SplitLetter,
    build_split,
    split_letter_ids,
    write_split,
)
from crl_bench.cli import app
from crl_bench.hashing import sha256_text
from crl_bench.schemas import (
    Category,
    CharSpan,
    ExtractedLetter,
    GoldDeficiency,
    GoldLetter,
)

runner = CliRunner()
EXPORT = "2026-10-05"
ROOT = Path(__file__).resolve().parents[2]


def make_letters(n_families: int = 20) -> list[SplitLetter]:
    """Four strata of families; every 4th family has two letters."""
    strata = [("approved", "pdf"), ("approved", "openfda"), ("unapproved", "pdf")]
    out = []
    for i in range(n_families * 2):
        arch, src = strata[i % 3]
        out.append(SplitLetter(f"crl-{i:03d}-1", f"fam-{i:03d}", arch, src))
        if i % 4 == 0:
            out.append(SplitLetter(f"crl-{i:03d}-2", f"fam-{i:03d}", arch, src))
    return sorted(out, key=lambda x: x.letter_id)


def fam_of(letters: list[SplitLetter]) -> dict[str, str]:
    return {x.letter_id: x.family_id for x in letters}


def test_dev_families_forced_and_never_split() -> None:
    letters = make_letters()
    forced = {"fam-000", "fam-001", "fam-002", "fam-004"}
    for seed in range(5):
        res = build_split(letters, forced, export=EXPORT, seed=seed)
        fam = fam_of(letters)
        dev, test = set(res["letter_ids"]["dev"]), set(res["letter_ids"]["test"])
        assert dev | test == set(fam)
        assert not dev & test
        assert {fam[i] for i in dev} & {fam[i] for i in test} == set()  # no family on both sides
        assert forced <= {fam[i] for i in dev}
        assert not forced & {fam[i] for i in test}


def test_unknown_dev_family_is_refused() -> None:
    with pytest.raises(SplitError, match="fam-nope"):
        build_split(make_letters(), {"fam-nope"}, export=EXPORT)


def test_stratification_proportions() -> None:
    letters = make_letters()
    res = build_split(letters, set(), export=EXPORT, test_frac=0.5)
    for key, row in res["strata"].items():
        assert row["test_families"] == int(row["families"] * 0.5 + 0.5), key
        assert row["dev_families"] + row["test_families"] == row["families"]
    assert sum(r["test_letters"] for r in res["strata"].values()) == res["counts"]["test_letters"]
    assert sum(r["dev_letters"] for r in res["strata"].values()) == res["counts"]["dev_letters"]


def test_forced_dev_families_are_taken_out_of_the_test_pool() -> None:
    letters = make_letters()
    forced = {f.family_id for f in letters if f.source_archive == "unapproved"}
    res = build_split(letters, forced, export=EXPORT)
    assert res["strata"]["unapproved/pdf"]["test_letters"] == 0
    assert (
        res["strata"]["unapproved/pdf"]["forced_dev_families"]
        == res["strata"]["unapproved/pdf"]["families"]
    )


def test_double_list_is_a_stratified_subset_of_test_only() -> None:
    letters = make_letters(40)
    forced = {"fam-000", "fam-003", "fam-006"}
    res = build_split(letters, forced, export=EXPORT, double_frac=0.2)
    double, test = set(res["double_annotate"]), set(res["letter_ids"]["test"])
    assert double <= test
    assert not double & set(res["letter_ids"]["dev"])
    assert len(double) == res["counts"]["double_annotate"] > 0
    for key, row in res["strata"].items():
        assert row["double_letters"] == int(row["test_letters"] * 0.2 + 0.5), key
    assert res["double_annotate"] == sorted(res["double_annotate"])


def test_seed_determinism_and_sensitivity() -> None:
    letters = make_letters(40)
    a = build_split(letters, set(), export=EXPORT, seed=7)
    assert a == build_split(list(reversed(letters)), set(), export=EXPORT, seed=7)
    b = build_split(letters, set(), export=EXPORT, seed=8)
    assert a["letter_ids"] != b["letter_ids"]


def test_family_stratum_is_its_majority_letter_stratum() -> None:
    letters = [
        SplitLetter("a1", "fam-x", "approved", "pdf"),
        SplitLetter("a2", "fam-x", "approved", "openfda"),
        SplitLetter("a3", "fam-x", "approved", "openfda"),
    ]
    res = build_split(letters, set(), export=EXPORT)
    assert list(res["strata"]) == ["approved/openfda"]
    assert res["strata"]["approved/openfda"]["letters"] == 3


# --- on-disk fixture shared by write_split, export-tasks --split and freeze -----------------


def _text(i: str) -> str:
    return f"COMPLETE RESPONSE\n\nPRODUCT QUALITY\n\n1. The process for {i} is not validated.\n"


@pytest.fixture
def repo(tmp_path: Path) -> tuple[Path, Path, dict[str, str]]:
    man, interim = tmp_path / "manifests", tmp_path / "interim"
    (interim / "letters" / EXPORT).mkdir(parents=True)
    man.mkdir()
    letters = make_letters(10)
    rec_lines, q_lines, ext_lines = [], [], []
    sha: dict[str, str] = {}
    for lt in letters:
        text = _text(lt.letter_id)
        sha[lt.letter_id] = sha256_text(text)
        ext = ExtractedLetter(
            letter_id=lt.letter_id,
            text_source=lt.text_source,  # type: ignore[arg-type]
            text=text,
            text_sha256=sha[lt.letter_id],
            page_spans=[{"page_no": 1, "span": {"start": 0, "end": len(text)}}]  # type: ignore[list-item]
            if lt.text_source == "pdf"
            else [],
            redactions=[],
            fully_redacted_pages=[] if lt.text_source == "pdf" else None,
            extractor_version="t",
        )
        ext_lines.append(ext.model_dump_json())
        rec_lines.append(
            json.dumps(
                {
                    "letter_id": lt.letter_id,
                    "source_archive": lt.source_archive,
                    "source_file_name": "x.pdf",
                    "letter_date": None,
                    "letter_type": None,
                    "application_numbers": ["NDA 1"],
                    "application_type": "NDA",
                    "company_name": None,
                    "family_id": lt.family_id,
                    "text_sha256": sha256_text("raw openFDA text"),  # differs by design
                    "text_chars": len(text),
                }
            )
        )
        pdf = lt.text_source == "pdf"
        q_lines.append(
            json.dumps(
                {
                    "letter_id": lt.letter_id,
                    "text_source": lt.text_source,
                    "chars": len(text),
                    "openfda_chars": len(text),
                    "pdf_chars": len(text) if pdf else None,
                    "redactions": 0,
                    "openfda_redactions": 0,
                    "ocr_pages": 0,
                    "pages": 1 if pdf else None,
                    "fully_redacted_pages": 0 if pdf else None,
                    "usable": lt.letter_id != "crl-001-1",  # one unusable letter, never split
                }
            )
        )
    (interim / "letters" / EXPORT / "extracted.jsonl").write_text("\n".join(ext_lines) + "\n")
    (man / f"openfda-crl-{EXPORT}.jsonl").write_text("\n".join(rec_lines) + "\n")
    (man / f"extraction-{EXPORT}.jsonl").write_text("\n".join(q_lines) + "\n")
    (man / f"dev-families-{EXPORT}.json").write_text(
        json.dumps({"export": EXPORT, "family_ids": ["fam-000", "fam-002"]})
    )
    (man / f"references-{EXPORT}.jsonl").write_text("")
    for f in (ROOT / "data" / "manifests").glob("catalog-fda-guidance-*"):  # titles
        (man / f.name).write_bytes(f.read_bytes())
    write_split(man, EXPORT)
    return man, interim, sha


def test_write_split_is_text_free_and_skips_unusable(
    repo: tuple[Path, Path, dict[str, str]],
) -> None:
    man, _, _ = repo
    raw = (man / f"split-{EXPORT}.json").read_text()
    assert "COMPLETE RESPONSE" not in raw
    data = json.loads(raw)
    every = data["letter_ids"]["dev"] + data["letter_ids"]["test"]
    assert "crl-001-1" not in every
    assert {"crl-000-1", "crl-000-2", "crl-002-1"} <= set(data["letter_ids"]["dev"])
    assert data["dev_families_sha256"]


def test_cli_gold_split_and_export_tasks_split(
    repo: tuple[Path, Path, dict[str, str]], tmp_path: Path
) -> None:
    man, interim, _ = repo
    res = runner.invoke(app, ["gold", "split", "--manifest-dir", str(man), "--seed", "5"])
    assert res.exit_code == 0, res.output
    assert "on the double-annotation list" in res.output
    data = json.loads((man / f"split-{EXPORT}.json").read_text())
    assert data["seed"] == 5
    for name, expected in (
        ("dev", data["letter_ids"]["dev"]),
        ("test", data["letter_ids"]["test"]),
        ("double", data["double_annotate"]),
    ):
        out = tmp_path / f"{name}.json"
        res = runner.invoke(
            app,
            [
                "annotate",
                "export-tasks",
                "--split",
                name,
                "--out",
                str(out),
                "--manifest-dir",
                str(man),
                "--interim-dir",
                str(interim),
            ],
        )
        assert res.exit_code == 0, res.output
        assert [t["data"]["letter_id"] for t in json.loads(out.read_text())] == expected
    bad = runner.invoke(
        app, ["annotate", "export-tasks", "--split", "nope", "--manifest-dir", str(man)]
    )
    assert bad.exit_code == 1
    both = runner.invoke(
        app,
        [
            "annotate",
            "export-tasks",
            "--split",
            "dev",
            "--letters",
            "x",
            "--manifest-dir",
            str(man),
        ],
    )
    assert both.exit_code == 1
    assert split_letter_ids(man, EXPORT, "double") == data["double_annotate"]


# --- freeze -----------------------------------------------------------------------------------


def gold(
    letter_id: str, sha: str, alias: str = "A1", cat: Category = Category.LABELING
) -> GoldLetter:
    text = _text(letter_id)
    quote = "1. The process for"
    s = text.index(quote)
    return GoldLetter(
        letter_id=letter_id,
        text_sha256=sha,
        annotator=alias,  # type: ignore[arg-type]
        deficiencies=[
            GoldDeficiency(
                span=CharSpan(start=s, end=s + len(quote)), quote=quote, primary_category=cat
            )
        ],
    )


def dump(path: Path, rows: list[GoldLetter]) -> Path:
    path.write_text("".join(r.model_dump_json() + "\n" for r in rows))
    return path


class Frozen:
    def __init__(self, repo: tuple[Path, Path, dict[str, str]], tmp: Path) -> None:
        self.man, self.interim, self.sha = repo
        self.tmp = tmp
        self.split = json.loads((self.man / f"split-{EXPORT}.json").read_text())
        self.test: list[str] = self.split["letter_ids"]["test"]
        self.dev: list[str] = self.split["letter_ids"]["dev"]
        self.double: list[str] = self.split["double_annotate"]
        self.log = tmp / "log.csv"
        self.log.write_text(",".join(LOG_HEADER) + "\n")
        self.codebook = tmp / "annotation.md"
        self.codebook.write_text("# Codebook\n\nCodebook v1.2.\n")
        self.out = tmp / "gold"

    def g(self, ids: list[str], alias: str = "A1", **kw: Category) -> list[GoldLetter]:
        return [gold(i, self.sha[i], alias, **kw) for i in ids]

    def run(
        self,
        a1: list[GoldLetter],
        adj: list[GoldLetter],
        a2: list[GoldLetter] | None = None,
        version: str = "v1",
    ) -> dict[str, Any]:
        return freeze(
            a1=dump(self.tmp / "a1.jsonl", a1),
            a2=dump(self.tmp / "a2.jsonl", a2) if a2 is not None else None,
            adjudicated=dump(self.tmp / "adj.jsonl", adj),
            version=version,
            out_dir=self.out,
            manifest_dir=self.man,
            interim_dir=self.interim,
            export=EXPORT,
            adjudication_log=self.log,
            codebook=self.codebook,
        )


@pytest.fixture
def fz(repo: tuple[Path, Path, dict[str, str]], tmp_path: Path) -> Frozen:
    f = Frozen(repo, tmp_path)
    assert f.double
    assert set(f.double) < set(f.test)
    return f


def test_freeze_writes_gold_meta_and_pre_adjudication_archive(fz: Frozen) -> None:
    single = [i for i in fz.test if i not in fz.double]
    a1 = fz.g(fz.test + fz.dev)  # A1 annotates everything, dev included
    a2 = fz.g(fz.double, "A2", cat=Category.NONCLINICAL)
    # one double letter adjudicated in the log, the rest agreed exactly
    logged = fz.double[0]
    fz.log.write_text(
        ",".join(LOG_HEADER)
        + "\n"
        + f"{logged}#d1,primary_category,labeling,nonclinical,labeling,r,2.1,1.2,Ruthvik\n"
    )
    a2 = [g if g.letter_id == logged else gold(g.letter_id, g.text_sha256, "A2") for g in a2]
    adj = fz.g(fz.test)
    meta = fz.run(a1, adj, a2)
    gold_file = fz.out / "gold-v1.jsonl"
    assert [json.loads(x)["letter_id"] for x in gold_file.read_text().splitlines()] == fz.test
    assert (fz.out / "pre-adjudication" / "v1" / "A1.jsonl").read_bytes() == (
        fz.tmp / "a1.jsonl"
    ).read_bytes()
    assert (fz.out / "pre-adjudication" / "v1" / "A2.jsonl").read_bytes() == (
        fz.tmp / "a2.jsonl"
    ).read_bytes()
    on_disk = json.loads((fz.out / "gold-v1.meta.json").read_text())
    assert on_disk == meta
    assert meta["codebook_version"] == "1.2"
    assert meta["annotator_aliases"] == ["A1", "A2"]
    assert meta["counts"]["by_split"] == {"test": len(fz.test), "dev": 0}
    assert meta["counts"]["a1_letters_by_split"]["dev"] == len(fz.dev)
    assert meta["counts"]["test_letters_missing_from_gold"] == 0
    assert meta["adjudication"]["single_annotated"] == len(single)
    assert meta["adjudication"]["double_via_adjudication_log"] == 1
    assert meta["adjudication"]["double_agreed_without_log"] == len(fz.double) - 1
    assert meta["inputs_sha256"]["a1"]
    assert meta["inputs_sha256"]["adjudication_log"]
    assert Counter(meta["counts"]["deficiencies_by_primary_category"]) == {"labeling": len(fz.test)}


def test_freeze_refuses_to_overwrite_a_version(fz: Frozen) -> None:
    single = [i for i in fz.test if i not in fz.double]
    adj = fz.g(single)
    fz.run(fz.g(single), adj)
    with pytest.raises(FreezeError, match="already frozen"):
        fz.run(fz.g(single), adj)
    fz.run(fz.g(single), adj, version="v2")  # a new version is fine


def test_freeze_refuses_dev_letter_in_test_gold(fz: Frozen) -> None:
    adj = fz.g([fz.test[0], fz.dev[0]])
    with pytest.raises(FreezeError, match="dev letters must not be in the test gold"):
        fz.run(adj, adj)
    assert not fz.out.exists()


def test_freeze_refuses_unadjudicated_double_letter(fz: Frozen) -> None:
    i = fz.double[0]
    a2 = fz.g([i], "A2", cat=Category.NONCLINICAL)  # disagrees, and not in the log
    with pytest.raises(FreezeError, match=i):
        fz.run(fz.g([i]), fz.g([i]), a2)
    with pytest.raises(FreezeError, match=i):  # A2 never annotated it
        fz.run(fz.g([i]), fz.g([i]), [])
    assert not fz.out.exists()


def test_freeze_refuses_stale_text_sha(fz: Frozen) -> None:
    i = next(x for x in fz.test if x not in fz.double)
    bad = [gold(i, sha256_text("other text"))]
    with pytest.raises(FreezeError, match="!= canonical"):
        fz.run(fz.g([i]), bad)


def test_freeze_refuses_invalid_gold_schema(fz: Frozen) -> None:
    i = next(x for x in fz.test if x not in fz.double)
    (fz.tmp / "a1.jsonl").write_text(json.dumps({"letter_id": i}) + "\n")
    with pytest.raises(FreezeError, match="not a valid GoldLetter"):
        freeze(
            a1=fz.tmp / "a1.jsonl",
            a2=None,
            adjudicated=dump(fz.tmp / "adj.jsonl", fz.g([i])),
            version="v1",
            out_dir=fz.out,
            manifest_dir=fz.man,
            interim_dir=fz.interim,
            export=EXPORT,
            adjudication_log=fz.log,
            codebook=fz.codebook,
        )


def test_freeze_refuses_bad_adjudication_log_header(fz: Frozen) -> None:
    i = next(x for x in fz.test if x not in fz.double)
    fz.log.write_text("item_id,final\n")
    with pytest.raises(FreezeError, match="header must be"):
        fz.run(fz.g([i]), fz.g([i]))
    fz.log.write_text(",".join(LOG_HEADER) + "\nonly,three,fields\n")
    with pytest.raises(FreezeError, match="3 fields"):
        fz.run(fz.g([i]), fz.g([i]))


def test_freeze_refuses_wrong_annotator_alias_and_bad_version(fz: Frozen) -> None:
    i = next(x for x in fz.test if x not in fz.double)
    with pytest.raises(FreezeError, match="not annotated by A2"):
        fz.run(fz.g([i]), fz.g([i]), fz.g([i], "A1"))
    with pytest.raises(FreezeError, match="--version"):
        fz.run(fz.g([i]), fz.g([i]), version="final")


def test_cli_freeze_prints_tag_command_and_does_not_tag(fz: Frozen) -> None:
    i = next(x for x in fz.test if x not in fz.double)
    dump(fz.tmp / "a1.jsonl", fz.g([i]))
    dump(fz.tmp / "adj.jsonl", fz.g([i]))
    args = [
        "gold",
        "freeze",
        "--a1",
        str(fz.tmp / "a1.jsonl"),
        "--adjudicated",
        str(fz.tmp / "adj.jsonl"),
        "--version",
        "v1",
        "--out",
        str(fz.out),
        "--manifest-dir",
        str(fz.man),
        "--interim-dir",
        str(fz.interim),
        "--adjudication-log",
        str(fz.log),
        "--codebook",
        str(fz.codebook),
    ]
    res = runner.invoke(app, args)
    assert res.exit_code == 0, res.output
    assert "git tag gold-v1" in res.output
    again = runner.invoke(app, args)
    assert again.exit_code == 1
    assert "already frozen" in again.output


def test_data_gold_is_git_ignored_except_readme() -> None:
    ignore = (ROOT / ".gitignore").read_text().splitlines()
    assert "data/gold/*" in ignore
    assert "!data/gold/README.md" in ignore
    assert (ROOT / "data" / "gold" / "README.md").is_file()
