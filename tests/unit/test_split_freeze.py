"""Split, gold sample, gold freeze, `--split` export and load_gold (synthetic, offline)."""

import csv
import io
import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from crl_bench.annotation.freeze import (
    LOG_HEADER,
    FreezeError,
    GoldError,
    freeze,
    load_gold,
)
from crl_bench.annotation.sample import (
    build_sample,
    split_letter_ids,
    write_sample,
)
from crl_bench.annotation.split import SplitError, SplitLetter, build_split, write_split
from crl_bench.cli import app
from crl_bench.hashing import sha256_file, sha256_text
from crl_bench.schemas import (
    Category,
    CharSpan,
    CitationStatus,
    ExtractedLetter,
    GoldDeficiency,
    GoldFdaRequest,
    GoldLetter,
    GoldReference,
)

runner = CliRunner()
EXPORT = "2026-10-05"
ROOT = Path(__file__).resolve().parents[2]


def make_letters(n_families: int = 20) -> list[SplitLetter]:
    """Three strata of families; every 4th family has two letters."""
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


# --- split ------------------------------------------------------------------------------------


def test_dev_families_forced_and_never_split() -> None:
    letters = make_letters()
    forced = {"fam-000", "fam-001", "fam-002", "fam-004"}
    for seed in range(5):
        res = build_split(letters, forced, export=EXPORT, seed=seed)
        fam = fam_of(letters)
        dev, test = set(res["letter_ids"]["dev"]), set(res["letter_ids"]["test"])
        assert dev | test == set(fam)
        assert not dev & test
        assert {fam[i] for i in dev} & {fam[i] for i in test} == set()
        assert forced <= {fam[i] for i in dev}
        assert not forced & {fam[i] for i in test}


def test_unknown_dev_family_is_refused() -> None:
    with pytest.raises(SplitError, match="fam-nope"):
        build_split(make_letters(), {"fam-nope"}, export=EXPORT)


def test_stratification_proportions() -> None:
    res = build_split(make_letters(), set(), export=EXPORT, test_frac=0.5)
    for key, row in res["strata"].items():
        assert row["test_families"] == int(row["families"] * 0.5 + 0.5), key
        assert row["dev_families"] + row["test_families"] == row["families"]
    assert sum(r["test_letters"] for r in res["strata"].values()) == res["counts"]["test_letters"]


def test_forced_dev_families_are_taken_out_of_the_test_pool() -> None:
    letters = make_letters()
    forced = {f.family_id for f in letters if f.source_archive == "unapproved"}
    res = build_split(letters, forced, export=EXPORT)
    assert res["strata"]["unapproved/pdf"]["test_letters"] == 0
    assert "double_annotate" not in res


def test_seed_determinism_and_sensitivity() -> None:
    letters = make_letters(40)
    a = build_split(letters, set(), export=EXPORT, seed=7)
    assert a == build_split(list(reversed(letters)), set(), export=EXPORT, seed=7)
    assert a["letter_ids"] != build_split(letters, set(), export=EXPORT, seed=8)["letter_ids"]


def test_family_stratum_is_its_majority_letter_stratum() -> None:
    letters = [
        SplitLetter("a1", "fam-x", "approved", "pdf"),
        SplitLetter("a2", "fam-x", "approved", "openfda"),
        SplitLetter("a3", "fam-x", "approved", "openfda"),
    ]
    res = build_split(letters, set(), export=EXPORT)
    assert list(res["strata"]) == ["approved/openfda"]


# --- sample (pure) ----------------------------------------------------------------------------


def draw(letters: list[SplitLetter], target: int = 20, seed: int = 3, **kw: Any) -> dict[str, Any]:
    split = build_split(letters, set(), export=EXPORT, seed=seed)
    test = [x for x in letters if x.letter_id in set(split["letter_ids"]["test"])]
    return build_sample(
        test,
        export=EXPORT,
        seed=seed,
        target_letters=target,
        double_frac=0.2,
        split_sha256="0" * 64,
        proposals={},
        **kw,
    )


def test_sample_is_family_whole_test_only_and_stratified() -> None:
    letters = make_letters(60)
    split = build_split(letters, set(), export=EXPORT, seed=3)
    res = draw(letters, target=30)
    fam = fam_of(letters)
    test = set(split["letter_ids"]["test"])
    ids = set(res["letter_ids"])
    assert ids <= test
    sampled_fams = {fam[i] for i in ids}
    assert {fam[i] for i in test if fam[i] in sampled_fams} == sampled_fams  # families whole
    assert {x for x in test if fam[x] in sampled_fams} == ids
    assert abs(res["counts"]["sample_letters"] - 30) <= 2
    # every prefix of family_order keeps the stratum proportions (within one family)
    shares = {
        k: v["test_letters"] / res["counts"]["test_letters"] for k, v in res["strata"].items()
    }
    letters_by_fam: dict[str, int] = {}
    for x in letters:
        letters_by_fam[x.family_id] = letters_by_fam.get(x.family_id, 0) + 1
    taken: dict[str, int] = {k: 0 for k in shares}
    key_of = {
        x.family_id: f"{x.source_archive}/{x.text_source}" for x in letters if x.letter_id in test
    }
    placed = 0
    for f in res["family_order"][: len(res["family_order"]) // 2]:
        taken[key_of[f]] += letters_by_fam[f]
        placed += letters_by_fam[f]
        for k in shares:
            assert abs(taken[k] - shares[k] * placed) <= 3, (k, placed)


def test_double_list_is_stratified_subset_of_the_sample() -> None:
    res = draw(make_letters(60), target=40)
    double, sample = set(res["double_annotate"]), set(res["letter_ids"])
    assert double <= sample
    for key, row in res["strata"].items():
        assert row["double_letters"] == int(row["sample_letters"] * 0.2 + 0.5), key
    assert res["counts"]["double_annotate"] == len(double) > 0


def test_sample_seed_determinism() -> None:
    letters = make_letters(60)
    assert draw(letters) == draw(list(reversed(letters)))
    assert draw(letters, seed=3)["family_order"] != draw(letters, seed=4)["family_order"]


def test_extension_is_append_only_and_never_redraws() -> None:
    letters = make_letters(80)
    first = draw(letters, target=20)
    longer = draw(letters, target=45, previous=first)
    n = len(first["sample_families"])
    assert longer["family_order"] == first["family_order"]
    assert longer["sample_families"][:n] == first["sample_families"]
    assert longer["letter_ids"][: len(first["letter_ids"])] == first["letter_ids"]
    assert set(first["double_annotate"]) <= set(longer["double_annotate"])
    assert longer["extensions"][-1]["appended_families"] == longer["sample_families"][n:]
    assert longer["counts"]["sample_letters"] > first["counts"]["sample_letters"]


# --- on-disk fixture ----------------------------------------------------------------------------


def _text(i: str) -> str:
    return f"COMPLETE RESPONSE\n\nPRODUCT QUALITY\n\n1. The process for {i} is not validated.\n"


class Repo:
    def __init__(self, tmp: Path) -> None:
        self.tmp = tmp
        self.man, self.interim = tmp / "manifests", tmp / "interim"
        (self.interim / "letters" / EXPORT).mkdir(parents=True)
        self.man.mkdir()
        self.sha: dict[str, str] = {}
        letters = make_letters(14)
        rec_lines, q_lines, ext_lines = [], [], []
        for lt in letters:
            text = _text(lt.letter_id)
            self.sha[lt.letter_id] = sha256_text(text)
            pdf = lt.text_source == "pdf"
            ext = ExtractedLetter(
                letter_id=lt.letter_id,
                text_source=lt.text_source,  # type: ignore[arg-type]
                text=text,
                text_sha256=self.sha[lt.letter_id],
                page_spans=[{"page_no": 1, "span": {"start": 0, "end": len(text)}}]  # type: ignore[list-item]
                if pdf
                else [],
                redactions=[],
                fully_redacted_pages=[] if pdf else None,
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
            q_lines.append(
                json.dumps(
                    {
                        "letter_id": lt.letter_id,
                        "text_source": lt.text_source,
                        "text_sha256": self.sha[lt.letter_id],
                        "chars": len(text),
                        "openfda_chars": len(text),
                        "pdf_chars": len(text) if pdf else None,
                        "redactions": 0,
                        "openfda_redactions": 0,
                        "ocr_pages": 0,
                        "pages": 1 if pdf else None,
                        "fully_redacted_pages": 0 if pdf else None,
                        "usable": lt.letter_id != "crl-001-1",  # one unusable letter
                    }
                )
            )
        (self.interim / "letters" / EXPORT / "extracted.jsonl").write_text(
            "\n".join(ext_lines) + "\n"
        )
        (self.man / f"openfda-crl-{EXPORT}.jsonl").write_text("\n".join(rec_lines) + "\n")
        self.write_quality("\n".join(q_lines) + "\n")
        (self.man / f"dev-families-{EXPORT}.json").write_text(
            json.dumps({"export": EXPORT, "family_ids": ["fam-000", "fam-002"]})
        )
        (self.man / f"references-{EXPORT}.jsonl").write_text("")
        for f in (ROOT / "data" / "manifests").glob("catalog-fda-guidance-*"):
            (self.man / f.name).write_bytes(f.read_bytes())
        write_split(self.man, EXPORT)
        write_sample(self.man, self.interim, EXPORT, letters=10, double_frac=0.4)
        self.split = json.loads((self.man / f"split-{EXPORT}.json").read_text())
        self.sample = json.loads((self.man / f"gold-sample-{EXPORT}.json").read_text())
        self.sample_ids: list[str] = self.sample["letter_ids"]
        self.double: list[str] = self.sample["double_annotate"]
        self.single = [i for i in self.sample_ids if i not in self.double]
        self.dev: list[str] = self.split["letter_ids"]["dev"]
        self.test: list[str] = self.split["letter_ids"]["test"]
        self.log = tmp / "log.csv"
        self.log.write_text(",".join(LOG_HEADER) + "\n")
        self.codebook = tmp / "annotation.md"
        self.codebook.write_text("# Codebook\n\nCodebook v1.3.\n")
        self.out = tmp / "gold"

    def write_quality(self, text: str) -> None:
        q = self.man / f"extraction-{EXPORT}.jsonl"
        q.write_text(text)
        meta: dict[str, Any] = {
            "letters_export_date": EXPORT,
            "pages_extractor_version": "p",
            "letters_extractor_version": "t",
            "ocr_engines": [],
            "pypdfium2_version": "1",
            "pdfium_version": "1",
            "tessdata_sha256": None,
            "platform": {"system": "s", "machine": "m", "python": "3"},
            "manifest_sha256": sha256_file(q),
        }
        (self.man / f"extraction-{EXPORT}.meta.json").write_text(json.dumps(meta))

    def g(
        self, ids: list[str], alias: str = "A1", cat: Category = Category.LABELING
    ) -> list[GoldLetter]:
        return [gold(i, self.sha[i], alias, cat) for i in ids]

    def run(
        self,
        a1: list[GoldLetter] | None = None,
        adj: list[GoldLetter] | None = None,
        a2: list[GoldLetter] | None = None,
        version: str = "v1",
        dev: list[GoldLetter] | None = None,
    ) -> dict[str, Any]:
        a1 = self.g(self.sample_ids) if a1 is None else a1
        adj = self.g(self.sample_ids) if adj is None else adj
        a2 = self.g(self.double, "A2") if a2 is None else a2
        return freeze(
            a1=dump(self.tmp / "a1.jsonl", a1),
            a2=dump(self.tmp / "a2.jsonl", a2),
            adjudicated=dump(self.tmp / "adj.jsonl", adj),
            dev_gold=dump(self.tmp / "dev.jsonl", dev) if dev is not None else None,
            version=version,
            out_dir=self.out,
            manifest_dir=self.man,
            interim_dir=self.interim,
            export=EXPORT,
            adjudication_log=self.log,
            codebook=self.codebook,
        )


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


@pytest.fixture
def repo(tmp_path: Path) -> Repo:
    r = Repo(tmp_path)
    assert r.double
    assert r.single
    return r


def test_write_split_is_text_free_records_inputs_and_refuses_a_different_overwrite(
    repo: Repo,
) -> None:
    raw = (repo.man / f"split-{EXPORT}.json").read_text()
    assert "COMPLETE RESPONSE" not in raw
    data = json.loads(raw)
    assert "crl-001-1" not in data["letter_ids"]["dev"] + data["letter_ids"]["test"]
    assert {"crl-000-1", "crl-000-2", "crl-002-1"} <= set(data["letter_ids"]["dev"])
    assert set(data["inputs_sha256"]) == {"dev_families", "letters_manifest", "extraction_manifest"}
    assert data["seed_derivation"]["families"]
    write_split(repo.man, EXPORT)  # identical re-run is fine
    with pytest.raises(SplitError, match="--force"):
        write_split(repo.man, EXPORT, seed=1)
    write_split(repo.man, EXPORT, seed=1, force=True)


def test_gold_sample_is_test_only_and_rerun_needs_extend_or_force(repo: Repo) -> None:
    assert set(repo.sample_ids) <= set(repo.test)
    assert not set(repo.sample_ids) & set(repo.dev)
    assert set(repo.double) <= set(repo.sample_ids)
    with pytest.raises(SplitError, match="--extend-to"):
        write_sample(repo.man, repo.interim, EXPORT, letters=12, double_frac=0.4)
    path, ext = write_sample(
        repo.man, repo.interim, EXPORT, letters=10, double_frac=0.4, extend_to=16
    )
    assert (
        ext["sample_families"][: len(repo.sample["sample_families"])]
        == repo.sample["sample_families"]
    )
    assert set(repo.double) <= set(ext["double_annotate"])
    assert path.is_file()
    with pytest.raises(SplitError, match="not above"):
        write_sample(repo.man, repo.interim, EXPORT, letters=10, double_frac=0.4, extend_to=12)
    with pytest.raises(SplitError, match="stored seed"):
        write_sample(repo.man, repo.interim, EXPORT, letters=10, seed=1, extend_to=30)


def test_cli_gold_split_sample_and_export_tasks_split(repo: Repo) -> None:
    cli = ["--manifest-dir", str(repo.man)]
    assert runner.invoke(app, ["gold", "split", *cli]).exit_code == 0
    res = runner.invoke(app, ["gold", "sample", "--letters", "10", *cli])
    assert res.exit_code == 1  # exists; needs --extend-to or --force
    assert "--extend-to" in res.output
    res = runner.invoke(
        app,
        ["gold", "sample", "--letters", "10", "--double-frac", "0.4", "--force",
         "--interim-dir", str(repo.interim), *cli],
    )  # fmt: skip
    assert res.exit_code == 0, res.output
    sample = json.loads((repo.man / f"gold-sample-{EXPORT}.json").read_text())
    for name, expected in (
        ("dev", repo.dev),
        ("test", repo.test),
        ("sample", sample["letter_ids"]),
        ("double", sample["double_annotate"]),
    ):
        out = repo.tmp / f"{name}.json"
        res = runner.invoke(
            app,
            ["annotate", "export-tasks", "--split", name, "--out", str(out),
             "--interim-dir", str(repo.interim), *cli],
        )  # fmt: skip
        assert res.exit_code == 0, res.output
        assert [t["data"]["letter_id"] for t in json.loads(out.read_text())] == expected
    for bad in (["--split", "nope"], ["--split", "dev", "--letters", "x"]):
        r = runner.invoke(app, ["annotate", "export-tasks", *bad, *cli])
        assert r.exit_code == 1
    assert split_letter_ids(repo.man, EXPORT, "double") == sample["double_annotate"]


# --- freeze -------------------------------------------------------------------------------------


def test_freeze_writes_test_dev_meta_archive_and_load_gold(repo: Repo) -> None:
    logged = repo.double[0]
    a2 = repo.g(repo.double, "A2")
    a2 = [
        gold(g.letter_id, g.text_sha256, "A2", Category.NONCLINICAL) if g.letter_id == logged else g
        for g in a2
    ]
    repo.log.write_text(
        ",".join(LOG_HEADER) + "\n"
        + f"{logged}#d1,primary_category,labeling,nonclinical,labeling,r,2.1,1.3,Ruthvik\n"
    )  # fmt: skip
    devs = repo.g(repo.dev[:3])
    meta = repo.run(a2=a2, dev=devs)
    out = repo.out
    ids = [
        json.loads(x)["letter_id"]
        for x in (out / "v1" / "gold-v1-test.jsonl").read_text().splitlines()
    ]
    assert ids == repo.sample_ids
    assert [
        json.loads(x)["letter_id"]
        for x in (out / "v1" / "gold-v1-dev.jsonl").read_text().splitlines()
    ] == repo.dev[:3]
    pre = out / "v1" / "pre-adjudication"
    assert (pre / "A1.jsonl").read_bytes() == (repo.tmp / "a1.jsonl").read_bytes()
    assert (pre / "A2.jsonl").read_bytes() == (repo.tmp / "a2.jsonl").read_bytes()
    assert json.loads((out / "v1" / "gold-v1.meta.json").read_text()) == meta
    assert not [p for p in out.iterdir() if p.name.startswith(".freeze")]
    assert meta["codebook_version"] == "1.3"
    assert meta["sample_sha256"] == sha256_file(repo.man / f"gold-sample-{EXPORT}.json")
    assert meta["anchor"]["letters_extractor_version"] == "t"
    assert meta["anchor"]["text_sha256_digest"]
    assert meta["counts"]["test_gold_letters"] == len(repo.sample_ids)
    assert meta["counts"]["dev_gold_letters"] == 3
    assert meta["adjudication"]["double_via_log"] == 1
    assert meta["adjudication"]["single_annotated"] == len(repo.single)
    assert [
        g.letter_id for g in load_gold("v1", "test", gold_dir=out, manifest_dir=repo.man)
    ] == repo.sample_ids
    assert len(load_gold("v1", "dev", gold_dir=out, manifest_dir=repo.man)) == 3


def test_load_gold_has_no_all_and_detects_tampering(repo: Repo) -> None:
    repo.run(dev=repo.g(repo.dev[:2]))
    with pytest.raises(GoldError, match="no 'all'"):
        load_gold("v1", "all", gold_dir=repo.out, manifest_dir=repo.man)
    (repo.out / "v1" / "gold-v1-dev.jsonl").write_text("")
    with pytest.raises(GoldError, match="does not match the sha"):
        load_gold("v1", "dev", gold_dir=repo.out, manifest_dir=repo.man)
    sp = repo.man / f"split-{EXPORT}.json"
    sp.write_text(sp.read_text() + " ")
    with pytest.raises(GoldError, match="split is part of the gold"):
        load_gold("v1", "test", gold_dir=repo.out, manifest_dir=repo.man)


def test_freeze_refuses_to_overwrite_a_version(repo: Repo) -> None:
    repo.run()
    with pytest.raises(FreezeError, match="already frozen"):
        repo.run()
    repo.run(version="v2")


def test_freeze_refuses_cross_contamination(repo: Repo) -> None:
    with pytest.raises(FreezeError, match="dev letters must not be in the test gold"):
        repo.run(adj=repo.g([*repo.sample_ids, repo.dev[0]]))
    with pytest.raises(FreezeError, match="not in the dev split"):
        repo.run(dev=repo.g([repo.sample_ids[0]]))
    outside = next(i for i in repo.test if i not in repo.sample_ids)
    with pytest.raises(FreezeError, match="letters outside the gold sample"):
        repo.run(adj=repo.g([*repo.sample_ids, outside]))
    assert not repo.out.exists()


def test_freeze_refuses_unlogged_disagreement(repo: Repo) -> None:
    i = repo.double[0]
    a2 = repo.g(repo.double, "A2")
    a2 = [
        gold(g.letter_id, g.text_sha256, "A2", Category.NONCLINICAL) if g.letter_id == i else g
        for g in a2
    ]
    with pytest.raises(FreezeError, match=f"{i}#d1"):
        repo.run(a2=a2)
    assert not repo.out.exists()


def test_freeze_refuses_adjudicated_change_without_a_log_row(repo: Repo) -> None:
    i = repo.single[0]
    adj = [
        gold(g.letter_id, g.text_sha256, "A1", Category.NONCLINICAL) if g.letter_id == i else g
        for g in repo.g(repo.sample_ids)
    ]
    with pytest.raises(FreezeError, match="must equal A1"):
        repo.run(adj=adj)


def test_freeze_checks_every_span_against_the_canonical_text(repo: Repo) -> None:
    bad = repo.g(repo.sample_ids)
    d = bad[0].deficiencies[0]
    bad[0] = bad[0].model_copy(
        update={"deficiencies": [d.model_copy(update={"quote": "something else"})]}
    )
    with pytest.raises(FreezeError, match="does not match its quote"):
        repo.run(a1=bad, adj=bad)
    req = GoldFdaRequest(span=CharSpan(start=d.span.start, end=d.span.end), quote="wrong quote")
    bad2 = repo.g(repo.sample_ids)
    bad2[0] = bad2[0].model_copy(
        update={"deficiencies": [d.model_copy(update={"fda_requests": [req]})]}
    )
    with pytest.raises(FreezeError, match="request"):
        repo.run(a1=bad2, adj=bad2)


def test_freeze_refuses_stale_sha_missing_and_wrong_a2(repo: Repo) -> None:
    stale = [gold(repo.sample_ids[0], sha256_text("x")), *repo.g(repo.sample_ids[1:])]
    with pytest.raises(FreezeError, match="!= canonical"):
        repo.run(a1=stale, adj=stale)
    with pytest.raises(FreezeError, match="missing sample letters"):
        repo.run(adj=repo.g(repo.sample_ids[1:]))
    with pytest.raises(FreezeError, match="missing sample letters"):
        repo.run(a1=repo.g(repo.sample_ids[1:]))
    with pytest.raises(FreezeError, match="A2 must hold exactly"):
        repo.run(a2=repo.g(repo.double[1:], "A2"))
    with pytest.raises(FreezeError, match="not annotated by A2"):
        repo.run(a2=repo.g(repo.double, "A1"))


def test_freeze_refuses_invalid_gold_schema_log_and_version(repo: Repo) -> None:
    (repo.tmp / "a1.jsonl").write_text(json.dumps({"letter_id": "x"}) + "\n")
    with pytest.raises(FreezeError, match="not a valid GoldLetter"):
        freeze(
            a1=repo.tmp / "a1.jsonl", a2=None, adjudicated=repo.tmp / "a1.jsonl", version="v1",
            out_dir=repo.out, manifest_dir=repo.man, interim_dir=repo.interim, export=EXPORT,
            adjudication_log=repo.log, codebook=repo.codebook,
        )  # fmt: skip
    repo.log.write_text("item_id,final\n")
    with pytest.raises(FreezeError, match="header must be"):
        repo.run()
    repo.log.write_text(",".join(LOG_HEADER) + "\nonly,three,fields\n")
    with pytest.raises(FreezeError, match="3 fields"):
        repo.run()
    repo.log.write_text(",".join(LOG_HEADER) + "\nx#d1,f,a,b,c,r,2.1,1.2,Ruthvik\n")
    with pytest.raises(FreezeError, match=r"must equal the codebook's 1\.3"):
        repo.run()
    repo.log.write_text(",".join(LOG_HEADER) + "\n")
    with pytest.raises(FreezeError, match="--version"):
        repo.run(version="final")


def test_freeze_refuses_when_the_canonical_anchor_moved(repo: Repo) -> None:
    q = repo.man / f"extraction-{EXPORT}.jsonl"
    q.write_text(q.read_text() + "\n")  # quality manifest no longer matches its pinned meta
    with pytest.raises(FreezeError, match="the extraction changed"):
        repo.run()
    # a changed canonical text with an unchanged manifest fails the committed hash instead
    repo.write_quality(q.read_text())
    ext = repo.interim / "letters" / EXPORT / "extracted.jsonl"
    ext.write_text(
        ext.read_text().replace(f"for {repo.sample_ids[0]} is", f"for {repo.sample_ids[0]} was", 1)
    )
    with pytest.raises(Exception, match="hashes to"):
        repo.run()


def test_freeze_refuses_without_a_sample_or_for_another_split(repo: Repo) -> None:
    sp = repo.man / f"split-{EXPORT}.json"
    sp.write_text(sp.read_text() + " ")
    with pytest.raises(FreezeError, match="different split manifest"):
        repo.run()
    (repo.man / f"gold-sample-{EXPORT}.json").unlink()
    with pytest.raises(FreezeError, match="gold sample"):
        repo.run()


def test_cli_freeze_prints_tag_command_and_does_not_tag(repo: Repo) -> None:
    dump(repo.tmp / "a1.jsonl", repo.g(repo.sample_ids))
    dump(repo.tmp / "a2.jsonl", repo.g(repo.double, "A2"))
    dump(repo.tmp / "adj.jsonl", repo.g(repo.sample_ids))
    args = [
        "gold", "freeze", "--a1", str(repo.tmp / "a1.jsonl"), "--a2", str(repo.tmp / "a2.jsonl"),
        "--adjudicated", str(repo.tmp / "adj.jsonl"), "--version", "v1", "--out", str(repo.out),
        "--manifest-dir", str(repo.man), "--interim-dir", str(repo.interim),
        "--adjudication-log", str(repo.log), "--codebook", str(repo.codebook),
    ]  # fmt: skip
    res = runner.invoke(app, args)
    assert res.exit_code == 0, res.output
    assert "git tag gold-v1" in res.output
    assert "0 dev gold letters" in res.output
    assert "-dev.jsonl" not in res.output  # no dev letters: no dev file is named
    again = runner.invoke(app, args)
    assert again.exit_code == 1
    assert "already frozen" in again.output
    (repo.tmp / "a1.jsonl").write_bytes(b"\xff\xfe not utf-8")
    v2 = [*args[: args.index("--version") + 1], "v2", *args[args.index("--version") + 2 :]]
    bad = runner.invoke(app, v2)
    assert bad.exit_code == 1
    assert "Traceback" not in bad.output


def test_data_gold_is_git_ignored_except_readme() -> None:
    ignore = (ROOT / ".gitignore").read_text().splitlines()
    assert "data/gold/*" in ignore
    assert "!data/gold/README.md" in ignore
    assert (ROOT / "data" / "gold" / "README.md").is_file()


# --- per-item adjudication (round 2) -----------------------------------------------------------


def _row(item: str, field: str, a1: str, a2: str, final: str, version: str = "1.3") -> str:
    return f"{item},{field},{a1},{a2},{final},reason,2.1,{version},Ruthvik\n"


def _write_log(repo: Repo, *rows: str) -> None:
    repo.log.write_text(",".join(LOG_HEADER) + "\n" + "".join(rows))


def _with(g: GoldLetter, **update: Any) -> GoldLetter:
    d = g.deficiencies[0].model_copy(update=update)
    return g.model_copy(update={"deficiencies": [d, *g.deficiencies[1:]]})


def _extra(g: GoldLetter, quote: str = "COMPLETE RESPONSE") -> GoldDeficiency:
    s = _text(g.letter_id).index(quote)
    return GoldDeficiency(
        span=CharSpan(start=s, end=s + len(quote)),
        quote=quote,
        primary_category=Category.OTHER,
    )


def _sorted(g: GoldLetter, items: list[GoldDeficiency]) -> GoldLetter:
    """``g`` with ``items`` in letter order (the freeze refuses any other order)."""
    ordered = sorted(items, key=lambda d: (d.span.start, d.span.end))
    return g.model_copy(update={"deficiencies": ordered})


def _adj_with(repo: Repo, lid: str, fn: Any) -> list[GoldLetter]:
    return [fn(g) if g.letter_id == lid else g for g in repo.g(repo.sample_ids)]


def test_references_only_change_needs_its_own_row(repo: Repo) -> None:
    lid = repo.double[0]
    ref = GoldReference(
        text="21 CFR 211.68",
        source="named_in_letter",
        origin="annotator_added",
        status=CitationStatus.RESOLVED,
        targets=["21 CFR 211.68"],
    )
    adj = _adj_with(repo, lid, lambda g: _with(g, references=[ref]))
    with pytest.raises(FreezeError, match=rf"{lid}#d1/references"):
        repo.run(adj=adj)
    _write_log(repo, _row(f"{lid}#d1", "references", "", "", '["21 CFR 211.68"]'))
    assert repo.run(adj=adj)["adjudication"]["double_via_log"] == 1


def _csv_row(*fields: str) -> str:
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerow(fields)
    return buf.getvalue()


def test_references_final_label_is_a_json_list_even_with_a_semicolon_in_a_reference(
    repo: Repo,
) -> None:
    lid = repo.double[0]
    texts = ["Guidance for Industry; Stability", "21 CFR 211.68"]
    refs = [
        GoldReference(
            text=t,
            source="named_in_letter",
            origin="annotator_added",
            status=CitationStatus.UNRESOLVED,
            targets=[],
        )
        for t in texts
    ]
    adj = _adj_with(repo, lid, lambda g: _with(g, references=refs))

    def row(final: str) -> str:
        return _csv_row(f"{lid}#d1", "references", "", "", final, "r", "2.1", "1.3", "Ruthvik")

    _write_log(repo, row("; ".join(texts)))
    with pytest.raises(FreezeError, match=r"final_label .* != adjudicated value"):
        repo.run(adj=adj)  # the old "; "-joined form is ambiguous and refused
    _write_log(repo, row(json.dumps(texts)))
    assert repo.run(adj=adj)["adjudication"]["double_via_log"] == 1


def test_json_final_label_is_compared_as_json_not_as_text(repo: Repo) -> None:
    lid = repo.double[0]
    texts = ["Guidance for Industry; Stability", "21 CFR 211.68"]
    refs = [
        GoldReference(
            text=t,
            source="named_in_letter",
            origin="annotator_added",
            status=CitationStatus.UNRESOLVED,
            targets=[],
        )
        for t in texts
    ]
    adj = _adj_with(repo, lid, lambda g: _with(g, references=refs))
    compact = json.dumps(texts, separators=(",", ":"))
    assert compact != json.dumps(texts)
    _write_log(
        repo, _csv_row(f"{lid}#d1", "references", "", "", compact, "r", "2.1", "1.3", "Ruthvik")
    )
    assert repo.run(adj=adj)["adjudication"]["double_via_log"] == 1


def test_runbook_csv_example_rows_parse(tmp_path: Path) -> None:
    text = (ROOT / "annotation" / "README.md").read_text("utf-8")
    blocks = [
        b.split("```csv\n", 1)[1].split("```", 1)[0] for b in text.split("\n\n") if "```csv" in b
    ]
    rows = [r for b in blocks for r in csv.reader(io.StringIO(b))]
    assert len(rows) >= 2
    for r in rows:
        assert len(r) == 9
        if r[1] == "references":
            assert isinstance(json.loads(r[4]), list)


def test_unlogged_secondary_change_next_to_a_logged_item_is_refused(repo: Repo) -> None:
    # reviewer reproduction 1: a row for one field must not unlock the whole letter
    lid = repo.double[0]
    a2 = [
        gold(g.letter_id, g.text_sha256, "A2", Category.NONCLINICAL) if g.letter_id == lid else g
        for g in repo.g(repo.double, "A2")
    ]
    adj = _adj_with(
        repo, lid, lambda g: _with(g, secondary_category=Category.NONCLINICAL, note="E1")
    )
    _write_log(repo, _row(f"{lid}#d1", "primary_category", "labeling", "nonclinical", "labeling"))
    with pytest.raises(FreezeError, match=r"secondary_category"):
        repo.run(a2=a2, adj=adj)


def test_spurious_row_on_an_agreed_letter_is_refused(repo: Repo) -> None:
    # reviewer reproduction 2
    lid = repo.double[0]
    _write_log(repo, _row(f"{lid}#d1", "primary_category", "labeling", "labeling", "labeling"))
    with pytest.raises(FreezeError, match="spurious"):
        repo.run()


def test_row_for_a_nonexistent_item_or_field_is_refused(repo: Repo) -> None:
    lid = repo.double[0]
    _write_log(repo, _row(f"{lid}#d9", "primary_category", "a", "b", "labeling"))
    with pytest.raises(FreezeError, match="no existing item"):
        repo.run()
    _write_log(repo, _row(f"{lid}#d1", "colour", "a", "b", "c"))
    with pytest.raises(FreezeError, match="unknown field"):
        repo.run()


def test_final_label_must_equal_the_adjudicated_value(repo: Repo) -> None:
    lid = repo.double[0]
    a2 = [
        gold(g.letter_id, g.text_sha256, "A2", Category.NONCLINICAL) if g.letter_id == lid else g
        for g in repo.g(repo.double, "A2")
    ]
    _write_log(
        repo, _row(f"{lid}#d1", "primary_category", "labeling", "nonclinical", "nonclinical")
    )
    with pytest.raises(FreezeError, match="final_label 'nonclinical' != adjudicated value"):
        repo.run(a2=a2)  # the adjudicated file kept A1's 'labeling'
    _write_log(repo, _row(f"{lid}#d1", "primary_category", "labeling", "nonclinical", "labeling"))
    repo.run(a2=a2)


def test_new_deficiency_in_adjudicated_needs_an_item_row(repo: Repo) -> None:
    lid = repo.double[0]
    adj = _adj_with(
        repo,
        lid,
        lambda g: g.model_copy(update={"deficiencies": [_extra(g), *g.deficiencies]}),
    )
    adj = [
        g.model_copy(update={"deficiencies": sorted(g.deficiencies, key=lambda d: d.span.start)})
        for g in adj
    ]
    with pytest.raises(FreezeError, match=rf"{lid}#new1/item"):
        repo.run(adj=adj)
    _write_log(repo, _row(f"{lid}#new1", "item", "", "", "added"))
    repo.run(adj=adj)


def test_freeze_refuses_out_of_order_and_overlapping_adjudicated_items(repo: Repo) -> None:
    lid = repo.double[0]
    # an item appended with jq that comes first in the letter
    ooo = _adj_with(
        repo, lid, lambda g: g.model_copy(update={"deficiencies": [*g.deficiencies, _extra(g)]})
    )
    _write_log(repo, _row(f"{lid}#new1", "item", "", "", "added"))
    with pytest.raises(FreezeError, match="letter order"):
        repo.run(adj=ooo)

    # near-duplicates
    def dup(g: GoldLetter) -> GoldLetter:
        d = g.deficiencies[0]
        d2 = d.model_copy(
            update={
                "span": CharSpan(start=d.span.start, end=d.span.end - 1),
                "quote": d.quote[:-1],
            }
        )
        return g.model_copy(update={"deficiencies": [d2, d]})

    _write_log(repo, _row(f"{lid}#new1", "item", "", "", "added"))
    with pytest.raises(FreezeError, match="overlaps"):
        repo.run(adj=_adj_with(repo, lid, dup), version="v2")


def test_freeze_refuses_a_span_on_a_page_header(
    repo: Repo, monkeypatch: pytest.MonkeyPatch
) -> None:
    lid = repo.single[0]
    text = _text(lid)
    s = text.index("1. The process for")
    # treat the deficiency line as furniture
    monkeypatch.setattr("crl_bench.annotation.freeze.furniture_spans", lambda t: [(s, s + 5)])
    with pytest.raises(FreezeError, match="header/footer"):
        repo.run()


def test_new_deficiency_that_matches_a2_uses_a2s_item_id(repo: Repo) -> None:
    lid = repo.double[0]
    a2 = [
        _sorted(g, [*g.deficiencies, _extra(g)]) if g.letter_id == lid else g
        for g in repo.g(repo.double, "A2")
    ]
    adj = _adj_with(
        repo, lid, lambda g: g.model_copy(update={"deficiencies": [_extra(g), *g.deficiencies]})
    )
    _write_log(repo, _row(f"{lid}#d2", "item", "", "COMPLETE RESPONSE", "added"))
    with pytest.raises(FreezeError, match="no existing item"):  # bare #d2 is not an A1 item
        repo.run(a2=a2, adj=adj)
    _write_log(repo, _row(f"{lid}#A2:d1", "item", "", "COMPLETE RESPONSE", "added"))
    repo.run(a2=a2, adj=adj)


def test_removed_deficiency_needs_an_item_row(repo: Repo) -> None:
    lid = repo.double[0]
    a1 = [
        _sorted(g, [*g.deficiencies, _extra(g)]) if g.letter_id == lid else g
        for g in repo.g(repo.sample_ids)
    ]
    a2 = repo.g(repo.double, "A2")
    adj = repo.g(repo.sample_ids)  # the adjudicator dropped A1's second deficiency
    _write_log(repo, _row(f"{lid}#d1", "item", "COMPLETE RESPONSE", "", "kept"))
    with pytest.raises(FreezeError, match="final_label 'kept' != adjudicated value 'removed'"):
        repo.run(a1=a1, a2=a2, adj=adj)
    _write_log(repo, _row(f"{lid}#d1", "item", "COMPLETE RESPONSE", "", "removed"))
    repo.run(a1=a1, a2=a2, adj=adj)
    # an unlogged removal is refused
    _write_log(repo)
    with pytest.raises(FreezeError, match=r"without a log row"):
        repo.run(a1=a1, a2=a2, adj=adj, version="v2")


def test_publish_is_one_directory_and_leaves_no_staging(repo: Repo) -> None:
    repo.run()
    assert sorted(p.name for p in repo.out.iterdir()) == ["v1"]
    assert (repo.out / "v1" / "pre-adjudication" / "A1.jsonl").is_file()


def test_freeze_guards_a_corrupt_sample_manifest(repo: Repo) -> None:
    (repo.man / f"gold-sample-{EXPORT}.json").write_text("{not json")
    with pytest.raises(FreezeError, match="not valid JSON"):
        repo.run()


# --- final-review fixes ------------------------------------------------------------------------


def test_published_freeze_files_and_dir_are_world_readable(repo: Repo) -> None:
    repo.run()
    vdir = repo.out / "v1"
    modes = {
        p.name: p.stat().st_mode & 0o777
        for p in (vdir, vdir / "pre-adjudication", *vdir.rglob("*.json*"))
    }
    assert modes["v1"] == 0o755
    assert modes["pre-adjudication"] == 0o755
    files = [m for n, m in modes.items() if n.endswith((".json", ".jsonl"))]
    assert files
    assert all(m == 0o644 for m in files), modes


def test_atomic_writes_are_0644(tmp_path: Path) -> None:
    from crl_bench.io import atomic_write_bytes, atomic_write_text

    atomic_write_text(tmp_path / "t.txt", "x")
    atomic_write_bytes(tmp_path / "b.bin", b"x")
    assert (tmp_path / "t.txt").stat().st_mode & 0o777 == 0o644
    assert (tmp_path / "b.bin").stat().st_mode & 0o777 == 0o644


def test_freeze_error_id_lists_are_capped_at_ten(repo: Repo) -> None:
    many = [f"crl-x{i:02d}" for i in range(25)]
    dup = [gold(i, "0" * 64) for i in many[:12] for _ in (0, 1)]
    with pytest.raises(FreezeError, match=r"\+2 more") as exc:
        repo.run(a1=dup)
    assert "crl-x11" not in str(exc.value)  # the 11th and 12th are summarised, not listed
    assert "crl-x09" in str(exc.value)


def test_gold_sample_with_identical_arguments_is_a_noop(repo: Repo) -> None:
    path = repo.man / f"gold-sample-{EXPORT}.json"
    before = path.read_bytes()
    mtime = path.stat().st_mtime_ns
    cli = ["--manifest-dir", str(repo.man), "--interim-dir", str(repo.interim)]
    res = runner.invoke(app, ["gold", "sample", "--letters", "10", "--double-frac", "0.4", *cli])
    assert res.exit_code == 0, res.output
    assert res.output.startswith("unchanged ")
    assert path.read_bytes() == before
    assert path.stat().st_mtime_ns == mtime  # not even rewritten
    split = runner.invoke(app, ["gold", "split", "--manifest-dir", str(repo.man)])
    assert split.exit_code == 0
    assert split.output.startswith("unchanged ")
    other = runner.invoke(app, ["gold", "sample", "--letters", "12", "--double-frac", "0.4", *cli])
    assert other.exit_code == 1
    assert "--extend-to" in other.output


def test_gold_sample_noop_recomputes_and_refuses_a_drifted_manifest(repo: Repo) -> None:
    path = repo.man / f"gold-sample-{EXPORT}.json"
    cli = ["--manifest-dir", str(repo.man), "--interim-dir", str(repo.interim)]
    args = ["gold", "sample", "--letters", "10", "--double-frac", "0.4", *cli]
    assert runner.invoke(app, args).output.startswith("unchanged ")
    data = json.loads(path.read_text())
    data["sample_families"][0] = "fam-not-the-one-drawn"
    path.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
    drifted = path.read_bytes()
    res = runner.invoke(app, args)
    assert res.exit_code == 1
    assert "differs from the sample" in res.output
    assert path.read_bytes() == drifted


def test_no_gold_sample_letter_id_appears_in_docs() -> None:
    ids = json.loads((ROOT / "data/manifests/gold-sample-2026-10-05.json").read_text())[
        "letter_ids"
    ]
    # data/gold/<version>/ is frozen gold (letter ids by design, D-025); only its README is a doc
    files = [ROOT / "README.md", ROOT / "data/gold/README.md"] + [
        p for d in ("annotation", "protocols", "docs") for p in (ROOT / d).rglob("*.md")
    ]
    found = [(p.name, i) for p in files for i in ids if i in p.read_text("utf-8")]
    assert not found, found  # Anish annotates the double list blind: no real sample id in docs


def test_abstain_note_final_label_is_checked_against_the_adjudicated_note(repo: Repo) -> None:
    lid = repo.double[0]
    note = "ABSTAIN: not a complete response letter."

    def abstain(g: GoldLetter) -> GoldLetter:
        return g.model_copy(update={"deficiencies": [], "abstain_note": note})

    a1 = [abstain(g) if g.letter_id == lid else g for g in repo.g(repo.sample_ids)]
    adj = [abstain(g) if g.letter_id == lid else g for g in repo.g(repo.sample_ids)]
    rows = (
        _row(f"{lid}#A2:d1", "item", "", "", "removed"),
        _row(lid, "abstain_note", note, "", "anything the log says"),
    )
    _write_log(repo, *rows)
    with pytest.raises(FreezeError, match="abstain_note: final_label 'anything the log says' != "):
        repo.run(a1=a1, adj=adj)
    _write_log(repo, rows[0], _row(lid, "abstain_note", note, "", note))
    repo.run(a1=a1, adj=adj)
    _write_log(repo, rows[0], _row(lid, "note", note, "", note))
    with pytest.raises(FreezeError, match="letter-level row can only carry"):
        repo.run(a1=a1, adj=adj, version="v2")


def test_freeze_refuses_a_bare_or_unprefixed_abstain_note(repo: Repo) -> None:
    lid = repo.single[0]
    for n, note in enumerate(["ABSTAIN:", "ABSTAIN:  ", "not a CRL"]):
        bad = [
            g.model_copy(update={"deficiencies": [], "abstain_note": note})
            if g.letter_id == lid
            else g
            for g in repo.g(repo.sample_ids)
        ]
        with pytest.raises(FreezeError, match="abstain note"):
            repo.run(a1=bad, adj=bad, version=f"v{n + 1}")
