"""Final-review fixes for PR 3: reserved sections, statutes, classify, committed history, recall."""

from __future__ import annotations

import gzip
import json
import re
import shutil
from collections.abc import Mapping
from contextlib import AbstractContextManager, nullcontext
from datetime import date
from io import BytesIO
from pathlib import Path
from typing import IO

import pytest
from typer.testing import CliRunner

from crl_bench.catalogs import ecfr
from crl_bench.catalogs.ecfr import EcfrClient, EcfrError, EcfrHistory
from crl_bench.cli import app
from crl_bench.ingest.snapshot import SnapshotError
from crl_bench.references import resolve as resolve_mod
from crl_bench.references.extract import find_references
from crl_bench.references.resolve import (
    Catalogs,
    classify,
    load_catalogs,
    normalize_title,
    resolve_all,
    resolve_text,
)
from crl_bench.schemas import CitationStatus as S
from crl_bench.schemas import ResolvedReference
from tests.conftest import MANIFESTS, REPO
from tests.unit.test_references import build_cat, sibling_catalog

D = date(2024, 6, 1)


@pytest.fixture
def cat(tmp_path: Path) -> Catalogs:
    return build_cat(tmp_path)


CATALOGS = REPO / "data" / "catalogs"
runner = CliRunner()


# ---- F1: reserved sections and range ids -----------------------------------------------------


def _versions_json(rows: list[dict[str, object]]) -> bytes:
    return json.dumps({"content_versions": rows}).encode()


def _row(ident: str, day: str, *, name: str = "x", removed: bool = False) -> dict[str, object]:
    return {"identifier": ident, "date": day, "name": name, "removed": removed, "type": "section"}


def _history(tmp_path: Path, rows: list[dict[str, object]], **kw: date) -> EcfrHistory:
    cache = tmp_path / "ecfr"
    cache.mkdir(exist_ok=True)
    for part in ecfr.CFR_PARTS:
        mine = [r for r in rows if str(r["identifier"]).startswith(f"{part}.")]
        mine = mine or [_row(f"{part}.1", "2016-12-23")]
        (cache / ecfr.versions_name(part)).write_bytes(_versions_json(mine))
    return EcfrHistory(EcfrClient(tmp_path, opener=_offline), **kw)  # type: ignore[arg-type]


def _offline(url: str, headers: object) -> None:
    raise EcfrError("offline")


def test_reserved_version_is_removed_and_range_ids_are_not_sections(tmp_path: Path) -> None:
    h = _history(
        tmp_path,
        [
            _row("314.120", "2016-12-23", name="§ 314.120 [Reserved]"),
            _row("314.50", "2016-12-23", name="§ 314.50 Content."),
            _row("610.11-610.11a", "2016-12-23", name="§§ 610.11-610.11a [Reserved]"),
            _row("610.48", "2016-12-23", name="§ 610.48 [RESERVED]"),
        ],
    )
    assert h.exists("314.120", D).exists is False
    assert h.exists("314.50", D).exists is True
    assert h.exists("610.48", D).exists is False  # case-insensitive
    assert "610.11-610.11a" not in h._by_section
    assert h.exists("610.11-610.11a", D).exists is False


def test_real_reserved_sections_are_absent(real_catalogs: Catalogs) -> None:
    for sec in ("314.120", "201.311", "600.22", "610.48"):
        res = resolve_text(f"21 CFR {sec}", D, real_catalogs)
        assert res.status is S.VERIFIED_INVALID, sec
    assert resolve_text("21 CFR 314.50", D, real_catalogs).status is S.RESOLVED
    assert not any("-" in s for s in real_catalogs.ecfr._by_section)
    assert resolve_text("21 CFR 610.11-610.11a", D, real_catalogs).status is not S.VERIFIED_INVALID


def test_reserved_section_in_a_pre_history_letter_is_unresolved(real_catalogs: Catalogs) -> None:
    res = resolve_text("21 CFR 314.120", date(2005, 3, 1), real_catalogs)  # clamped
    assert (res.status, res.reason) == (S.UNRESOLVED, "before eCFR history")


# ---- F2: statutes ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "status", "target"),
    [
        ("Section 505 of the Clean Air Act", S.UNRESOLVED, None),
        ("Section 502 of the Social Security Act", S.UNRESOLVED, None),
        ("Section 505(b)(2) of the Controlled Substances Act", S.UNRESOLVED, None),
        ("Section 505-9 of the FD&C Act", S.UNRESOLVED, None),
        ("Section 5051 of the FD&C Act", S.UNRESOLVED, None),
        ("Section 505-1 of the FD&C Act", S.RESOLVED, "FD&C Act 505-1"),
        ("section 505(b)(2) of the FD&C Act", S.RESOLVED, "FD&C Act 505(b)(2)"),
        ("Section 505 of the Federal Food, Drug, and Cosmetic Act", S.RESOLVED, "FD&C Act 505"),
        ("section 351(k) of the Public Health Service Act", S.RESOLVED, "PHS Act 351(k)"),
        ("section 505 of the Act", S.RESOLVED, "FD&C Act 505"),  # bare "the Act", no other Act
        ("section 505 of the Act and the Clean Air Act", S.UNRESOLVED, None),
        ("section 505", S.UNRESOLVED, None),  # no act at all
    ],
)
def test_statute_act_matching(cat: Catalogs, raw: str, status: S, target: str | None) -> None:
    res = resolve_text(raw, D, cat, kind="statute")
    assert res.status is status
    assert res.targets == ([target] if target else [])


def test_statutes_resolve_through_classify_too(cat: Catalogs) -> None:
    for raw, status in (
        ("Section 505-1 of the FD&C Act", S.RESOLVED),
        ("Section 505-9 of the FD&C Act", S.UNRESOLVED),
        ("Section 505 of the Clean Air Act", S.UNRESOLVED),
        ("Section 502 of the Social Security Act", S.UNRESOLVED),
        ("Section 505(b)(2) of the Controlled Substances Act", S.UNRESOLVED),
    ):
        assert resolve_text(raw, D, cat).status is status, raw
    assert resolve_text("Section 505-1 of the FD&C Act", D, cat).targets == ["FD&C Act 505-1"]
    assert [r.raw for r in find_references("see Section 505-1 of the FD&C Act.")] == [
        "Section 505-1 of the FD&C Act"
    ]


def test_statute_other_act_reason(cat: Catalogs) -> None:
    res = resolve_text("Section 505 of the Clean Air Act", D, cat, kind="statute")
    assert res.reason == "act not covered"


# ---- F3: classify ----------------------------------------------------------------------------

_MENTIONS = re.compile(r"CFR|§|\bSections?\s+\d{3}|\b\d{3}[A-Z]?\b.*\bAct\b")


def _garble(title: str) -> str | None:
    """The title with one content word swapped for a word no title contains."""
    words = title.split()
    for i, w in enumerate(words):
        if re.fullmatch(r"[A-Za-z]{6,}", w) and not w.isupper():
            swap = "Zebra" if w[0].isupper() else "zebra"
            return " ".join([*words[:i], swap, *words[i + 1 :]])
    return None


def test_catalog_titles_that_mention_a_cfr_or_statute_resolve_to_themselves(
    real_catalogs: Catalogs,
) -> None:
    titles = [g for g in real_catalogs.guidance if _MENTIONS.search(g.title)]
    assert len(titles) >= 100
    wrong, garbled_ok = [], 0
    for g in titles:
        res = resolve_text(g.title, D, real_catalogs)
        if not (
            res.ref.kind == "fda_guidance"
            and g.guidance_id in res.targets
            and res.status in (S.RESOLVED, S.AMBIGUOUS)
        ):
            wrong.append((g.title, res.ref.kind, res.status.value))
        bad = _garble(g.title)
        if bad is not None:
            garbled_ok += 1
            assert resolve_text(bad, D, real_catalogs).status is not S.RESOLVED, bad
    assert not wrong, wrong[:5]
    assert garbled_ok > 50


@pytest.mark.parametrize(
    ("raw", "kind"),
    [
        ("21 CFR 314.50", "cfr"),
        ("See 21 CFR 314.50.", "cfr"),
        ("**21 CFR 314.50(d)(1)**", "cfr"),
        ("[21 CFR 314.50]", "cfr"),
        ("“§ 314.50”", "cfr"),
        ("21 CFR 314", "cfr"),
        ("see Section 505(b)(2) of the FD&C Act", "statute"),
        ("21 CFR 314.50 and 314.52", "fda_guidance"),  # not a single citation
        ("Electronic Records; 21 CFR Part 11 Questions", "fda_guidance"),
        (
            "Compounding Under Section 503A of the Federal Food, Drug, and Cosmetic Act",
            "fda_guidance",
        ),
    ],
)
def test_classify_routes_only_whole_citations(raw: str, kind: str) -> None:
    assert classify(raw) == kind


def test_unresolved_guidance_reports_its_embedded_citation_without_resolving(
    real_catalogs: Catalogs,
) -> None:
    res = resolve_text("A Made-Up Handbook On 21 CFR 314.50 Submissions", D, real_catalogs)
    assert res.ref.kind == "fda_guidance"
    assert res.status is S.UNRESOLVED  # never resolved because of the embedded citation
    assert "embedded cfr citation" in res.reason
    assert "resolved" in res.reason
    other = resolve_text("Section 505 of the Clean Air Act", D, real_catalogs)
    assert other.status is S.UNRESOLVED
    assert "act not covered" in other.reason


# ---- F4 / F5: committed history, pins, clean clone -------------------------------------------


def _clone(tmp_path: Path) -> tuple[Path, Path]:
    shutil.copytree(MANIFESTS, tmp_path / "data" / "manifests")
    shutil.copytree(CATALOGS, tmp_path / "data" / "catalogs")
    return tmp_path / "data" / "manifests", tmp_path / "data" / "catalogs"


def test_clean_clone_resolves_from_committed_files_only(tmp_path: Path) -> None:
    manifests, catalogs = _clone(tmp_path)  # no data/raw, no data/interim
    loaded = load_catalogs(manifests, catalogs)
    assert resolve_text("21 CFR 314.50(d)(1)", D, loaded).status is S.RESOLVED
    assert resolve_text("21 CFR 314.9999", D, loaded).status is S.VERIFIED_INVALID
    assert resolve_text("ICH Q1A(R2)", D, loaded).status is S.RESOLVED
    assert resolve_text("section 505(b)(2) of the FD&C Act", D, loaded).status is S.RESOLVED
    title = resolve_text(
        "Formal Meetings Between the FDA and Sponsors or Applicants of PDUFA Products", D, loaded
    )
    assert title.status in (S.RESOLVED, S.AMBIGUOUS)
    assert title.ref.kind == "fda_guidance"


def test_tampered_committed_history_is_refused(tmp_path: Path) -> None:
    manifests, catalogs = _clone(tmp_path)
    path = catalogs / "ecfr" / ecfr.versions_name(314)
    data = json.loads(path.read_text("utf-8"))
    data["content_versions"].append(_row("314.50", "2020-01-01", removed=True))
    path.write_text(json.dumps(data), "utf-8")
    with pytest.raises(SnapshotError, match="does not match"):
        load_catalogs(manifests, catalogs)


def test_missing_committed_history_names_the_command(tmp_path: Path) -> None:
    manifests, catalogs = _clone(tmp_path)
    (catalogs / "ecfr" / ecfr.versions_name(201)).unlink()
    with pytest.raises(resolve_mod.CatalogsMissingError, match="catalog cfr"):
        load_catalogs(manifests, catalogs)


def test_committed_history_matches_the_frozen_meta() -> None:
    meta = json.loads(next(MANIFESTS.glob("catalog-cfr-*.meta.json")).read_text("utf-8"))
    for part, sha in meta["versions_sha256"].items():
        import hashlib

        raw = (CATALOGS / "ecfr" / ecfr.versions_name(int(part))).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == sha


def test_cli_missing_letters_prints_one_line_naming_the_command(tmp_path: Path) -> None:
    manifests, catalogs = _clone(tmp_path)
    shutil.copytree(catalogs / "ecfr", tmp_path / "raw" / "ecfr")  # a warm cache: no network
    common = ["--manifest-dir", str(manifests), "--interim-dir", str(tmp_path / "nope")]
    for args in (
        ["references", "letters", "--catalog-dir", str(catalogs), *common,
         "--report-path", str(tmp_path / "r.md")],
        ["catalog", "ich", *common, "--raw-dir", str(tmp_path / "raw")],
        ["catalog", "cfr", *common, "--raw-dir", str(tmp_path / "raw")],
    ):  # fmt: skip
        result = runner.invoke(app, args)
        assert result.exit_code == 1, args
        lines = result.stderr.strip().splitlines()
        assert len(lines) == 1, lines
        assert "extract letters" in lines[0]
        assert "Traceback" not in result.stderr


# ---- F6: empty input -------------------------------------------------------------------------


@pytest.mark.parametrize("raw", ["", "   ", "\n\t ", "**", '""', "[]"])
def test_empty_input_is_unresolved(cat: Catalogs, raw: str) -> None:
    res = resolve_text(raw, D, cat)
    assert (res.status, res.reason, res.targets) == (S.UNRESOLVED, "empty citation", [])


# ---- F7: recall and robustness ---------------------------------------------------------------

FORMAL = "Formal Meetings Between the FDA and Sponsors or Applicants of PDUFA Products"


@pytest.mark.parametrize(
    "raw",
    [
        FORMAL,
        f"*{FORMAL}*",
        f"**{FORMAL}**",
        f"`{FORMAL}`",
        f"_{FORMAL}_",
        f'"{FORMAL}"',
        f"“{FORMAL}”",
        f"[{FORMAL}]",
        f"({FORMAL})",
        f"[{FORMAL}](https://www.fda.gov/x)",
        f"FDA Guidance: {FORMAL}",
        f"Guidance for Industry: {FORMAL}",
        f"See {FORMAL}.",
        f"{FORMAL};",
        f"{FORMAL}4",  # footnote digit glued to the last word
        FORMAL.lower(),
        FORMAL.upper(),
    ],
)
def test_guidance_pre_normalization(cat: Catalogs, raw: str) -> None:
    res = resolve_text(raw, D, cat)
    assert (res.status, res.targets) == (S.RESOLVED, ["formal"]), raw


def test_lowercase_titles_never_cross_siblings(tmp_path: Path) -> None:
    c = sibling_catalog(
        tmp_path,
        [
            "Pediatric Study Design Part II",
            "Pediatric Study Design Part I",
            "Formal Meetings Between the FDA and Sponsors or Applicants of PDUFA Products",
            "Q7A Good Manufacturing Practice Guidance for Active Pharmaceutical Ingredients",
        ],
    )

    def got(query: str) -> ResolvedReference:
        return resolve_text(query, D, c)

    assert got("pediatric study design part i").targets == ["g1"]
    assert got("pediatric study design part ii").targets == ["g0"]
    assert got("pediatric study design part iii").status is S.UNRESOLVED
    assert got(
        "formal meetings between the fda and sponsors or applicants of pdufa products"
    ).targets == ["g2"]
    for wrong in ("mdufa", "bsufa", "xyzufa"):
        res = got(f"formal meetings between the fda and sponsors or applicants of {wrong} products")
        assert res.status is S.UNRESOLVED, wrong
    assert (
        got("q7 good manufacturing practice guidance for active pharmaceutical ingredients").status
        is S.UNRESOLVED
    )
    assert got(
        "q7a good manufacturing practice guidance for active pharmaceutical ingredients"
    ).targets == ["g3"]


def test_footnote_digits_do_not_hide_a_title_that_ends_in_digits(tmp_path: Path) -> None:
    c = sibling_catalog(tmp_path, ["Reference Manual Appendix B2"])
    assert resolve_text("Reference Manual Appendix B2", D, c).targets == ["g0"]


def test_leading_zeros_are_canonicalized(real_catalogs: Catalogs) -> None:
    for raw, target in (("21 CFR 600.03", "21 CFR 600.3"), ("21 CFR 314.050", "21 CFR 314.50")):
        res = resolve_text(raw, D, real_catalogs)
        assert (res.status, res.targets) == (S.RESOLVED, [target]), raw


def test_dates_after_the_freeze_clamp_and_never_invalidate(real_catalogs: Catalogs) -> None:
    fetched = real_catalogs.ecfr.fetch_date
    assert fetched is not None
    future = date(fetched.year + 1, 1, 1)
    ok = resolve_text("21 CFR 314.50", future, real_catalogs)
    assert ok.status is S.RESOLVED
    assert "freeze" in ok.reason
    absent = resolve_text("21 CFR 314.9999", future, real_catalogs)
    assert (absent.status, absent.reason) == (S.UNRESOLVED, "after catalog freeze")
    ex = real_catalogs.ecfr.exists("314.9999", future)
    assert (ex.exists, ex.clamped, ex.after_freeze, ex.as_of) == (None, True, True, fetched)
    # on the fetch date itself nothing is clamped
    assert resolve_text("21 CFR 314.9999", fetched, real_catalogs).status is S.VERIFIED_INVALID


def test_resolve_all_resolves_each_citation_in_free_text(real_catalogs: Catalogs) -> None:
    got = resolve_all(
        "See 21 CFR 210.3, 21 CFR 211.22 and section 505(b)(2) of the FD&C Act; 21 CFR 314.9999.",
        D,
        real_catalogs,
    )
    assert [(r.ref.kind, r.status) for r in got] == [
        ("cfr", S.RESOLVED),
        ("cfr", S.RESOLVED),
        ("statute", S.RESOLVED),
        ("cfr", S.VERIFIED_INVALID),
    ]
    assert resolve_all("nothing to cite here", D, real_catalogs) == []


def test_catalog_side_matching_data_is_precomputed(cat: Catalogs) -> None:
    assert cat.norm_titles == [normalize_title(r.title) for r in cat.guidance]
    assert len(cat.discs) == len(cat.guidance)


def test_query_normalization_input_is_bounded(
    cat: Catalogs,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[int] = []
    real = resolve_mod.normalize_title

    def spy(title: str) -> str:
        seen.append(len(title))
        return real(title)

    monkeypatch.setattr(resolve_mod, "normalize_title", spy)
    res = resolve_text("Formal Meetings " * 50_000, D, cat)
    assert res.status is S.UNRESOLVED
    assert seen
    assert max(seen) <= 2000


def test_ecfr_response_size_is_capped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ecfr, "MAX_RESPONSE_BYTES", 1000)

    def serving(body: bytes) -> ecfr.HeaderOpener:
        def opener(url: str, headers: Mapping[str, str]) -> AbstractContextManager[IO[bytes]]:
            return nullcontext(BytesIO(body))

        return opener

    plain, bomb = serving(b"x" * 5000), serving(gzip.compress(b"0" * 100_000))
    with pytest.raises(EcfrError, match="response exceeds"):
        EcfrClient(tmp_path, plain, sleep=lambda _: None).section_xml(date(2020, 1, 1), "314.50")
    with pytest.raises(EcfrError, match="decompressed response exceeds"):
        EcfrClient(tmp_path, bomb, sleep=lambda _: None).section_xml(date(2020, 1, 1), "314.50")
    assert not (tmp_path / "ecfr").exists()  # nothing oversized was cached


def test_word_order_matters(tmp_path: Path) -> None:
    c = sibling_catalog(tmp_path, ["Acute Bacterial Skin and Skin Structure Infections Treatment"])
    exact = "Acute Bacterial Skin and Skin Structure Infections Treatment"
    assert resolve_text(exact, D, c).targets == ["g0"]
    assert resolve_text("The " + exact, D, c).targets == ["g0"]  # a stopword may come and go
    swapped = "Bacterial Acute Skin and Skin Structure Infections Treatment"
    assert resolve_text(swapped, D, c).status is S.UNRESOLVED


def test_committed_sibling_pairs_are_current() -> None:
    """Fails when the catalog or the matcher changed: run `python -m tests.conftest`."""
    from tests.conftest import _committed_pairs, pairs_key

    assert _committed_pairs(pairs_key()) is not None


# ---- review fixes: measurements, after-freeze paragraph, single verified revision -------------


@pytest.mark.parametrize(
    "text",
    [
        "21 CFR 610.12, and 600.0 ng/mL",
        "21 CFR 211.166 and 211.0 ppm",
        "21 CFR 211.166 and 5.0 ppb",
        "21 CFR 211.166 and 25.0 °C",
        "21 CFR 211.166 and 100.0 IU",
    ],
)
def test_measurement_after_cfr_cite_is_not_a_continuation(cat: Catalogs, text: str) -> None:
    got = resolve_all(text, D, cat)
    assert len(got) == 1
    assert got[0].ref.raw.startswith("21 CFR")
    assert all(r.status is not S.VERIFIED_INVALID for r in got)


def test_after_freeze_paragraph_still_not_checked(cat: Catalogs) -> None:
    r = resolve_text("21 CFR 314.50(d)(1)", date(2026, 12, 1), cat)
    assert r.status is S.RESOLVED
    assert r.reason.endswith("paragraph not checked")


def test_bare_code_one_verified_revision_resolves(cat: Catalogs) -> None:
    r = resolve_text("ICH M7", D, cat)  # M7(R1) unverified, M7(R2) verified
    assert r.status is S.RESOLVED
    assert r.targets == ["M7(R2)"]
    assert resolve_text("ICH Q3C", D, cat).status is S.AMBIGUOUS  # R8 and R9 both verified
