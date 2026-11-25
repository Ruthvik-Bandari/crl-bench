from __future__ import annotations

from hypothesis import given
from hypothesis import strategies as st

from crl_bench.extract.normalize import normalize_text


def test_crlf_then_lone_cr_become_lf() -> None:
    assert normalize_text("a\r\nb\rc\n\rd") == "a\nb\nc\n\nd"


def test_fffe_and_one_following_newline_are_removed() -> None:
    assert normalize_text("hyphen\ufffe\nated") == "hyphenated"
    assert normalize_text("a\ufffe\n\nb") == "a\nb"
    assert normalize_text("a\ufffeb") == "ab"
    assert normalize_text("a\ufffe\r\nb") == "ab"  # CRLF is folded first


def test_c0_controls_other_than_newline_and_tab_become_a_space() -> None:
    assert normalize_text("a\x00b\x0bc\x0cd\x1fe") == "a b c d e"
    assert normalize_text("a\tb\nc") == "a\tb\nc"


def test_private_use_becomes_bullet() -> None:
    assert normalize_text("\ue000x\uf8ff\ue123") == "\u2022x\u2022\u2022"


def test_nfc() -> None:
    assert normalize_text("cafe\u0301") == "caf\u00e9"


@given(st.text())
def test_idempotent(s: str) -> None:
    once = normalize_text(s)
    assert normalize_text(once) == once


@given(st.text(alphabet="a\r\n\ufffe\x0c\ue001e\u0301 "))
def test_idempotent_on_hostile_alphabet(s: str) -> None:
    once = normalize_text(s)
    assert normalize_text(once) == once
    assert "\r" not in once
    assert "\ufffe" not in once
