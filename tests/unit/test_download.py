from __future__ import annotations

import io
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from http.client import HTTPMessage
from pathlib import Path
from typing import IO

import pytest

from crl_bench.hashing import sha256_bytes
from crl_bench.ingest.download import (
    CheckedRedirectHandler,
    DownloadError,
    Opener,
    check_url,
    download,
)

URL = "https://download.open.fda.gov/x.zip"


def opener_for(body: bytes, calls: list[str] | None = None) -> Opener:
    @contextmanager
    def _open(url: str) -> Iterator[IO[bytes]]:
        if calls is not None:
            calls.append(url)
        yield io.BytesIO(body)

    return _open


class _Boom(io.BytesIO):
    def read(self, size: int | None = -1) -> bytes:
        raise ConnectionResetError("network dropped")


@pytest.mark.parametrize(
    "url",
    [
        "http://download.open.fda.gov/x.zip",
        "https://evil.example.com/x.zip",
        "file:///etc/passwd",
        "https://download.open.fda.gov.evil.com/x.zip",
    ],
)
def test_rejects_non_fda_or_non_https(url: str) -> None:
    with pytest.raises(DownloadError, match="refusing"):
        check_url(url)


def test_downloads_and_hashes(tmp_path: Path) -> None:
    body = b"payload" * 1000
    got = download(URL, tmp_path / "a.zip", opener=opener_for(body))
    assert got.sha256 == sha256_bytes(body)
    assert got.size == len(body)
    assert (tmp_path / "a.zip").read_bytes() == body
    assert not got.reused


def test_reuses_file_only_when_hash_matches(tmp_path: Path) -> None:
    body = b"abc"
    dest = tmp_path / "a.zip"
    dest.write_bytes(body)
    calls: list[str] = []
    got = download(URL, dest, expected_sha256=sha256_bytes(body), opener=opener_for(b"", calls))
    assert got.reused
    assert calls == []

    dest.write_bytes(b"corrupted")
    got = download(URL, dest, expected_sha256=sha256_bytes(body), opener=opener_for(body, calls))
    assert not got.reused
    assert dest.read_bytes() == body


def test_hash_mismatch_leaves_no_file(tmp_path: Path) -> None:
    dest = tmp_path / "a.zip"
    with pytest.raises(DownloadError, match="expected"):
        download(URL, dest, expected_sha256="0" * 64, opener=opener_for(b"new bytes"))
    assert list(tmp_path.iterdir()) == []


def test_interrupted_download_leaves_no_partial(tmp_path: Path) -> None:
    @contextmanager
    def broken(url: str) -> Iterator[IO[bytes]]:
        yield _Boom()

    with pytest.raises(ConnectionResetError):
        download(URL, tmp_path / "a.zip", opener=broken)
    assert list(tmp_path.iterdir()) == []


def test_empty_body_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(DownloadError, match="empty"):
        download(URL, tmp_path / "a.zip", opener=opener_for(b""))
    assert list(tmp_path.iterdir()) == []


def _redirect(newurl: str) -> urllib.request.Request | None:
    return CheckedRedirectHandler().redirect_request(
        urllib.request.Request(URL), io.BytesIO(), 302, "Found", HTTPMessage(), newurl
    )


@pytest.mark.parametrize(
    "newurl",
    ["https://evil.example.com/x", "http://download.open.fda.gov/x"],
)
def test_redirect_to_disallowed_target_is_refused(newurl: str) -> None:
    with pytest.raises(DownloadError, match="refusing"):
        _redirect(newurl)


def test_redirect_to_allowed_target_is_followed() -> None:
    new = _redirect("https://download.open.fda.gov/y")
    assert new is not None
    assert new.full_url == "https://download.open.fda.gov/y"
