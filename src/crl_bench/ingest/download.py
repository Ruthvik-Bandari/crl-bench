"""Verified, atomic HTTPS downloads restricted to official FDA hosts."""

from __future__ import annotations

import hashlib
import urllib.request
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass
from http.client import HTTPMessage
from pathlib import Path
from typing import IO
from urllib.parse import urlparse

from crl_bench import __version__
from crl_bench.hashing import sha256_file

ALLOWED_HOSTS = frozenset(
    {
        "api.fda.gov",
        "download.open.fda.gov",
        "www.fda.gov",
        "www.ecfr.gov",
        "database.ich.org",
    }
)
_CHUNK = 1 << 20
_TIMEOUT_S = 120

Opener = Callable[[str], AbstractContextManager[IO[bytes]]]


class DownloadError(RuntimeError):
    pass


class ShaMismatchError(DownloadError):
    """The downloaded bytes do not hash to the pinned sha256 (upstream changed)."""


@dataclass(frozen=True, slots=True)
class Downloaded:
    path: Path
    sha256: str
    size: int
    reused: bool


def check_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname not in ALLOWED_HOSTS:
        raise DownloadError(f"refusing to fetch {url!r}: only https on {sorted(ALLOWED_HOSTS)}")


class CheckedRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Applies the host/scheme allowlist to every redirect target."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def https_open(
    url: str, headers: Mapping[str, str] | None = None
) -> AbstractContextManager[IO[bytes]]:
    check_url(url)
    # A caller-supplied Host would let a request to an allowlisted URL reach another host.
    headers = {k: v for k, v in (headers or {}).items() if k.lower() != "host"}
    headers["User-Agent"] = f"crl-bench/{__version__}"
    request = urllib.request.Request(url, headers=headers)  # noqa: S310 (scheme checked above)
    director = urllib.request.build_opener(CheckedRedirectHandler)
    response = director.open(request, timeout=_TIMEOUT_S)  # ``Any`` in typeshed
    check_url(response.geturl())
    result: AbstractContextManager[IO[bytes]] = response
    return result


def fetch_bytes(url: str, opener: Opener = https_open) -> bytes:
    with opener(url) as response:
        return response.read()


def download(
    url: str,
    dest: Path,
    *,
    expected_sha256: str | None = None,
    opener: Opener = https_open,
) -> Downloaded:
    """Stream ``url`` to ``dest`` atomically.

    An existing ``dest`` is reused only when ``expected_sha256`` is given and matches, so
    an interrupted or tampered file is never silently trusted.
    """
    if dest.is_file() and expected_sha256 is not None and sha256_file(dest) == expected_sha256:
        return Downloaded(dest, expected_sha256, dest.stat().st_size, reused=True)

    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    digest = hashlib.sha256()
    size = 0
    try:
        with opener(url) as response, part.open("wb") as out:
            while chunk := response.read(_CHUNK):
                digest.update(chunk)
                out.write(chunk)
                size += len(chunk)
    except BaseException:
        part.unlink(missing_ok=True)
        raise

    sha = digest.hexdigest()
    if size == 0:
        part.unlink()
        raise DownloadError(f"{url} returned an empty body")
    if expected_sha256 is not None and sha != expected_sha256:
        part.unlink()
        raise ShaMismatchError(f"{url}: sha256 {sha} != expected {expected_sha256}")
    part.replace(dest)
    return Downloaded(dest, sha, size, reused=False)
