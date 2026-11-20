"""Committed OCR text for scanned guidance: a pinned build input.

A few FDA guidance PDFs have no text layer. Their OCR text is produced once, deliberately, by
``crl-bench corpus ocr --refresh`` (pinned Tesseract, language and psm) and committed under
``data/corpus-inputs/ocr-v1/<pdf sha256>.txt.gz`` with ``ocr-v1.meta.json`` (the engine
fingerprint and the sha256 of each file's plain text). ``corpus build`` only reads these
files, so it needs no Tesseract and its output does not depend on the Tesseract version.

Committing this text is an explicit exception to the text-free rule: FDA guidance is a US
Government work in the public domain (17 U.S.C. 105).

A file holds the raw OCR text of each page joined by a form feed.
"""

from __future__ import annotations

import gzip
import os
import shutil
import subprocess
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib.metadata import version as pkg_version
from pathlib import Path

import pypdfium2.version as pdfium_version
import pytesseract
from pydantic import BaseModel, ConfigDict, ValidationError

from crl_bench.extract.pages import OCR_DPI, OcrEngine, OcrUnavailableError
from crl_bench.hashing import sha256_file, sha256_text
from crl_bench.io import atomic_write_bytes, atomic_write_text, gzip_canonical

OCR_DIRNAME = "ocr-v1"
PAGE_SEP = "\f"
PSM = 3
LANG = "eng"


class OcrInputError(RuntimeError):
    """The committed OCR inputs are missing, malformed or do not match their meta."""


class OcrFile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    pages: int
    text_sha256: str


class OcrMeta(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    engine: str  # recorded in each document's extractor, e.g. tesseract-5.5.3-eng-psm3
    fingerprint: dict[str, str]  # tesseract, traineddata sha, pypdfium2, Pillow, dpi, psm, lang
    files: dict[str, OcrFile]  # pdf sha256 -> pages and sha256 of the uncompressed text


def ocr_paths(inputs_dir: Path) -> tuple[Path, Path]:
    return inputs_dir / OCR_DIRNAME, inputs_dir / f"{OCR_DIRNAME}.meta.json"


def _traineddata() -> Path | None:
    roots = [os.environ.get("TESSDATA_PREFIX", "")]
    roots += ["/opt/homebrew/share/tessdata", "/usr/local/share/tessdata"]
    roots += [str(p) for p in sorted(Path("/usr/share/tesseract-ocr").glob("*/tessdata"))]
    roots += ["/usr/share/tessdata"]
    for root in roots:
        cand = Path(root) / f"{LANG}.traineddata"
        if root and cand.is_file():
            return cand
    return None


def _leptonica() -> str:
    """The Leptonica version Tesseract reports on its second ``--version`` line."""
    out = subprocess.run(
        ["tesseract", "--version"],  # noqa: S607
        capture_output=True,
        text=True,
        check=False,
    )
    for line in (out.stdout + out.stderr).splitlines():
        if "leptonica" in line.lower():
            return line.strip()
    return "unknown"


class PinnedTesseract:
    """The PR 2 Tesseract pipeline with language and psm spelled out and one OpenMP thread."""

    def __init__(self) -> None:
        if shutil.which("tesseract") is None:
            raise OcrUnavailableError("Tesseract not found; install it (brew install tesseract)")
        os.environ["OMP_THREAD_LIMIT"] = "1"  # forced, not defaulted: threads change results
        version = str(pytesseract.get_tesseract_version())
        self.name = f"tesseract-{version}-{LANG}-psm{PSM}"
        data = _traineddata()
        self.fingerprint = {
            "tesseract": version,
            "traineddata_sha256": sha256_file(data) if data else "unknown",
            "pypdfium2": pkg_version("pypdfium2"),
            "pillow": pkg_version("pillow"),
            "pytesseract": pkg_version("pytesseract"),
            "leptonica": _leptonica(),
            "pdfium": str(pdfium_version.PDFIUM_INFO.build),
            "omp_thread_limit": os.environ["OMP_THREAD_LIMIT"],
            "dpi": str(OCR_DPI),
            "psm": str(PSM),
            "lang": LANG,
        }

    def image_to_text(self, image: object) -> str:
        return str(pytesseract.image_to_string(image, lang=LANG, config=f"--psm {PSM}"))


def pages_text(pages: list[str]) -> str:
    return PAGE_SEP.join(p.replace(PAGE_SEP, "\n").rstrip(PAGE_SEP) for p in pages)


@dataclass(frozen=True, slots=True)
class OcrStore:
    """Read access to the committed OCR text."""

    directory: Path
    meta: OcrMeta

    def pages(self, pdf_sha256: str) -> list[str] | None:
        entry = self.meta.files.get(pdf_sha256)
        if entry is None:
            return None
        path = self.directory / f"{pdf_sha256}.txt.gz"
        try:
            text = gzip.decompress(path.read_bytes()).decode("utf-8")
        except OSError as exc:
            raise OcrInputError(f"{path}: cannot read committed OCR text") from exc
        if sha256_text(text) != entry.text_sha256:
            raise OcrInputError(f"{path.name} does not match {OCR_DIRNAME}.meta.json")
        return text.split(PAGE_SEP)


def load_ocr(inputs_dir: Path) -> OcrStore | None:
    """The committed OCR inputs, or ``None`` when there are none."""
    directory, meta_path = ocr_paths(inputs_dir)
    if not meta_path.is_file():
        return None
    try:
        return OcrStore(directory, OcrMeta.model_validate_json(meta_path.read_text("utf-8")))
    except (OSError, ValidationError) as exc:
        raise OcrInputError(f"{meta_path}: unreadable: {exc}") from exc


def refresh_ocr(
    pdfs: Mapping[str, bytes],
    inputs_dir: Path,
    engine: OcrEngine,
    fingerprint: Mapping[str, str],
    ocr_pages: Callable[[bytes, OcrEngine], list[str]],
) -> list[str]:
    """OCR every PDF (``sha -> bytes``), rewrite the committed inputs, return a diff summary.

    ``ocr_pages(pdf_bytes, engine)`` yields the raw page texts.
    """
    if not pdfs:
        raise OcrInputError("no scanned PDFs found; refusing to delete the committed OCR text")
    directory, meta_path = ocr_paths(inputs_dir)
    before = load_ocr(inputs_dir)
    old = before.meta.files if before else {}
    fresh = directory.with_name(f".{directory.name}.new")
    shutil.rmtree(fresh, ignore_errors=True)
    files: dict[str, OcrFile] = {}
    summary: list[str] = []
    for sha, data in sorted(pdfs.items()):
        pages = ocr_pages(data, engine)
        text = pages_text(pages)
        atomic_write_bytes(fresh / f"{sha}.txt.gz", gzip_canonical(text.encode("utf-8")))
        files[sha] = OcrFile(pages=len(pages), text_sha256=sha256_text(text))
        was = old.get(sha)
        same = was is not None and was.text_sha256 == files[sha].text_sha256
        state = "new" if was is None else "same" if same else "CHANGED"
        summary.append(f"{sha[:12]} {state} ({len(pages)} pages, {len(text)} chars)")
    summary += [f"{gone[:12]} removed" for gone in sorted(set(old) - set(files))]
    stale = directory.with_name(f".{directory.name}.old")
    shutil.rmtree(stale, ignore_errors=True)
    if directory.exists():
        directory.rename(stale)  # the swap: the complete new set replaces the old one
    fresh.rename(directory)
    shutil.rmtree(stale, ignore_errors=True)
    meta = OcrMeta(engine=engine.name, fingerprint=dict(fingerprint), files=files)
    atomic_write_text(meta_path, meta.model_dump_json(indent=2) + "\n")
    if before is not None and before.meta.fingerprint != meta.fingerprint:
        summary.append("engine fingerprint changed: " + str(meta.fingerprint))
    return summary


def update_fingerprint(inputs_dir: Path, fingerprint: Mapping[str, str]) -> None:
    """Rewrite only the engine fingerprint (metadata); the committed text is untouched."""
    store = load_ocr(inputs_dir)
    if store is None:
        raise OcrInputError("no committed OCR inputs to update")
    meta = store.meta.model_copy(update={"fingerprint": dict(fingerprint)})
    atomic_write_text(ocr_paths(inputs_dir)[1], meta.model_dump_json(indent=2) + "\n")


__all__ = [
    "OcrFile",
    "OcrInputError",
    "OcrMeta",
    "OcrStore",
    "PinnedTesseract",
    "load_ocr",
    "ocr_paths",
    "pages_text",
    "refresh_ocr",
    "update_fingerprint",
]
