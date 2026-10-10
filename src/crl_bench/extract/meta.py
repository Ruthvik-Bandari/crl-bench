"""Record which tool versions produced an extraction, so drift is visible in git."""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
from collections.abc import Callable, Mapping
from datetime import date
from pathlib import Path

import pypdfium2.version as pdfium_version

from crl_bench.hashing import sha256_file
from crl_bench.schemas import ExtractionMeta, PageText, PlatformInfo

_TRAINEDDATA = "eng.traineddata"
_LIST_LANGS_DIR = re.compile(r'"([^"]+)"')


def tesseract_list_langs() -> str:
    exe = shutil.which("tesseract")
    if exe is None:
        return ""
    try:
        done = subprocess.run(  # noqa: S603
            [exe, "--list-langs"], capture_output=True, text=True, check=False, timeout=30
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return done.stdout + done.stderr


def tessdata_sha256(
    env: Mapping[str, str] | None = None,
    list_langs: Callable[[], str] = tesseract_list_langs,
) -> str | None:
    """sha256 of the ``eng.traineddata`` Tesseract reads: TESSDATA_PREFIX, else --list-langs."""
    env = os.environ if env is None else env
    candidates: list[Path] = []
    if prefix := env.get("TESSDATA_PREFIX"):
        candidates += [Path(prefix) / _TRAINEDDATA, Path(prefix) / "tessdata" / _TRAINEDDATA]
    elif match := _LIST_LANGS_DIR.search(list_langs()):
        candidates.append(Path(match.group(1)) / _TRAINEDDATA)
    for path in candidates:
        if path.is_file():
            return sha256_file(path)
    return None


def build_meta(
    letters_export: date,
    pages_version: str,
    letters_version: str,
    pages: list[PageText],
    manifest_sha256: str,
    tessdata: str | None,
) -> ExtractionMeta:
    return ExtractionMeta(
        letters_export_date=letters_export,
        pages_extractor_version=pages_version,
        letters_extractor_version=letters_version,
        ocr_engines=sorted({p.ocr_engine for p in pages if p.ocr_engine is not None}),
        pypdfium2_version=pdfium_version.PYPDFIUM_INFO.version,
        pdfium_version=pdfium_version.PDFIUM_INFO.version,
        tessdata_sha256=tessdata,
        platform=PlatformInfo(
            system=platform.system(),
            machine=platform.machine(),
            python=platform.python_version(),
        ),
        manifest_sha256=manifest_sha256,
    )
