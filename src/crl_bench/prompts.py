"""Versioned prompt templates and injection-safe rendering.

A prompt file is UTF-8 markdown: a system section, a line that is exactly
``---USER---``, then a ``string.Template`` user section. The sha256 covers the raw
file bytes, so any edit to a prompt is detectable in the provenance of every output.
"""

from __future__ import annotations

import re
from pathlib import Path
from string import Template
from typing import Final

from pydantic import BaseModel, ConfigDict

from crl_bench.hashing import sha256_bytes

PROMPTS_DIR: Final = Path(__file__).resolve().parents[2] / "prompts"
USER_MARKER: Final = "---USER---"
_NAME_RE = re.compile(r"^(?P<stem>.+)\.(?P<version>v\d+)$")
# Opening or closing delimiter tags, any case. Group 1 is the "<" (plus optional "/").
_OPEN: Final = chr(0x2039)  # single left-pointing angle quotation mark
_TAGS: Final = ("letter", "deficiency")
_GAP = "[\\s\u200b-\u200d\u2060]*"
# "<" or its fullwidth / small-form lookalikes, optional gap, optional "/", optional gap, tag name.
_DELIMITER_RE = re.compile(
    "([<\uff1c\ufe64])(?=" + _GAP + "/?" + _GAP + "(?:" + "|".join(_TAGS) + r")\b)",
    re.IGNORECASE,
)
_C0_RE = re.compile("[\x00-\x08\x0b-\x1f]")


class PromptError(ValueError):
    """Malformed prompt file, or a render that does not match its template."""


class PromptTemplate(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    version: str
    system: str
    user_template: str
    sha256: str


def load_prompt(name: str, prompts_dir: Path | None = None) -> PromptTemplate:
    """Load ``<name>.md`` (e.g. ``t1_extraction.v1``); version comes from the name."""
    match = _NAME_RE.match(name)
    if match is None:
        raise PromptError(f"prompt name {name!r} must end in a version such as '.v1'")
    raw = ((prompts_dir or PROMPTS_DIR) / f"{name}.md").read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        raise PromptError(f"{name}: UTF-8 BOM not allowed")
    if b"\r" in raw:
        raise PromptError(f"{name}: carriage returns not allowed (use LF)")
    lines = raw.decode("utf-8").split("\n")
    if lines.count(USER_MARKER) != 1:
        raise PromptError(f"{name}: expected exactly one line {USER_MARKER!r}")
    idx = lines.index(USER_MARKER)
    return PromptTemplate(
        name=name,
        version=match["version"],
        system="\n".join(lines[:idx]).strip(),
        user_template="\n".join(lines[idx + 1 :]).strip(),
        sha256=sha256_bytes(raw),
    )


def neutralize(text: str) -> str:
    """Defang delimiter tags (and lookalikes) by swapping ``<`` for U+2039; drop C0 controls."""
    return _DELIMITER_RE.sub(_OPEN, _C0_RE.sub("\ufffd", text))


def render(template: PromptTemplate, **fields: str) -> str:
    """Return the user message. Missing or extra fields raise; data is substituted once."""
    expected = set(Template(template.user_template).get_identifiers())
    if set(fields) != expected:
        raise PromptError(
            f"{template.name}: fields {sorted(fields)} != placeholders {sorted(expected)}"
        )
    safe = {key: neutralize(value) for key, value in fields.items()}
    out = Template(template.user_template).substitute(safe)
    for tag in _TAGS:
        present = f"<{tag}>" in template.user_template or f"</{tag}>" in template.user_template
        if present and (out.count(f"<{tag}>") != 1 or out.count(f"</{tag}>") != 1):
            raise PromptError(f"{template.name}: <{tag}> delimiter must appear exactly once")
    return out
