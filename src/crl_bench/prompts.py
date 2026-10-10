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
_DELIMITER_RE = re.compile(r"<(/?\s*(?:letter|deficiency))", re.IGNORECASE)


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
    """Replace the ``<`` of any letter/deficiency delimiter tag with U+2039."""
    return _DELIMITER_RE.sub(lambda m: _OPEN + m.group(1), text)


def render(template: PromptTemplate, **fields: str) -> str:
    """Return the user message. Missing or extra fields raise; data is substituted once."""
    expected = set(Template(template.user_template).get_identifiers())
    if set(fields) != expected:
        raise PromptError(
            f"{template.name}: fields {sorted(fields)} != placeholders {sorted(expected)}"
        )
    safe = {key: neutralize(value) for key, value in fields.items()}
    out = Template(template.user_template).substitute(safe)
    # Verify single expansion: stripping every value from the output must leave exactly
    # the template's literal text (no data was re-expanded or altered by substitution).
    literal = Template(template.user_template).substitute(dict.fromkeys(safe, ""))
    remainder = out
    for value in sorted(safe.values(), key=len, reverse=True):
        remainder = remainder.replace(value, "")
    if len(remainder) > len(literal) or any(v not in out for v in safe.values()):
        raise PromptError(f"{template.name}: render verification failed")
    return out
