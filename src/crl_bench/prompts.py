"""Versioned prompt templates and injection-safe rendering.

A prompt file is UTF-8 markdown: a system section, a line that is exactly
``---USER---``, then a ``string.Template`` user section. The sha256 covers the raw
file bytes, so any edit to a prompt is detectable in the provenance of every output.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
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
_TAGS: Final = ("letter", "deficiency", "fda_requests", "passages", "passage")
PASSAGES_FIELD: Final = "passages_block"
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
    # ``passages_block`` is built by ``passages_block`` below, which neutralizes each passage once.
    block = fields.get(PASSAGES_FIELD)
    if PASSAGES_FIELD in fields and not isinstance(block, PassagesBlock):
        raise PromptError(f"{template.name}: {PASSAGES_FIELD} must come from passages_block()")
    safe = {
        key: value if key == PASSAGES_FIELD else neutralize(value) for key, value in fields.items()
    }
    out = Template(template.user_template).substitute(safe)
    for tag in _TAGS:
        present = f"<{tag}>" in template.user_template or f"</{tag}>" in template.user_template
        if present and (out.count(f"<{tag}>") != 1 or out.count(f"</{tag}>") != 1):
            raise PromptError(f"{template.name}: <{tag}> delimiter must appear exactly once")
    if isinstance(block, PassagesBlock):
        n = getattr(block, "n_passages", None)
        if not isinstance(n, int):
            raise PromptError(f"{template.name}: the passages block carries no passage count")
        if out.count("<passage id=") != n or out.count("</passage>") != n:
            raise PromptError(f"{template.name}: passage delimiters do not match {n} passages")
    return out


_BUILD: Final = object()


class PassagesBlock(str):
    """The rendered ``<passage>`` elements. Only ``passages_block()`` builds one; it carries the
    number of passages so ``render`` can check the openers and closers it finds. Frozen: no
    attribute can be set afterwards; copy and pickle rebuild it with the same count."""

    n_passages: int

    def __new__(cls, text: str, n_passages: int, *, _token: object = None) -> PassagesBlock:
        if _token is not _BUILD:
            raise PromptError("a PassagesBlock is built only by passages_block()")
        obj = super().__new__(cls, text)
        object.__setattr__(obj, "n_passages", n_passages)
        return obj

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("a PassagesBlock is frozen")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("a PassagesBlock is frozen")

    def __reduce__(self) -> tuple[Callable[[str, int], PassagesBlock], tuple[str, int]]:
        return (_rebuild_block, (str(self), self.n_passages))


def _rebuild_block(text: str, n_passages: int) -> PassagesBlock:
    return PassagesBlock(text, n_passages, _token=_BUILD)


def passages_block(passages: Sequence[tuple[str, str]]) -> PassagesBlock:
    """``<passage id="ID">text</passage>`` per (id, stored text), text neutralized here, once."""
    lines = []
    for chunk_id, text in passages:
        if any(ch in chunk_id for ch in '"<>&\n'):
            raise PromptError(f"passage id {chunk_id!r} is not attribute-safe")
        lines.append(f'<passage id="{chunk_id}">{neutralize(text)}</passage>')
    return PassagesBlock("\n".join(lines), len(lines), _token=_BUILD)


def render_with_passages(
    template: PromptTemplate, deficiency_text: str, passages: Sequence[tuple[str, str]]
) -> str:
    """The RAG user message (``render`` checks the delimiters and the passage count)."""
    return render(
        template, deficiency_text=deficiency_text, **{PASSAGES_FIELD: passages_block(passages)}
    )
