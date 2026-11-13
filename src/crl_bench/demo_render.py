"""Markdown and self-contained HTML renderings of a ``DemoReport``.

Letter text and model output are untrusted: every dynamic string is escaped (HTML entities in both
formats, so a markdown viewer that passes raw HTML through cannot run it either).
"""

from __future__ import annotations

import html
import re

from crl_bench.demo import Citation, DeficiencyView, DemoReport, Location

NO_TEXT = "text not available locally"
_NO_TEXT_HTML = f"<span class=mut>{NO_TEXT}</span>"
_EXCERPT = 600


# C0 (except tab, newline), DEL and C1 controls: model output must not drive the terminal.
_CTRL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def _clean(s: str) -> str:
    return _CTRL.sub("", s)


def _one(s: str) -> str:
    return " ".join(s.split())


def _excerpt(s: str) -> str:
    s = _one(s)
    return s if len(s) <= _EXCERPT else s[:_EXCERPT] + "..."


def _where(loc: Location | None) -> str:
    if loc is None:
        return "position unknown (letter text not available locally)"
    if loc.start is None:
        return "quote not found in the letter text"
    page = f"page {loc.page}, " if loc.page else ""
    return f"{page}chars {loc.start}-{loc.end} (match tier {loc.match_tier})"


def _cite_head(c: Citation) -> str:
    where = c.doc_id + (f"#{c.section}" if c.section else "")
    if c.title is None:
        return f"{where} (document not in the corpus manifest)"
    return f"{where} - {_one(c.title)} ({c.kind} {c.source_id})"


def _header(r: DemoReport) -> list[str]:
    return [
        f"letter {r.letter_id}",
        f"model {r.model} @ {r.model_version}; condition {r.condition}; trial {r.trial}; "
        f"matrices {', '.join(r.matrices)}",
    ]


# --- markdown -------------------------------------------------------------------------------


def _m(s: str) -> str:
    return html.escape(_clean(s), quote=False)


def render_markdown(r: DemoReport) -> str:
    out = [f"# CRL demo: {_m(r.letter_id)}", ""]
    out += [f"- {_m(x)}" for x in _header(r)[1:]]
    out += ["- Draft for a qualified regulatory reviewer; not regulatory advice.", ""]
    if r.abstain_reason:
        out += [f"T1 abstained: {_m(_one(r.abstain_reason))}", ""]
    for n in r.notes:
        out.append(f"> note: {_m(_one(n))}")
    out.append("")
    for d in r.deficiencies:
        out += _md_deficiency(d)
    return "\n".join(out).rstrip() + "\n"


def _md_cites(cites: list[Citation], pad: str) -> list[str]:
    out = []
    for c in cites:
        out.append(f"{pad}- `{_m(c.id)}`: {_m(_cite_head(c))}")
        out.append(f"{pad}  > {_m(_excerpt(c.text)) if c.text else NO_TEXT}")
    return out


def _md_deficiency(d: DeficiencyView) -> list[str]:
    cls = d.classification
    cat = f" ({_m(cls.primary_category)})" if cls else ""
    out = [f"## {d.index}. {_m(_one(d.summary))}{cat}", ""]
    out += [f"> {_m(line)}" for line in d.quote.splitlines() or [d.quote]]
    out += ["", f"Location: {_m(_where(d.location))}", ""]
    if d.fda_requests:
        out.append("FDA requests:")
        out += [f"{i}. {_m(_one(q))}" for i, q in enumerate(d.fda_requests)]
        out.append("")
    if cls:
        sec = f"; secondary {_m(cls.secondary_category)}" if cls.secondary_category else ""
        out.append(f"Category: {_m(cls.primary_category)}{sec}; confidence {cls.confidence:.2f}")
        if cls.abstain_reason:
            out.append(f"Abstained: {_m(_one(cls.abstain_reason))}")
        for ref in cls.references:
            out.append(f"- Guidance: {_m(_one(ref.reference))}")
            out += _md_cites(ref.citations, "  ")
        out.append("")
    else:
        out += ["Category: not in the cache.", ""]
    p = d.plan
    if p is None:
        return [*out, "Remediation plan: not in the cache.", ""]
    out.append(f"Remediation plan: {_m(p.status)}")
    if p.abstain_reason:
        out.append(f"Abstained: {_m(_one(p.abstain_reason))}")
    for i, a in enumerate(p.actions, 1):
        out.append(f"{i}. {_m(_one(a.action))} [{_m(a.basis)}]")
        if a.addresses:
            out.append(f"   - addresses: {'; '.join(_m(_one(x)) for x in a.addresses)}")
        out += _md_cites(a.citations, "   ")
    for label, items in (
        ("Assumptions", p.assumptions),
        ("Missing information", p.missing_information),
    ):
        if items:
            out += ["", f"{label}:", *[f"- {_m(_one(x))}" for x in items]]
    return [*out, ""]


# --- html -----------------------------------------------------------------------------------

_CSS = """
:root{color-scheme:light dark;--fg:#1c1c1e;--bg:#fff;--mut:#5b5b63;--bd:#d0d0d6;--ac:#0b57d0}
@media (prefers-color-scheme:dark){
:root{--fg:#ececf0;--bg:#16161a;--mut:#a0a0aa;--bd:#33333b;--ac:#8ab4f8}}

body{margin:0 auto;max-width:56rem;padding:1rem 16px 3rem;background:var(--bg);color:var(--fg);
font:16px/1.5 system-ui,sans-serif}
h1{font-size:1.4rem}h2{font-size:1.1rem;margin-top:2rem}
blockquote{margin:.5rem 0;padding:.25rem .75rem;border-left:3px solid var(--bd);
white-space:pre-wrap;overflow-wrap:anywhere}
.mut{color:var(--mut)}.tag{border:1px solid var(--bd);border-radius:4px;padding:0 .35rem;
font-size:.85em}
code{overflow-wrap:anywhere}li{margin:.4rem 0}.note{color:var(--ac)}
"""


def _h(s: str) -> str:
    return html.escape(_clean(s), quote=True)


def _html_cites(cites: list[Citation]) -> str:
    if not cites:
        return ""
    rows = "".join(
        f"<li><code>{_h(c.id)}</code> {_h(_cite_head(c))}<blockquote>"
        f"{_h(_excerpt(c.text)) if c.text else _NO_TEXT_HTML}</blockquote></li>"
        for c in cites
    )
    return f"<ul>{rows}</ul>"


def _html_deficiency(d: DeficiencyView) -> str:
    cls, p = d.classification, d.plan
    b = [
        f"<h2>{d.index}. {_h(_one(d.summary))}"
        + (f" <span class=tag>{_h(cls.primary_category)}</span>" if cls else "")
        + "</h2>",
        f"<blockquote>{_h(d.quote)}</blockquote>",
        f"<p class=mut>Location: {_h(_where(d.location))}</p>",
    ]
    if d.fda_requests:
        b.append(
            "<p>FDA requests:</p><ol start=0>"
            + "".join(f"<li>{_h(_one(q))}</li>" for q in d.fda_requests)
            + "</ol>"
        )
    if cls:
        sec = f"; secondary {_h(cls.secondary_category)}" if cls.secondary_category else ""
        b.append(
            f"<p>Category: {_h(cls.primary_category)}{sec}; confidence {cls.confidence:.2f}</p>"
        )
        if cls.abstain_reason:
            b.append(f"<p>Abstained: {_h(_one(cls.abstain_reason))}</p>")
        for ref in cls.references:
            b.append(f"<p>Guidance: {_h(_one(ref.reference))}</p>{_html_cites(ref.citations)}")
    else:
        b.append("<p class=mut>Category: not in the cache.</p>")
    if p is None:
        b.append("<p class=mut>Remediation plan: not in the cache.</p>")
        return "<section>" + "".join(b) + "</section>"
    b.append(f"<p>Remediation plan: <span class=tag>{_h(p.status)}</span></p>")
    if p.abstain_reason:
        b.append(f"<p>Abstained: {_h(_one(p.abstain_reason))}</p>")
    items = []
    for a in p.actions:
        add = (
            f"<br><span class=mut>addresses: {_h('; '.join(_one(x) for x in a.addresses))}</span>"
            if a.addresses
            else ""
        )
        items.append(
            f"<li>{_h(_one(a.action))} <span class=tag>{_h(a.basis)}</span>{add}"
            f"{_html_cites(a.citations)}</li>"
        )
    b.append("<ol>" + "".join(items) + "</ol>")
    for label, xs in (
        ("Assumptions", p.assumptions),
        ("Missing information", p.missing_information),
    ):
        if xs:
            b.append(
                f"<p>{label}:</p><ul>" + "".join(f"<li>{_h(_one(x))}</li>" for x in xs) + "</ul>"
            )
    return "<section>" + "".join(b) + "</section>"


def render_html(r: DemoReport) -> str:
    head = _header(r)
    notes = "".join(f"<p class=note>note: {_h(_one(n))}</p>" for n in r.notes)
    abstain = f"<p>T1 abstained: {_h(_one(r.abstain_reason))}</p>" if r.abstain_reason else ""
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; '
        "style-src 'unsafe-inline'\">"
        f"<title>CRL demo {_h(r.letter_id)}</title><style>{_CSS}</style></head><body>"
        f"<h1>CRL demo: {_h(r.letter_id)}</h1><p class=mut>{_h(head[1])}<br>"
        "Draft for a qualified regulatory reviewer; not regulatory advice.</p>"
        f"{abstain}{notes}{''.join(_html_deficiency(d) for d in r.deficiencies)}</body></html>\n"
    )
