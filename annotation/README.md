# Annotation with Label Studio

Gold labels come only from humans. Code suggests (Label Studio *predictions*) and validates
(`annotate import`); it never creates an annotation. Read `protocols/annotation.md` first; it is
binding for every field.

## 1. Install Label Studio (separate venv, not a project dependency)

```bash
python3 -m venv ~/.venvs/label-studio
~/.venvs/label-studio/bin/pip install label-studio
~/.venvs/label-studio/bin/label-studio start     # http://localhost:8080
```

Never add `label-studio` to `pyproject.toml`; the repo only produces config and JSON files.

## 2. Create the project and import the config

1. Create a project in the UI. Under Labeling Interface > Code, paste
   `annotation/labelstudio/config.xml` and save.
2. The `Text` tag must keep `saveTextResult="yes"`: without it Label Studio stores no region text
   and every span fails the exact-quote check. Labels: `DEFICIENCY`, `FDA_REQUEST` (link each request to its deficiency with a relation,
   request to deficiency). Per deficiency: `primary_category` (required), `secondary_category`,
   the `UNREADABLE` checkbox, up to 3 reference lines (`<text> | named_in_letter` or
   `<text> | annotator_chosen`), and a note. The letter-level `ABSTAIN` field is only for an
   unreadable or incomplete letter.

## 3. Export tasks and load them

```bash
uv run crl-bench annotate export-tasks --letters crl-nda212479-20211222,crl-bla125840-20260207
# default output: annotation/tasks/tasks.json (git-ignored)
```

Many letters get no suggestions; segment these by hand.
Only numbered items are proposed by default; `--headings` also proposes unnumbered discipline
sections (coarse, often several findings). Sections headed "additional comments" or "not
approvability issues" are skipped (codebook E9). `--letters` takes ids (repeat the option or comma-separate). `--split dev|test|sample|double` exports the
letters of a split from `crl-bench gold split` and `crl-bench gold sample`. In the project, Import and upload the tasks JSON. Each task has the
letter text, `letter_id`, `text_sha256` and a prediction (model_version `presegmenter-v2`, or
`silver-refs-v1` when letter-cited references are attached). Predictions are rule-based
suggestions: accept, edit or delete each one. What you submit is yours.

Migration: exports made with tasks that carry `presegmenter-v1` (everything exported before the
letterhead fix) cannot be imported by current code, which rebuilds the suggestions with v2. Check
out commit b43e71f (the last v1 commit) to import them, or re-export the tasks and re-annotate.

## 4. Export your annotations and import them

In Label Studio, Export > JSON (not JSON-MIN), then:

```bash
uv run crl-bench annotate import path/to/ls-export.json --annotator-alias A1 \
    --out annotation/gold/A1.jsonl
```

The import checks every span against the canonical letter (`text[start:end] == quote`, task
`text_sha256` equals the letter's) and the codebook (at most 3 references, secondary differs from
primary, each FDA_REQUEST linked and inside its deficiency, no span starting or ending on a page
header or footer line, primary category present). It fails loudly, naming the letter, the region
and the rule. It computes each reference's `origin` against a baseline it rebuilds from the canonical text and
the references manifest (never from the export's own `predictions` field), and lists deleted
suggestions as `rejected_predictions`. It resolves each reference (`resolved`, `ambiguous`, `unresolved`, `verified_invalid`). Only the alias (A1 or
A2) is kept: Label Studio user ids, emails and timestamps are dropped. Raw exports stay
git-ignored (`annotation/exports/`); do not commit them.

## 5. Blindness reminders (codebook section 6)

- Anish annotates only through Label Studio and does not open `reports/`,
  `annotation/pilot-reference-audit*.csv` or `runs/` before the freeze tag.
- Ruthvik does not open model outputs for any non-development letter before the freeze.
- Neither sees the other's labels before submitting.
- Predictions in Label Studio are rule-based, not model output.
- The 3 pilot gold-template letters are development-family letters: labels on them are not blind
  and never count in test-set numbers.
- Nobody picks letters for annotation or double annotation; use `crl-bench gold sample` (the
  gold sample, ~80 letters) and its double list (20% of the sample).
- If a rule seems wrong, write a note (rule id E1 to E9) rather than improvising.
