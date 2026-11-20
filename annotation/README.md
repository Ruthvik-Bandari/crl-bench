# Annotation with Label Studio

Gold labels come only from humans. Code suggests (Label Studio *predictions*) and validates
(`annotate import`); it never creates an annotation. Read `protocols/annotation.md` first; it is
binding for every field.

## 1. Install Label Studio (separate venv, not a project dependency)

```bash
python3 -m venv ~/.venvs/label-studio
~/.venvs/label-studio/bin/pip install label-studio==1.23.2   # pinned: both annotators use the same version
~/.venvs/label-studio/bin/label-studio start     # http://localhost:8080
```

Never add `label-studio` to `pyproject.toml`; the repo only produces config and JSON files.

## 2. Create the project and import the config

1. Create a project in the UI. Under Labeling Interface > Code, paste
   `annotation/labelstudio/config.xml` and save.
2. The `Text` tag must keep `saveTextResult="yes"`: without it Label Studio stores no region text
   and every span fails the exact-quote check. Labels: `DEFICIENCY`, `FDA_REQUEST` (link each request to its deficiency with one `request_of`
   relation, drawn request to deficiency; the reverse is also accepted, codebook section 2). Per deficiency: `primary_category` (required), `secondary_category`,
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

An existing `--out` is never replaced silently: re-importing your own file needs `--force`, and a
file that holds the other annotator's gold is refused even with `--force`.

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
- D-024a (2026-11-18): Anish no longer annotates and sees no AI suggestions or check files. The bullet below is superseded.
- D-024: Anish sees AI suggestions only for the 10 check-sample letters (`annotation/assist/check-A2.json`). He still never opens
  `annotation/assist/sample-assisted.json`, `annotation/assist/suggestions-v1.jsonl`, `annotation/gold/silver.jsonl` or A1's check
  files, and the rest of this list applies unchanged (no model outputs, no `reports/` before the freeze tag).
- PR 6 (retrieval) adds `reports/retrieval-m1-v1.md` and `reports/retrieval-silver-v1.md`. Both sit under
  `reports/`, so Anish must NOT open them before the freeze tag, even though the silver report holds only
  model-free, letter-cited references of the development pilot letters. He may run `make verify` and, after
  `corpus fetch` and `corpus build`, `crl-bench corpus verify` (committed manifests and public sources only;
  see `docs/RETRIEVAL.md`). He does not run `crl-bench retrieval eval` before the freeze: it reads dev gold
  and letter text and writes into `reports/`.
- PR 7 (full runs) adds more places Anish does not open before the freeze tag: `data/contexts/` (test and `#g`
  bundles), `reports/run-*`, `reports/score-*`, `reports/baselines-*` and `runs/reports/`. He does not run
  `crl-bench retrieval contexts`, `crl-bench run` without `--dry-run`, or any `crl-bench score` command. He may
  run `make verify` (it includes the golden-file test, whose fixtures under `tests/fixtures/golden/` are
  synthetic and may be opened), `crl-bench run --matrix smoke-dev --dry-run --runs-dir "$(mktemp -d)"` and
  `crl-bench run --matrix test --dry-run` (which must refuse). See `docs/RUNS.md`.
- PR 8 (T4, verifier, audit) adds more places Anish does not open before the freeze tag: `annotation/verifier/`, `annotation/audit/`,
  `runs/verifier/`, `reports/score-t4-*` and `reports/verifier-threshold-*`. He receives only `packet-<devset>-R2.md` for the verifier dev set
  (after returning his A2 export) and only `annotation/audit/packet-R2.md` for the audit, never the audit key, and returns his sheets
  before any audit report is made. He does not run `crl-bench verify run`, `verify devset export`, `score remediation` on dev, or
  `run` without `--dry-run`. He may run `make verify` (the T4 golden fixtures under `tests/fixtures/golden/t4/` are synthetic),
  `crl-bench run --matrix smoke-dev-t4 --dry-run --runs-dir "$(mktemp -d)"`, `crl-bench verify pin`, and the commands that must refuse
  (`run --matrix test-t4 --dry-run`, `audit sample --matrix test-t4`, `score remediation --matrix test-t4 ...`). See `docs/RUNS.md`.

## 6. Main round → agreement → adjudication → freeze → score

> D-024 and D-024a (2026-11-18) change the procedure for the test labels: they are AI-only silver with no human validation.
> Section 7a is the route in use. This section is the human-gold route, kept working but not used.

Every command below was run end to end in a scratch clone on synthetic Label Studio exports.
Paths under `annotation/tasks/`, `annotation/exports/`, `annotation/gold/` and
`annotation/adjudication/` (and `annotation/assist/`, below) are git-ignored (they hold letter text or labels).

**A1 (Ruthvik, test sample).**

```bash
uv run crl-bench annotate export-tasks --split sample --out annotation/tasks/sample.json
# annotate in Label Studio (section 2), Export > JSON to annotation/exports/ls-A1.json
uv run crl-bench annotate import annotation/exports/ls-A1.json --annotator-alias A1 \
    --out annotation/gold/A1.jsonl
```

Dev letters (no adjudication, never blind) are exported with `--split dev` and imported the same
way with `--out annotation/gold/dev.jsonl`; pass that file to the freeze as `--dev-gold`.

### Assisted annotation (D-023)

A1's main round is LLM-assisted and human-verified: Claude's suggestions are shown as predictions
(`claude-assist-v1`) and A1 reviews every one. A2 is never assisted and never sees any of this;
`annotation/assist/` and every assisted tasks file are off limits to Anish.

```bash
# 1. Merge the suggestions (annotation/assist/suggestions-v1.jsonl, one object per letter) into the
#    rule-based tasks. --out must be git-ignored. Dropped suggestions are reported by id and reason.
uv run crl-bench annotate assist-merge --tasks annotation/tasks/sample.json \
    --suggestions annotation/assist/suggestions-v1.jsonl --out annotation/assist/sample-assisted.json
# 2. Import annotation/assist/sample-assisted.json into A1's OWN Label Studio project (section 2),
#    review EVERY suggested span, link, category and reference (accept, edit or delete), add what is
#    missing, then Export > JSON to annotation/exports/ls-A1.json.
# 3. Import it like any export (an assisted task has no rule-based baseline: references are annotator_added; never as a pilot letter, and as A2 only for the D-024 check letters):
uv run crl-bench annotate import annotation/exports/ls-A1.json --annotator-alias A1 \
    --out annotation/gold/A1.jsonl
# 4. Text-free statistics (reads the suggestions from the assisted tasks file; reports drops at merge):
uv run crl-bench annotate assist-stats --export annotation/exports/ls-A1.json \
    --suggestions annotation/assist/suggestions-v1.jsonl \
    --tasks annotation/assist/sample-assisted.json --gold annotation/gold/A1.jsonl \
    --out reports/annotation-assist-v1.md
```

The pilot stays unassisted (D-022).

### A2 (Anish, blind second annotator)

1. Ruthvik runs `uv run crl-bench annotate export-tasks --split double --out
   annotation/tasks/double.json` and sends Anish only that tasks file.
2. Anish uses his OWN local Label Studio instance or project (section 1). He never uses a shared
   project, because A1's labels would be visible there.
3. Anish installs the committed labeling config (`annotation/labelstudio/config.xml`, section 2)
   and imports the tasks file.
4. Anish annotates per `protocols/annotation.md`, then Export > JSON and returns the JSON file.
5. Ruthvik imports it: `uv run crl-bench annotate import annotation/exports/ls-A2.json
   --annotator-alias A2 --out annotation/gold/A2.jsonl` (save his file there first).
6. Until he has RETURNED his export, Anish must NOT open A1's labels or anything that holds them:
   `annotation/gold/`, `annotation/exports/`, `annotation/adjudication/`, `annotation/assist/` (and
   any assisted tasks file), `data/gold/`, A1's Label
   Studio project or its exports. After he returns it he joins adjudication by discussion (codebook
   section 6: neither annotator sees the other's labels before submitting). Until the freeze tag he
   must NOT open `reports/`, `annotation/pilot-reference-audit*.csv`, `runs/` or any model output
   for a non-development letter.

### Agreement

```bash
uv run crl-bench annotate agreement annotation/gold/A1.jsonl annotation/gold/A2.jsonl \
    --round main --out reports/agreement-main.md
```

It prints the M1 and M2 kappa checks, writes the committed report (aggregates and ids only) and
the per-item disagreement list `annotation/adjudication/main-disagreements.md` (git-ignored; the
command echoes both paths). Letters only A1 has are ignored for agreement.

### Adjudication

Resolve each listed item by discussion citing a codebook rule (`protocols/annotation.md`
section 6 step 4), and write one row per decision to `annotation/adjudication-log.csv` (header
`item_id,field,A1_label,A2_label,final_label,reason,codebook_rule,codebook_version,decided_by`; quote
a field that contains a comma). Example row:

```csv
crl-nda000000-20000101#d1,primary_category,clinical_efficacy,clinical_safety,clinical_safety,E5 tie-break,E5,1.3,A1+A2
```

`references` and `fda_requests` take a JSON list as `final_label`. In CSV a field holding quotes
or commas is wrapped in double quotes and every inner `"` is doubled, so a two-reference row
reads (the freeze compares the JSON values, so `["a","b"]` and `["a", "b"]` are the same):

```csv
crl-nda000000-20000101#d1,references,"[""21 CFR 211.68""]","[""21 CFR 211.68"", ""ICH Q1A(R2)""]","[""21 CFR 211.68"", ""ICH Q1A(R2)""]",added ICH,E7,1.3,A1+A2
```

Spreadsheet tools and Python's `csv` module write this form for you.

The `--adjudicated` file is a copy of A1's imported JSONL edited to the final labels: the same
format (one `GoldLetter` JSON object per line), and `annotator` stays `A1`. Letters that are
single-annotated or fully agreed stay byte-equal to A1's; the freeze refuses any change that has no
log row. `#dN` is the N-th deficiency of that letter in A1's file (1-based). Example, applying a
`primary_category` decision with `jq`:

```bash
cp annotation/gold/A1.jsonl annotation/gold/adjudicated.jsonl
jq -c --arg id crl-nda000000-20000101 --arg v clinical_safety \
    'if .letter_id == $id then .deficiencies[0].primary_category = $v else . end' \
    annotation/gold/adjudicated.jsonl > annotation/gold/adjudicated.tmp \
    && mv annotation/gold/adjudicated.tmp annotation/gold/adjudicated.jsonl
```

### Freeze

```bash
uv run crl-bench gold freeze --a1 annotation/gold/A1.jsonl --a2 annotation/gold/A2.jsonl \
    --adjudicated annotation/gold/adjudicated.jsonl \
    --adjudication-log annotation/adjudication-log.csv \
    --dev-gold annotation/gold/dev.jsonl --version v1     # drop --dev-gold if there is none
git add -f data/gold/v1 annotation/adjudication-log.csv reports/agreement-main.md
git commit -m "gold: freeze v1" && git tag gold-v1
```

The freeze refuses on any gap (nothing is written) and never tags itself.

### Score

```bash
uv run crl-bench score --gold v1 --split test --model ollama-crl-qwen2.5-14b-16k \
    --out reports/score-test-ollama-crl-qwen2.5-14b-16k.md
```

`--split dev` gives a report labelled "DEV, not a headline result". The scorer reads the cached
runs in `runs/cache`, keeps only records that match the current gold's inputs (it prints
`excluded stale records: N`), and refuses mixed model versions, parameter sets or output schemas.
`crl-bench run` (PR 7) produces the records: T1 and T2/T3 for a matrix; see `docs/RUNS.md`. A dev score can use an
unfrozen dev gold file (`--dev-gold`); a test score needs the frozen gold and its tag `gold-v1`.

## 7. Silver labels and the human check (D-024)

No expert is available and neither annotator has regulatory knowledge, so the final labels of the 78 sample letters are the
`claude-assist-v1` suggestions as merged (D-023), called **AI-assisted silver, not expert gold**. D-024 planned for two
non-experts to check 10 of them; **D-024a dropped that check (section 7a), so steps 3 to 6 below never ran.** Since the review
of PR #12 the importer refuses every assisted A2 export, so step 6 can no longer import an A2 check. Paths under
`annotation/gold/` and `annotation/assist/` are git-ignored.

```bash
# 1. Silver file from the assisted tasks (validates spans against the canonical letters, resolves references,
#    reference origin = ai_suggested). --out must be git-ignored. Prints letters / deficiencies / requests.
uv run crl-bench annotate assist-silver --tasks annotation/assist/sample-assisted.json \
    --out annotation/gold/silver.jsonl
# 2. Draw the check sample by seed (ids only; commit data/manifests/silver-check-2026-10-05.json).
uv run crl-bench annotate silver-sample --n 10 --seed 20261118
# 3. The assisted tasks of just those 10 letters (git-ignored, under annotation/assist/).
uv run crl-bench annotate export-tasks --split check --assisted-from annotation/assist/sample-assisted.json \
    --out annotation/assist/check-A1.json
cp annotation/assist/check-A1.json annotation/assist/check-A2.json
```

4. Ruthvik sends Anish only `annotation/assist/check-A2.json`.
5. Each reviewer, in their OWN Label Studio project (section 2) and without looking at the other's: import the tasks file, review
   every suggested span, link, category and reference (accept, edit or delete), add what is missing, then Export > JSON (not
   JSON-MIN). Anish returns his export; neither opens the other's labels before submitting.

```bash
# 6. Import both exports. (Dropped by D-024a: the importer now refuses an assisted A2 export for every letter.)
uv run crl-bench annotate import annotation/exports/ls-check-A1.json --annotator-alias A1 --out annotation/gold/check-A1.jsonl
uv run crl-bench annotate import annotation/exports/ls-check-A2.json --annotator-alias A2 --out annotation/gold/check-A2.jsonl
# 7. The text-free measurement report (commit it).
uv run crl-bench annotate silver-check --silver annotation/gold/silver.jsonl \
    --a1 annotation/gold/check-A1.jsonl --a2 annotation/gold/check-A2.jsonl --out reports/silver-check.md
# 8. Freeze (never tags; prints the tag command). --dev-gold may be a SILVER dev file (D-024 item 4).
uv run crl-bench gold freeze --silver annotation/gold/silver.jsonl --check-a1 annotation/gold/check-A1.jsonl \
    --check-a2 annotation/gold/check-A2.jsonl --check-report reports/silver-check.md --version v1
```

Dev letters (the 5 pilot letters) get silver labels the same way from a suggestions JSONL: export the letters with `--split dev` or
`--letters`, `assist-merge` the suggestions, `assist-silver --out annotation/gold/dev-silver.jsonl`, and pass that as `--dev-gold`.
Full double annotation, adjudication and the M1/M2 kappa milestones are dropped (D-024 item 7).

### 7a. AI-only path (D-024 amendment, 2026-11-18)

The human check (steps 3 to 6) is dropped; **AI-only labels: no human validation (D-024 amendment)**. The reviewers and annotators
are the same model family as the labeler, so their errors are correlated and agreement overstates accuracy; the evaluated models
(Qwen2.5-14B, Mistral-Small-24B) are not Claude. Anish does not annotate and must not see model outputs before the freeze.

```bash
# A. 4 AI reviewer agents (a quarter of the 78 letters each) propose corrections with a codebook rule; an adjudicator agent
#    accepts or rejects each. Accepted corrections give annotation/assist/suggestions-v2.jsonl; decisions go to a JSONL
#    {letter_id, def, action, rule, decision: accepted|rejected} (git-ignored; rationales stay out of reports).
# B. v2 merge -> silver (replaces annotation/gold/silver.jsonl).
uv run crl-bench annotate assist-merge --tasks annotation/tasks/sample.json \
    --suggestions annotation/assist/suggestions-v2.jsonl --out annotation/assist/sample-assisted-v2.json
uv run crl-bench annotate assist-silver --tasks annotation/assist/sample-assisted-v2.json \
    --out annotation/gold/silver.jsonl --force
# C. Blind R1/R2 re-annotate the 10 check letters from scratch (they never see silver). Rule-based tasks of just those 10 letters:
uv run crl-bench annotate export-tasks --out annotation/tasks/check.json \
    --letters "$(python3 -c "import json;print(','.join(json.load(open('data/manifests/silver-check-2026-10-05.json'))['letter_ids']))")"
uv run crl-bench annotate assist-merge --tasks annotation/tasks/check.json \
    --suggestions annotation/assist/suggestions-R1.jsonl --out annotation/assist/check-R1.json
uv run crl-bench annotate assist-merge --tasks annotation/tasks/check.json \
    --suggestions annotation/assist/suggestions-R2.jsonl --out annotation/assist/check-R2.json
uv run crl-bench annotate assist-silver --tasks annotation/assist/check-R1.json --alias AI1 \
    --out annotation/gold/check-AI1.jsonl
uv run crl-bench annotate assist-silver --tasks annotation/assist/check-R2.json --alias AI2 \
    --out annotation/gold/check-AI2.jsonl
# D. AI-to-AI agreement report (--a1/--a2 are accepted as aliases of --check1/--check2) and the review log report (commit both).
uv run crl-bench annotate silver-check --silver annotation/gold/silver.jsonl \
    --check1 annotation/gold/check-AI1.jsonl --check2 annotation/gold/check-AI2.jsonl --out reports/silver-check.md
uv run crl-bench annotate silver-review-report --log annotation/assist/review-decisions.jsonl \
    --out reports/silver-review-log.md
# E. Freeze: records label_source "ai_only_silver" (never tags; prints the tag command).
uv run crl-bench gold freeze --silver annotation/gold/silver.jsonl --check-a1 annotation/gold/check-AI1.jsonl \
    --check-a2 annotation/gold/check-AI2.jsonl --check-report reports/silver-check.md --version v1
```
