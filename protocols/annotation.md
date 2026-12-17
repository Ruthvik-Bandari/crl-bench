# CRL-Bench annotation codebook

Codebook v1.3.

> **D-024 and D-024a (2026-11-18) change the procedure.** The test labels are now AI-only silver (the `claude-assist-v1`
> suggestions after an AI-only review), with no human validation. D-024 planned a check by two non-experts on a seeded sample
> of 10 letters; D-024a dropped it. There is no expert or full human gold, no full double annotation and no adjudication, and
> the M1/M2 kappa milestones are dropped. The codebook rules below still define every field (the AI labeler and the AI
> reviewers follow them). Sections on the double list, adjudication and kappa describe the unused human-gold route. See
> `protocols/decisions.md` D-024 and D-024a and `annotation/README.md` sections 7 and 7a.

<!-- Blocks between VERBATIM markers are hand-copied from <file>:<anchor>; to update, copy the
source text, prefix each line with '> ', and run `pytest tests/unit/test_codebook.py`
(or `crl-bench codebook check`). Sources: unit_rule, cross_ref, boilerplate, quote_redaction,
page_headers, d015_empty = protocols/decisions.md D-015 item 8 bullets 1-6; t1_unit,
t1_boilerplate, t1_page_header, t1_redactions = prompts/t1_extraction.v2.md; categories, tiebreak,
t23_abstain, t23_references = prompts/t2t3_classify_map_closed.v1.md. -->

Annotators: Ruthvik (primary, all letters) and Anish (blind second annotator on a random 20%).
Models are scored against labels made from this document, so the rules the models are given
are quoted below word for word. A test and `crl-bench codebook check` fail if a quote drifts from
its source. If a rule seems wrong, do not improvise: write a note, and see section 6 step 4.

## Quick reference

| Field (Label Studio) | What you mark | Rule in one line |
|---|---|---|
| DEFICIENCY | exact span of one item | One numbered FDA item with its sub-items is ONE deficiency; never split, never merge items. Starts at the number or letter; no page headers, footers or section headings. |
| FDA_REQUEST | exact span inside its DEFICIENCY, linked | A clause directing the sponsor to act ("submit", "provide", "conduct", "revise", "justify", "address", "you should", "we recommend that you", "... is needed"). One span per directive; objects under one verb are one ask unless FDA lists them as sub-items. May be zero. |
| UNREADABLE | flag on the deficiency | Redaction or OCR damage leaves the readable text insufficient to tell the topic (its category) or the ask; losing either one is enough. |
| primary_category | one of 11 values | The category addressed by the most FDA_REQUEST spans; no asks or a tie: the first stated. Required, even if UNREADABLE (best guess). |
| secondary_category | one of 11, optional | Only if at least one ask or one full sentence belongs to another category. Differs from primary. |
| references | 0 to 3 entries | Canonical text plus `source` = `named_in_letter` or `annotator_chosen`. |
| note | free text | Required for edge-case and uncertain calls; start with the rule id (E1 to E9). |

Do not annotate boilerplate or page headers and footers. Never edit or correct letter text,
including OCR errors.

## 1. What a deficiency is

Proposal section 5.3: a deficiency is a distinct finding FDA states that must be resolved before
approval. Decision D-015 item 8 fixes the unit; it restates the T1 prompt in its own words, and the
codebook follows both. D-015:

<!-- BEGIN VERBATIM unit_rule -->
> A deficiency is one item as FDA presents it, usually a numbered or headed item. One numbered
>   FDA item, including all its lettered sub-items, is one deficiency: never split it into
>   several, never merge separate numbered items. Each distinct ask inside an item is a separate
>   `fda_requests` entry, in FDA's own words, stating only what FDA states (no inference or
>   advice); the list may be empty when FDA states a problem without an explicit ask.
<!-- END VERBATIM -->

<!-- BEGIN VERBATIM cross_ref -->
> An item that refers to another ("see Deficiency 2", an earlier letter) is quoted as written,
>   without copying the referenced text. Deficiencies are listed in letter order and indexed from
>   1: `<letter_id>#d<idx>`.
<!-- END VERBATIM -->

<!-- BEGIN VERBATIM boilerplate -->
> Not deficiencies (boilerplate): letterhead, addresses, the salutation, the opening "we have
>   completed our review" paragraph, application identifiers, standard safety-update,
>   resubmission-timeline and labeling-reservation language, and signature blocks.
<!-- END VERBATIM -->

<!-- BEGIN VERBATIM quote_redaction -->
> The quote is the item's verbatim text. Redaction markers such as "(b) (4)" are kept exactly
>   as written, character for character, and redacted content is never guessed or filled in.
<!-- END VERBATIM -->

<!-- BEGIN VERBATIM page_headers -->
> **Hand segmentation omits page headers** and footers ("Reference ID ...", "Page N"): they are
>   not part of any item.
<!-- END VERBATIM -->

<!-- BEGIN VERBATIM d015_empty -->
> A letter with no deficiencies has an empty list; an unreadable letter or one that is not a
>   complete response letter has an empty list and a one-sentence `abstain_reason`.
<!-- END VERBATIM -->

The T1 prompt tells models:

<!-- BEGIN VERBATIM t1_unit -->
> A deficiency is one item as FDA presents it (usually a numbered or headed item). One numbered FDA item, including all of its lettered sub-items (a., b., (1), (2), ...), is one deficiency: never split it into several or merge separate numbered items; put each distinct ask in fda_requests. If an item refers to another (e.g., "see Deficiency 2", an earlier letter), quote it as written; do not copy in the referenced text. List deficiencies in letter order.
<!-- END VERBATIM -->

<!-- BEGIN VERBATIM t1_boilerplate -->
> Exclude boilerplate: letterhead, addresses, salutation, the opening "we have completed our review" paragraph, application identifiers, standard safety-update, resubmission-timeline, and labeling-reservation language, and signature blocks.
<!-- END VERBATIM -->

<!-- BEGIN VERBATIM t1_page_header -->
> Omit page headers and footers (for example "Reference ID: 1234567" or "Page 3 of 7"): they are not part of any item, so end the quote before one rather than including it.
<!-- END VERBATIM -->

<!-- BEGIN VERBATIM t1_redactions -->
> Redactions: markers such as "(b) (4)" are FOIA redactions. Keep them exactly as written, character for character, for example "(b) (4)": never drop, merge, or reformat them. Never guess, infer, or fill in redacted content.
<!-- END VERBATIM -->

For an unreadable or incomplete letter, add no spans and a note `ABSTAIN:` plus one sentence.

## 2. Annotation fields

Examples are synthetic, not letter text.

- **DEFICIENCY**: exact characters of one item as offsets into the letter text. It starts at the
  item's number or letter and ends on item text, never on a header, footer or section heading.
  Valid: `2. Your stability data do not support the proposed shelf life. a. ... b. ...`
- **FDA_REQUEST**: exact span of one ask, inside its DEFICIENCY span and linked to it. An ask is
  a clause directing the sponsor to act ("submit", "provide", "conduct", "revise", "justify",
  "address", "you should", "we recommend that you", "... is needed"). One span per directive;
  objects coordinated under one verb are one ask unless FDA lists them as separate sub-items.
  Valid: `Submit 12-month stability data for three batches.`
  Link it with one `request_of` relation drawn from the FDA_REQUEST to its DEFICIENCY (request
  to deficiency). The importer also accepts the reverse drawing, so either direction gives the same
  gold, but a request linked to two deficiencies, or a relation that does not join a request to a
  deficiency, is refused. This is a drawing convention, not a labelling rule, so the codebook
  version is unchanged.
- **UNREADABLE**: set when redaction or OCR damage leaves the readable text insufficient to tell
  the topic (its category) or the ask; losing either one is enough. A cross-reference whose own
  text names no topic is UNREADABLE with note `E3`, best-guess `other`. UNREADABLE items are
  abstention test items and are left out of category accuracy.
  Valid: `3. We cannot evaluate (b) (4) because (b) (4) (b) (4).`
- **primary_category**: one value from section 3, always set. Valid: `product_quality`.
- **secondary_category**: optional, never equal to the primary. Valid: primary `product_quality`,
  secondary `facility_inspections`. Invalid: both `labeling`.
- **references** (at most 3): `text` plus `source`. `named_in_letter`: the letter names it.
  `annotator_chosen`: you add it because it governs the deficiency. Never invent one; fewer is
  fine. A reference the letter names for another item is `annotator_chosen` here.
  Forms: write `21 CFR <part>.<section>` (no section sign, no paragraph) when a section is
  identifiable, otherwise `21 CFR <part>`. Write ICH as `ICH <code>(R<n>)`, adding the revision
  only if the letter names it or the catalog has a single current revision. Copy guidance titles
  character for character from the guidance catalog
  (`data/manifests/catalog-fda-guidance-2026-10-10.jsonl`); a title not in it is written as named,
  with the note `REF-UNCATALOGED`. Edit accepted predictions into this form. Scoring compares
  part and section targets hierarchically. Models are instructed to name ICH codes with their
  revision; scoring compares ICH at code level when the gold omits the revision.
  Valid: `{"text": "21 CFR 211.68", "source": "named_in_letter"}`,
  `{"text": "ICH Q1A(R2)", "source": "annotator_chosen"}`.
- **origin** (not entered by you): the export computes `origin` for each reference as
  `prediction_accepted`, `prediction_edited` or `annotator_added`, by comparing your final label
  with the prediction shown. Reference agreement is reported separately for `annotator_added`, and
  Hit@k is reported separately on `annotator_chosen` gold.
- **note**: free text. Valid: `E3: cross-ref to item 2; no topic in the item text.`

Rule-based segment proposals and letter-cited references appear in Label Studio as predictions
(silver labels). They are suggestions: accept, edit or delete each one; what you submit is yours.

## 3. Categories

One primary category per deficiency. Values and meanings are identical to the T2/T3 prompt:

<!-- BEGIN VERBATIM categories -->
> - clinical_efficacy: adequacy of evidence that the product works (trial design, endpoints, statistical analysis, effect size).
> - clinical_safety: adequacy of human safety data or risk (adverse events, exposure, safety database size, REMS).
> - clinical_pharmacology_biopharmaceutics: PK/PD, dose selection, bioequivalence/bioavailability, drug interactions, dissolution.
> - product_quality: CMC: drug substance or product manufacturing, specifications, stability, container closure, sterility assurance data in the application.
> - facility_inspections: inspection findings or facility readiness (Form 483, cGMP compliance status, unavailable or unacceptable sites).
> - nonclinical: animal or in-vitro toxicology and pharmacology.
> - device_human_factors: device constituent, combination-product performance, human factors or usability studies.
> - study_conduct_data_integrity: how trials were run or recorded (GCP, BIMO findings, data reliability, missing source data), not what the results show.
> - labeling: prescribing information, carton/container, proprietary name, Medication Guide content.
> - regulatory_administrative: missing forms, certifications, patent or exclusivity, user fees, pediatric (PREA) requirements, application format.
> - other: none of the above.
<!-- END VERBATIM -->

<!-- BEGIN VERBATIM tiebreak -->
> Tie-break: If the problem is the data's reliability, prefer study_conduct_data_integrity; if a site's compliance status, prefer facility_inspections over product_quality.
<!-- END VERBATIM -->

The T2/T3 prompt tells models about abstention and references:

<!-- BEGIN VERBATIM t23_abstain -->
> If the text is too redacted, vague, or not a deficiency to classify reliably, set abstain_reason to one sentence explaining why, give your best primary_category, and set confidence ≤ 0.2. Do not use "other" to mean "unsure".
<!-- END VERBATIM -->

<!-- BEGIN VERBATIM t23_references -->
> - references: up to 3 references that FDA or a sponsor would consult for this deficiency. Name each reference in its most specific canonical form: CFR at section level (21 CFR 211.68), ICH with revision (ICH Q1A(R2)), FDA guidance by exact title. Return fewer, or none, if you are not confident. Never invent a reference.
<!-- END VERBATIM -->

Choosing the primary: it is the category addressed by the most FDA_REQUEST spans; with no asks,
or equal counts, use the first stated. Give a secondary only when at least one ask or one full
sentence belongs to another category. Further rules:

- Facility or data: if resolution requires an inspection outcome or a site's cGMP status (483,
  OAI, site not ready or unavailable), the category is `facility_inspections`. If it requires the
  sponsor to submit or revise data in the application (validation, specifications, stability,
  sterility assurance data), the category is `product_quality`, even when the data concern a named
  site. When both apply, the primary follows the asks; the other is secondary.
- A dissolution method, specification or acceptance criterion is `product_quality`; bridging, IVIVC
  or a biowaiver is `clinical_pharmacology_biopharmaceutics`.
- IFU text content is `labeling`; IFU usability testing is `device_human_factors`.
- Statistical handling of missing data is `clinical_efficacy`; missing or unverifiable source
  records are `study_conduct_data_integrity`.
- `other` is for items that fit nothing else, never for "unsure".

## 4. Decision rules for edge cases

**E1. Numbered item with lettered sub-items: one deficiency.** Only a numbered parent folds its
sub-items (as the T1 prompt says). `4. Your stability data do not support the shelf life. a.
Provide 12-month data for three batches. b. Justify the impurity acceptance criterion.` is one
DEFICIENCY from "4." through (b), two FDA_REQUEST spans, primary `product_quality`.

**E2. One item, two unrelated problems.** `5. The stability data are incomplete. Also, the carton
omits the storage statement. Submit 12-month data. Revise the carton.` is still one DEFICIENCY, with
two FDA_REQUEST spans. Apply section 3: asks are one each, so the first stated, `product_quality`,
is primary and `labeling` is secondary. Add a note.

**E3. Cross-reference.** `6. See Deficiency 2.` or `6. The issue in our earlier letter of [date]
remains unresolved.` Span it as written; do not copy the referenced text. FDA_REQUEST only if the
item itself states an ask. Classify from the item text alone. If that text names no topic, the item
is UNREADABLE with note `E3` and best-guess `other`. Name the target item in the note.

**E4. Deficiency spanning a page break.** The item's text, then `Reference ID: 0000000` and
`Page 3`, then the rest. The span is contiguous, so it includes the furniture lines in its middle,
but never starts or ends on one. Add note `E4`. Scoring strips furniture lines from the gold span
text before comparison, so the middle lines do not cost you.

**E5. Fully redacted page.** Mark nothing on a page that is entirely redactions or blanks. If an
item begins before it and resumes after it, span the whole item; UNREADABLE only under the section 2
test. If the item's number is visible but its content is not, mark the item, UNREADABLE, best-guess
category, note `E5`.

**E6. Problem stated, no explicit ask.** `7. The sterility assurance data are inadequate.` is a
deficiency with zero FDA_REQUEST spans. Do not turn the problem into a request.

**E7. Items without numbers; OCR-garbled headings.** Under a heading with no numbered items, each
paragraph that states a separate finding is one item. A paragraph that only states what is needed
for the preceding finding (including "Information needed to resolve") belongs to that finding. The
span starts at the item's number or letter (included) and excludes section headings. A heading is
not itself an item. Annotate text as it appears, never corrected: for `Cl1nical Deficienc1es`
the span (if it starts an item) keeps those characters. If garbling hides where an item begins,
choose the most reasonable boundary and note `E7`.

**E8. Redactions inside an item.** Keep "(b) (4)" in spans. If the readable text still shows
the topic and the ask, do not mark UNREADABLE; if a redaction removes either one, mark it.

**E9. Comments that are not deficiencies.** Under a heading or lead-in such as "Additional
comments", "not approvability issues" or similar, FDA lists points that do not have to be resolved
before approval. They are not deficiencies (D-015: a deficiency is a finding that must be resolved
before approval): do not mark them, even when they are numbered. If an item is mixed, mark only
what must be resolved. Add note `E9` on a borderline call. The rule-based suggestions skip sections
with such headings, but they cannot see every lead-in, so check each proposal.

## 5. Agreement

Per D-001, agreement is reported separately for extraction (span and boundary), classification
(kappa on matched deficiencies' primary category) and guidance references (overlap). Targets:
kappa at least 0.5 on the pilot (M1) and at least 0.6 on the full double-annotated set (M2).

## 6. Procedure

1. **Pilot round.** Both annotate the pilot letters independently, then discuss every
   disagreement. Ruthvik exports the tasks with `crl-bench annotate export-tasks --letters ...`
   and gives Anish only that tasks file (letter text and rule-based predictions). Do not give
   either annotator `annotation/pilot-gold-template.csv`: it holds quotes and summaries, which
   would show a segmentation before independent annotation. These are development-family letters: labels on
   them, including this round, are not blind and never count in test-set numbers (D-015 item 10).
   Rule changes from the discussion are written into this codebook with a version bump.
2. **Main round.** Ruthvik annotates the gold sample (`crl-bench gold sample`: about 80 letters,
   family-whole, stratified by archive x text_source, drawn from test families only, seeded and
   fixed before the main round, D-016). Anish annotates the double list (20% of the sample, drawn
   from the sample, never development families). Nobody picks letters for either list.
3. **Blindness.** Anish annotates only through Label Studio and must not open `reports/`,
   `annotation/pilot-reference-audit*.csv` or `runs/` before the freeze tag. Ruthvik must not open
   model outputs for any non-development letter before the freeze. Neither sees the other's labels
   before submitting. Predictions in Label Studio are rule-based, not model output, except in A1's
   assisted project (D-023); Anish never opens `annotation/assist/` or any assisted tasks file.
4. **Adjudication.** The agreement tool lists disagreements. They are resolved by discussion
   citing a codebook rule. An unresolved item goes to an independent adjudicator named by Ruthvik
   (course instructor or designated RA; never one of the two annotators), whose decision is final;
   until named, write "independent adjudicator (to be named)". Each decision is a row in
   `annotation/adjudication-log.csv` with columns item_id, field, A1_label, A2_label, final_label,
   reason, codebook_rule, codebook_version, decided_by. Item ids in the log: an item
   that matches an A1 deficiency (span IoU at least 0.5) is A1's `<letter>#dN`; a deficiency A1
   has and the final set lacks is also A1's id, with field `item` and final_label `removed`; one
   only in the final set is `<letter>#A2:dN` (A2's index) if it matches an A2 deficiency, otherwise `<letter>#new<k>`
   (k counts such items in the order of the final file), with field `item` and final_label `added`.
   `field` is a codebook field name (span, primary_category, secondary_category, unreadable,
   references, fda_requests, note) and `final_label` is the final value (a category value, `true` or
   `false`, `start:end` for a span; `references` as a JSON list of their texts, for example
   `["21 CFR 211.68", "Guidance for Industry; Stability"]`; `fda_requests` as a JSON list of
   `start:end` spans). A change to the letter's `abstain_note` has a row with item_id = the
   letter id, field `abstain_note` and final_label = the final note (empty when removed). Every
   change from A1 needs its own row, and a row without a change or a disagreement is rejected at
   the freeze. Pre-adjudication exports are archived and used for agreement. A rule change during the main round bumps the codebook version and
   triggers re-review of the affected items.
5. **Freeze.** Freeze the gold set before any model output is scored against it. Tag the commit.
   After the tag, nothing changes without a decision-log entry in `protocols/decisions.md`.
6. **Time logging.** One row per annotator and letter in `annotation/time-log.csv` (columns
   annotator, letter_id, round, minutes, text_source, pages, chars, deficiency_count,
   adjudication_minutes), to recheck the 50 to 55 hour workload estimate.
