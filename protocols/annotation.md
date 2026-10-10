# CRL-Bench annotation codebook (v1)

Annotators: Ruthvik (primary, all letters) and Anish (blind second annotator on a random 20%).
Everything the models are scored against is labeled from this document, so it quotes the model
prompts and decision D-015 word for word. `tests/unit/test_codebook.py` fails if a quoted block
drifts from its source. If a rule here seems wrong, do not improvise: log it (see Procedure).

## Quick reference

| Field (Label Studio) | What you mark | Rule in one line |
|---|---|---|
| DEFICIENCY | exact span of one item | One numbered or headed FDA item with all its sub-items is ONE deficiency; never split, never merge items. No page headers or footers. |
| FDA_REQUEST | exact span, linked to its DEFICIENCY | One span per distinct ask FDA states. Nothing FDA did not say. May be zero. |
| UNREADABLE | flag on the deficiency | A redaction or OCR damage leaves the ask unreadable. These become abstention test items. |
| primary_category | one of 11 values | Best single category; apply the tie-break. Required, even if UNREADABLE (best guess). |
| secondary_category | one of 11, optional | Only if the item clearly spans two areas. Must differ from primary. |
| references | 0 to 3 entries | Text in canonical form plus `source` = `named_in_letter` or `annotator_chosen`. |
| note | free text | Anything a second reader needs; mandatory for edge cases and uncertain calls. |

Do not annotate: boilerplate (list below) or page headers and footers. Never edit or correct letter text, including OCR errors.

## 1. What a deficiency is

Proposal section 5.3: a deficiency is a distinct finding FDA states that must be resolved before
approval. The unit is defined by decision D-015 item 8 and by the T1 prompt; both say this:

<!-- BEGIN VERBATIM unit_rule -->
> A deficiency is one item as FDA presents it, usually a numbered or headed item. One numbered
>   FDA item, including all its lettered sub-items, is one deficiency: never split it into
>   several, never merge separate numbered items. Each distinct ask inside an item is a separate
>   `fda_requests` entry, in FDA's own words, stating only what FDA states (no inference or
>   advice); the list may be empty when FDA states a problem without an explicit ask.
<!-- END VERBATIM -->

Cross-references and ordering:

<!-- BEGIN VERBATIM cross_ref -->
> An item that refers to another ("see Deficiency 2", an earlier letter) is quoted as written,
>   without copying the referenced text. Deficiencies are listed in letter order and indexed from
>   1: `<letter_id>#d<idx>`.
<!-- END VERBATIM -->

Boilerplate (never a deficiency):

<!-- BEGIN VERBATIM boilerplate -->
> Not deficiencies (boilerplate): letterhead, addresses, the salutation, the opening "we have
>   completed our review" paragraph, application identifiers, standard safety-update,
>   resubmission-timeline and labeling-reservation language, and signature blocks.
<!-- END VERBATIM -->

Quote and redaction rules:

<!-- BEGIN VERBATIM quote_redaction -->
> The quote is the item's verbatim text. Redaction markers such as "(b) (4)" are kept exactly
>   as written, character for character, and redacted content is never guessed or filled in.
<!-- END VERBATIM -->

Page furniture:

<!-- BEGIN VERBATIM page_headers -->
> **Hand segmentation omits page headers** and footers ("Reference ID ...", "Page N"): they are
>   not part of any item.
<!-- END VERBATIM -->

The T1 prompt tells models this about redactions:

<!-- BEGIN VERBATIM t1_redactions -->
> Redactions: markers such as "(b) (4)" are FOIA redactions. Keep them exactly as written, character for character, for example "(b) (4)": never drop, merge, or reformat them. Never guess, infer, or fill in redacted content.
<!-- END VERBATIM -->

Letter-level outcomes: a letter with no deficiencies has no DEFICIENCY spans. A letter that is
unreadable as a whole or not a complete response letter gets no spans and a note beginning
`ABSTAIN:` with one sentence of reason.

## 2. Annotation fields

Every example below is synthetic, not letter text.

- **DEFICIENCY**: the exact characters of one item, as offsets into the letter text, page headers
  and footers excluded (D-015). A span starts and ends on item text, never on a header or footer (a
  header in the middle of an item is covered by rule E4).
  Valid: `2. Your stability data do not support the proposed shelf life. a. ... b. ...`
- **FDA_REQUEST**: exact span of one explicit ask, linked (relation) to its DEFICIENCY. Valid:
  `Submit 12-month stability data for three batches.`
- **UNREADABLE**: set when a redaction or damage leaves the deficiency's ask impossible to
  understand. Valid: item text `3. We cannot evaluate (b) (4) because (b) (4) (b) (4).`
- **primary_category**: one category value from section 3. Valid: `product_quality`.
- **secondary_category**: optional second value, never equal to the primary. Valid:
  primary `product_quality`, secondary `facility_inspections`; invalid: both `labeling`.
- **references** (at most 3): each is `text` plus `source`. `named_in_letter`: the letter itself
  names it (a CFR section, an ICH guideline, a guidance title). `annotator_chosen`: you add it
  because it governs the deficiency but the letter does not name it. Text uses the most specific
  canonical form: CFR at section level, ICH with revision, FDA guidance by exact title. Valid:
  `{"text": "21 CFR 999.99", "source": "named_in_letter"}`, `{"text": "ICH Q9(R9)", "source":
  "annotator_chosen"}`. Never invent a reference; fewer is fine; choose the ones that most directly
  govern the deficiency if more than 3 apply. A reference the letter names for a different item
  is `annotator_chosen` here.
- **note**: free text. Valid: `E3: cross-ref to item 2; category follows item 2's problem.`

Label Studio shows rule-based segment proposals and references found in the letter as
predictions (silver labels). They are suggestions only: you accept, edit or delete each one, and
the label you submit is yours. An accepted letter-cited reference is `named_in_letter`.

## 3. Categories

Exactly one primary category per deficiency, using these values and meanings (identical to the T2/T3 prompt):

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

`other` means a deficiency that fits none of the categories, never "unsure".

## 4. Decision rules for edge cases

**E1. Numbered item with lettered sub-items: one deficiency.** Synthetic: `4. Your dissolution
method is not validated. a. Provide robustness data. b. Justify the acceptance criterion.`
Mark one DEFICIENCY covering item 4 through (b); two FDA_REQUEST spans (a, b). Lettered
sub-items without a numbered parent that FDA presents under one heading are also one item.

**E2. One item, two unrelated problems.** Synthetic: `5. The stability data are incomplete.
Also, the carton text omits the storage statement. Submit 12-month data. Revise the carton.` Still
one DEFICIENCY (unit rule). Both asks are FDA_REQUEST spans. primary_category is the dominant
problem (the one that takes more of the item or that FDA states first if equal: `product_quality`);
the other goes in secondary_category (`labeling`). Add a note.

**E3. Cross-reference.** Synthetic: `6. See Deficiency 2.` or `6. The issue in our earlier letter
dated [date] remains unresolved.` The item is a deficiency, spanned as written; do not copy the
referenced text. FDA_REQUEST only if the item itself states an ask. Category: if the item text
alone does not say the topic, classify from the item text as far as it allows; use `other` only if
nothing in it points anywhere, mark nothing as UNREADABLE for this reason, and note the target item.

**E4. Deficiency spanning a page break.** Synthetic: item text, then `Reference ID: 0000000` and
`Page 3`, then the rest of the item. Annotators work on the same extracted text as the models.
Hand segmentation omits page headers and footers, but a span must be contiguous in the letter text.
Therefore: span the item's text from its start to its end (the span includes the furniture lines in
its middle); the exclusion rule applies to the span's start and end, so the span never begins or
ends on furniture. Add the note `E4 page break`. Scoring tolerates furniture inside a span (tier 2h).

**E5. Fully redacted page.** A page that is entirely redactions or blanks: mark nothing on that
page. If a deficiency begins before the page and continues after it, span the whole item and set
UNREADABLE only if the remaining readable text no longer shows what FDA asks. If the page is the
whole of an item (the number is visible, the content is not), mark the item, UNREADABLE, best-guess
primary_category with note `E5`.

**E6. Problem stated, no explicit ask.** Synthetic: `7. The sterility assurance data are
inadequate.` It is a deficiency (FDA found a problem that must be resolved). Zero FDA_REQUEST spans.
Do not turn the problem into a request.

**E7. OCR-garbled heading.** Synthetic: `Cl1nical Deficienc1es`. Annotate the span as it appears;
never correct the text. A heading is not itself a deficiency unless it presents an item; if the
garbled text hides where an item begins, choose the most reasonable boundary and note `E7`.

**E8. Redactions inside an item.** Keep "(b) (4)" in spans. If the readable text still states the
problem and ask, do not mark UNREADABLE. Mark UNREADABLE only when a redaction removes the object or
content of the ask, so a reader cannot tell what FDA wants. UNREADABLE deficiencies still carry a
best-guess primary_category (as the model prompt does); scoring treats them as abstention items
and excludes them from category accuracy.

## 5. Reporting and agreement

Per D-001, agreement is reported separately for extraction (span and boundary), classification
(kappa on matched deficiencies' primary category) and guidance references (overlap). Target kappa
is at least 0.6 on the full double-annotated set, and at least 0.5 on the pilot (M1 and M2).

## 6. Procedure

1. **Pilot round.** Both annotate the 3 gold-template letters (`annotation/pilot-gold-template.csv`)
   independently and blind, then discuss every disagreement. Rule changes from the discussion are
   written into this codebook (version bump) before the main round.
2. **Main round.** Ruthvik annotates all included usable letters. Anish annotates a random 20%. The
   list comes from `crl-bench gold split` (seeded, stratified by archive x text_source, excluding dev
   families). Nobody picks letters for double annotation.
3. **Blindness.** Annotators never see model outputs (pilot or later runs) or each other's labels
   before submitting. Predictions shown in Label Studio are the rule-based segmenter and the
   letter-cited references, not model output.
4. **Adjudication.** The agreement tool lists disagreements. Ruthvik and Anish resolve each by
   discussion and record an adjudicated label and a one-sentence reason. Letters outside the 20%
   keep Ruthvik's label.
5. **Freeze.** The gold set is frozen before any model output is scored against it. Tag the commit.
   After the tag, nothing changes without a decision-log entry in `protocols/decisions.md`.
6. **Time logging.** Record minutes per letter (start to submit, excluding adjudication) in the
   annotator note or the time log. This rechecks the 50 to 55 hour workload estimate.
