---
name: pdf-bilingual-translator
description: Translate real scientific PDFs into paragraph-level bilingual output with a locked glossary, evidence locators, and mechanical QA. Use when a PDF paper must be translated into Chinese (or another target language), when terminology must stay consistent, or when every translated paragraph must be traceable to a page and bbox.
version: 1.0.0
---

# PDF Bilingual Translator

A deterministic preparation and verification layer around the Agent's own translation.
The scripts never call an LLM and never invent a translation: they turn a PDF into
ordered, evidence-linked segments, then check the Agent's translations for missing
paragraphs, changed numbers/citations/formulas, and glossary drift.

## When to use

- A research PDF must be translated paragraph by paragraph, with the source and
  translation aligned.
- Terminology must be stable across abstract, body, tables, and figure captions.
- The reader must be able to verify each translated paragraph against its page and
  bounding box.
- The output contract asks for `translated_title`, `translated_abstract`,
  `bilingual_paragraphs`, `glossary`, and/or `qa`.

Do not use it to translate a PDF that has no extractable text and no OCR support;
scanned pages are reported as uncertain instead of being guessed.

## Inputs

The evaluation harness normally provides:

```text
/input/case.json     # case_id, target_language, optional output_contract
/input/task.md       # human-readable task
/input/*.pdf         # one paper
```

`case.json` may put the contract under `output_contract`, `contract`, or `output`.
A field list may be a list of strings or a list of objects with a `name`/`key`.
If no contract is present, the skill emits a superset.

## Outputs

`scripts/assemble.py` writes to `--output` (normally `/app/output`):

```text
result.json          # case_id + every resolved contract field
bilingual.md         # source/translation pairs with page + bbox
qa_report.json       # mechanical checks and flags
glossary.json        # the locked term table used for this run
translations.json    # the Agent's translation memory
segments.json        # the prepared source segments (copy for audit)
```

`result.json` always contains at least:

| field | meaning |
|---|---|
| `case_id` | copied from `case.json` |
| `status` | `success`, `partial`, or `failed` |
| `target_language` | e.g. `zh-CN` |
| `translated_title` | translated title, source kept in `title` |
| `translated_abstract` | translated abstract, source kept in `abstract` |
| `bilingual_paragraphs` | one object per segment: `seg_id`, `source`, `translation`, `page`, `bbox`, `kind`, `section_id` |
| `tables` | table grid with per-cell source/translation and spans |
| `glossary` | locked terms and their required translations |
| `qa` | summary, per-segment checks, flags, untranslated ids |
| `formulas` | original formulas and equation numbers, never translated |
| `figures` | figure records with page/bbox and caption |
| `references` | reference strings, kept verbatim |
| `untranslated` | segment ids with no translation |
| `uncertainty` | parser/QA warnings that a human should read |

## Workflow

All commands are relative to the installed skill root. The harness installs the
skill at `/skills/weekly-skill`; use that path rather than assuming the repository
location.

### 0. Check dependencies

```bash
python -c "import fitz, pdfplumber, pypdf" || \
  pip install -r /skills/weekly-skill/requirements.txt
```

PyMuPDF is required for layout-accurate extraction. Without it the parser's
pdfplumber fallback cannot recover paragraphs or formulas, so `prepare.py`
refuses to run instead of producing a table-only result. OCR is optional:
`pip install -r requirements-ocr.txt` only when the paper is scanned.

### 1. Prepare the PDF

```bash
python /skills/weekly-skill/scripts/prepare.py \
  --input /input \
  --work /app/work
```

This runs the bundled `pdfdoc` parser (multi-column reading order, tables,
formulas, sections, OCR fallback), merges line-level fragments into paragraphs,
and writes:

- `segments.json` — every segment with `seg_id`, `page`, `bbox`, `kind`,
  `section_id`, `translatable`, `protected` tokens.
- `segments.md` — the same content in a compact, numbered form for the Agent.
- `glossary_candidates.csv` — frequency-ranked candidate terms with context.
- `parse/` — the underlying parser output, including table CSV/Markdown and
  figure crops.

Read the summary printed by the command. A typical run reports
`pages`, `segments`, `translatable`, `table_cells`, `formulas`, and `figures`.

### 2. Lock the glossary before translating

Copy `glossary_candidates.csv` to `glossary.csv`, then fill at least the
`term`, `translation`, and `locked` columns. Keep terms that recur across
sections, table headers, and captions. Prefer stable noun phrases over single
generic words. Then validate:

```bash
python /skills/weekly-skill/scripts/glossary.py --work /app/work --strict
```

`--strict` returns a non-zero exit code if a locked term has no translation or a
term is duplicated. A locked term means: every source segment containing that
term must contain the exact target string. Do not lock a term you cannot honor
in every occurrence.

### 3. Translate in batches

Translate from `segments.md` or `segments.json`. Only translate segments whose
`translatable` is `true`. Never translate `reference` or `formula` segments;
`assemble.py` copies them verbatim.

Recommended batching:

- 8–12 segments per request, in reading order; keep a whole short section in one
  batch so pronouns and terminology stay coherent.
- Send the glossary with every batch.
- Do not translate table cells as prose: translate header cells and row labels,
  keep numeric cells unchanged.
- Return strict JSON so `merge_batch.py` can validate ids.

Batch format (any of these is accepted):

```json
{"segments": {"S001": "译文一", "S002": "译文二"}}
```

```json
[{"seg_id": "S001", "translation": "译文一"}]
```

Merge the batch:

```bash
python /skills/weekly-skill/scripts/merge_batch.py \
  --work /app/work --batch /app/work/batch-01.json
```

Unknown `seg_id` values are rejected. Existing non-empty translations are kept
unless `--allow-overwrite` is passed, so a retry cannot silently overwrite good
work.

### 4. Assemble and verify

```bash
python /skills/weekly-skill/scripts/assemble.py \
  --input /input --work /app/work --output /app/output
```

The command exits 0 for `success`, 2 for `failed` (nothing translated), and
prints a compact summary. It writes `result.json`, `bilingual.md`,
`qa_report.json`, `glossary.json`, and copies the translation memory.

### 5. Read the QA before claiming success

`qa_report.json` has one item per flagged segment. Checks include:

| check | what it catches |
|---|---|
| `untranslated` | empty translation for a translatable segment |
| `not_empty_or_dump` | translation shorter than 8% of the source (likely a stub) |
| `numbers_preserved` | a number in the source is missing from the translation |
| `units_preserved` | a unit such as `mg`, `%`, `MPa` was dropped |
| `citations_preserved` | `[12]`, `(Smith, 2024)` or similar citation disappeared |
| `formulas_preserved` | an inline `$...$` formula or protected token disappeared |
| `figure_table_numbers_preserved` | `Figure 3` / `Table 2` changed or vanished |
| `negation_preserved` | a negation cue in the source has no counterpart |
| `glossary_locked` | a locked term occurs in the source but its target is absent |

If a check fails, fix the translation and rerun `assemble.py`. If the source is
genuinely ambiguous, keep the translation and record the issue in
`uncertainty` rather than deleting the paragraph. `status: partial` is honest;
a fabricated `success` is not.

## Translation rules that the QA enforces

1. **Numbers and units stay exact.** Do not round, convert, or localize decimal
   separators.
2. **Citations stay exact.** Keep `[12]`, `(Smith et al., 2024)`, `doi:...`, and
   URLs. You may move a citation within the sentence but not drop it.
3. **Formulas stay exact.** Inline `$...$`, equation numbers, superscripts, and
   subscript tokens are protected. Keep them character-for-character.
4. **Labels stay exact.** `Figure 3`, `Table 2`, `Eq. (4)`, `Section 2.1` keep
   their numbers. Translating `Figure` to `图` is fine; changing `3` is not.
5. **Negation stays explicit.** If the source says "not", "no", "never", or
   "without", the translation must contain an equivalent negation.
6. **Glossary stays locked.** Once a term is in `glossary.csv` with
   `locked=yes`, use its translation everywhere, including captions and table
   headers.
7. **Do not add content.** No summaries, no explanations, no "translator's note"
   inside a paragraph. Put uncertainty in the `uncertainty` field instead.

## Output contract handling

If `case.json` contains a contract, `assemble.py` resolves aliases such as:

- `translation` / `译文` / `翻译`
- `bilingual_paragraphs` / `双语对照`
- `glossary` / `术语表`
- `qa` / `核验`
- `translated_title` / `标题译文`
- `translated_abstract` / `摘要译文`
- `untranslated` / `未译`
- `segments` / `段落`

Unknown fields are reported in `result.json._contract_resolution.unresolved`
rather than silently omitted. If the grader expects a field this skill does not
know, add it to `canon` in `scripts/assemble.py`; do not rename existing fields.

## Budget guidance

The harness budget is 64 model requests, 900 seconds, and 16k tokens per
response. The scripts are local and do not consume model requests. A 10-page
paper typically needs 6–12 translation batches; keep each batch under the
response token limit and merge after every 2–3 batches so a timeout does not
lose work.

## Limits

- Born-digital PDFs are the primary target. Scanned pages use the parser's OCR
  fallback; OCR errors are surfaced in `uncertainty`, not silently corrected.
- Formula LaTeX is a symbol-level reconstruction, not a verified transcription.
  The translation keeps the formula string and equation number; a human should
  check complex math.
- Table structure is reconstructed from ruling lines and cell boxes. Merged
  cells are stored with explicit spans; a table with no ruling lines may be
  reported as uncertain.
- The scripts do not translate by themselves. The Agent must supply every
  translatable segment; missing translations make `status: failed` or `partial`.
- `bilingual.md` is a review artifact, not a typeset PDF.

## Files

```text
SKILL.md                  this file
README.md                 repository overview and test evidence
scripts/prepare.py        PDF -> segments + glossary candidates
scripts/glossary.py       glossary CSV -> locked JSON + validation
scripts/merge_batch.py    merge Agent batches into translations.json
scripts/assemble.py       translations -> result.json + QA + bilingual.md
scripts/pdfdoc/           bundled parser (reading order, tables, formulas, OCR)
tests/test_workflow.py    end-to-end tests on the synthetic sample
tests/sample_case/        synthetic 3-page paper + reference translations
examples/sample_output/   actual output of the sample case
```
