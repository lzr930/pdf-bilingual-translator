# pdf-bilingual-translator

[GitHub repository](https://github.com/lzr930/pdf-bilingual-translator)

A Skill for **paragraph-level bilingual translation of scientific PDFs** with a
locked glossary, page/bbox evidence, and mechanical QA. Built for the Bohrium
Playground challenge **阅读03｜文献翻译** (`product-arena-01-5a9928c1`).

The Skill does not translate by itself. It prepares the PDF so the Agent never
guesses paragraph boundaries, then verifies the Agent's translations instead of
trusting them.

## What it guarantees

- **Paragraphs, not page dumps.** Multi-column reading order is reconstructed
  before translation, and line-level fragments are merged into whole paragraphs.
- **Every paragraph is traceable.** Each segment carries `page`, `bbox`,
  `kind`, and `section_id`; `bilingual.md` prints them under each pair.
- **Terminology is locked before translation.** A term CSV becomes a glossary;
  every source occurrence must use the exact target string.
- **Facts survive.** Numbers, units, citations, inline formulas, figure/table
  numbers, and negation are checked mechanically.
- **Missing work is visible.** Empty or short translations become
  `status: failed` / `partial` with `untranslated` ids, never a fabricated
  `success`.

## Quick start

```bash
# 1. Prepare: PDF -> segments + glossary candidates
python scripts/prepare.py --input /input --work /app/work

# 2. Fill work/glossary.csv from work/glossary_candidates.csv, then lock it
python scripts/glossary.py --work /app/work --strict

# 3. Translate segments.md in batches; merge each batch
python scripts/merge_batch.py --work /app/work --batch /app/work/batch-01.json

# 4. Assemble and check
python scripts/assemble.py --input /input --work /app/work --output /app/output
```

The full Agent workflow, batching advice, output contract, and limits are in
[`SKILL.md`](SKILL.md).

## Repository layout

```text
SKILL.md                     Agent-facing instructions
scripts/prepare.py           PDF -> ordered, evidence-linked segments
scripts/glossary.py          glossary CSV -> validated glossary JSON
scripts/merge_batch.py       validated merge of Agent translation batches
scripts/assemble.py          result.json + bilingual.md + qa_report.json
scripts/pdfdoc/              bundled PDF parser (layout, tables, formulas, OCR)
tests/test_workflow.py       5 end-to-end tests
tests/sample_case/           synthetic 3-page paper + reference translation
examples/sample_output/      actual output for the sample case
arm_manifest.json            reproducibility metadata
```

## Sample run

The sample is a synthetic 3-page, two-column paper with two tables, a figure,
two display formulas, and six references. It is generated locally, so it can be
committed without redistributing a copyrighted paper.

```text
pages        3
segments     68
translatable 40
table_cells  34
formulas     2
figures      1
```

After translating all 40 translatable segments and locking 31 terms:

```json
{
  "status": "success",
  "segments": 68,
  "translated": 40,
  "untranslated": 0,
  "segments_with_flags": 0,
  "term_consistency": 1.0
}
```

Run the tests:

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

Expected: `Ran 5 tests ... OK`.

## Design notes

### Why prepare before translating

A naive PDF text extractor reads the content stream, which interleaves columns
line by line. Translating that output produces scrambled sentences. `prepare.py`
uses the bundled `pdfdoc` engine to recover reading order, then merges fragments
that belong to one paragraph across lines and pages.

### Why a locked glossary

Scientific terms drift between abstract, body, table headers, and captions. The
glossary is filled once, before translation, and enforced on every occurrence.
A term that cannot be honored everywhere should not be locked.

### Why mechanical QA

An LLM can produce a fluent translation that silently changes `97.4%` to
`97.4`, drops `[12]`, or turns "not significant" into "significant". The QA
checks facts that are cheap to verify and expensive to miss. It does not judge
style; a human still reviews meaning.

## Limitations

- Born-digital PDFs are the primary target. Scanned pages use OCR and surface
  uncertainty instead of silently correcting errors.
- Formula LaTeX is a symbol-level reconstruction, not a verified transcription.
- Tables without ruling lines may be reported as uncertain.
- The Skill needs an Agent to supply translations; it is not a standalone
  machine-translation model.

## License

MIT. See [`LICENSE`](LICENSE).
