#!/usr/bin/env python3
"""Stage 1: extract a scientific PDF into translatable, evidence-linked segments.

Outputs (under --work):
    segments.json           ordered segments with page/bbox and protected tokens
    segments.md             human/agent-readable numbered source text
    glossary_candidates.csv candidate terms with frequency and contexts
    case.json               copy of the input contract, for the assemble stage
    parse/                  full parser output (document.json, tables/, figures/)

The translation itself is done by the calling Agent. This script only prepares
the work so the Agent never has to guess paragraph boundaries or page numbers.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import sys
from collections import Counter
from typing import Any, Dict, Iterable, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pdfdoc import pipeline  # noqa: E402

TERMINAL = re.compile(r"[.!?。！？:：;；]$")
LOWER_START = re.compile(r"^[a-z0-9(\[]")
CITATION = re.compile(r"\[\d{1,4}\]|\([A-Z][A-Za-z.\-]+(?:\s+(?:et al\.|and|&)\s+[A-Z][A-Za-z.\-]+)?,\s*(?:19|20)\d{2}[a-z]?\)")
FORMULA_INLINE = re.compile(r"\$[^$]{1,200}\$")
NUMBER = re.compile(r"(?<![\w.])[-−+]?\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?\s*(?:%|‰|mg|kg|g|ml|mL|L|mm|cm|m|km|s|ms|min|h|Hz|kHz|MHz|Pa|kPa|MPa|°C|K|mol|mmol|μM|nM|M|units?|articles?|pages?)?")
URL = re.compile(r"https?://[^\s,;]+|\b10\.\d{4,9}/[-._;()/:A-Za-z0-9]+|\barXiv:\s*\d{4}\.\d{4,5}(?:v\d+)?", re.I)
LABEL = re.compile(r"\b(?:Fig(?:ure)?|Table|Eq(?:uation)?|Section|Sec\.)\s*\(?\d{1,3}\)?", re.I)

STOP = set("""a an the and or of in on at to for from by with as that this these those is are was were be been being
it its their our we you they he she his her not no do does did can could should would may might will shall
have has had into over under between among during before after than then there here which who whom whose
what when where why how all any both each few more most other some such only own same so too very s t
""".split())


def _read_json(path: str) -> Any:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _write_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2)


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").replace("\u00ad", "")).strip()


def _join(a: str, b: str) -> str:
    a, b = _clean(a), _clean(b)
    if not a:
        return b
    if not b:
        return a
    if a.endswith("-") and b[:1].islower():
        return a[:-1] + b
    return a + " " + b


def _terminal(text: str) -> bool:
    return bool(TERMINAL.search(_clean(text)))


def _merge_fragments(blocks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Merge line-level fragments that the layout stage left as paragraphs.

    A fragment continues the previous paragraph when the previous one does not
    end a sentence and the next starts lowercase, or when the previous ends in a
    hyphen. Cross-page continuations are merged and keep both page numbers.
    """
    out: List[Dict[str, Any]] = []
    for b in blocks:
        if b.get("type") != "paragraph" or not _clean(b.get("text")):
            if out and out[-1].get("type") == "paragraph" and not _terminal(out[-1].get("text", "")) and b.get("type") == "paragraph":
                pass
            out.append(dict(b))
            continue
        if out:
            prev = out[-1]
            prev_text = _clean(prev.get("text", ""))
            cur_text = _clean(b.get("text", ""))
            same_page = prev.get("page") == b.get("page")
            next_page = b.get("page") == prev.get("page", 0) + 1
            same_col = prev.get("column") == b.get("column")
            if (prev.get("type") == "paragraph" and not _terminal(prev_text)
                    and (LOWER_START.match(cur_text) or prev_text.endswith("-"))
                    and (same_page and same_col or next_page)):
                prev["text"] = _join(prev_text, cur_text)
                prev["page_end"] = b.get("page")
                prev.setdefault("block_ids", [prev.get("id")]).append(b.get("id"))
                prev.setdefault("bboxes", [prev.get("bbox")]).append(b.get("bbox"))
                prev["bbox"] = _union(prev.get("bbox"), b.get("bbox"))
                prev["merged_fragments"] = int(prev.get("merged_fragments", 1)) + 1
                continue
        item = dict(b)
        item["block_ids"] = [b.get("id")]
        item["bboxes"] = [b.get("bbox")]
        item["page_start"] = b.get("page")
        item["page_end"] = b.get("page")
        out.append(item)
    return out


def _union(a: Iterable[float] | None, b: Iterable[float] | None) -> List[float]:
    a = list(a or [0, 0, 0, 0])
    b = list(b or [0, 0, 0, 0])
    return [round(min(a[0], b[0]), 2), round(min(a[1], b[1]), 2),
            round(max(a[2], b[2]), 2), round(max(a[3], b[3]), 2)]


def _protected(text: str) -> Dict[str, List[str]]:
    return {
        "citations": sorted(set(CITATION.findall(text))),
        "numbers": sorted(set(NUMBER.findall(text))),
        "formulas": sorted(set(FORMULA_INLINE.findall(text))),
        "links": sorted(set(URL.findall(text))),
        "labels": sorted(set(LABEL.findall(text))),
    }


def _kind(block_type: str) -> str:
    return {
        "title": "title", "authors": "authors", "affiliation": "affiliation",
        "abstract": "abstract", "heading": "heading", "caption": "caption",
        "footnote": "footnote", "reference": "reference", "paragraph": "paragraph",
    }.get(block_type, block_type or "paragraph")


def _translatable(kind: str, text: str) -> bool:
    if kind in ("authors", "affiliation", "reference", "formula"):
        return False
    if kind == "paragraph" and re.fullmatch(r"[\d\s.,%‰+\-−/()]+", text):
        return False
    return bool(re.search(r"[A-Za-z\u4e00-\u9fff]", text))


def _candidates(texts: List[str], limit: int = 40) -> List[Dict[str, Any]]:
    counts: Counter = Counter()
    contexts: Dict[str, str] = {}
    for text in texts:
        words = re.findall(r"[A-Za-z][A-Za-z\-]{1,}", text)
        for n in (1, 2, 3):
            for i in range(len(words) - n + 1):
                phrase = " ".join(words[i:i + n])
                low = phrase.lower()
                if low in STOP or all(w.lower() in STOP for w in phrase.split()):
                    continue
                if n == 1 and len(phrase) < 5:
                    continue
                if n > 1 and words[i].lower() in STOP:
                    continue
                counts[phrase] += 1
                if phrase not in contexts:
                    j = text.lower().find(low)
                    contexts[phrase] = text[max(0, j - 60):j + len(phrase) + 80].strip()
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], -len(kv[0]), kv[0]))
    out = []
    for term, count in ranked[:limit]:
        if count < 1:
            continue
        # prefer multi-word terms and domain-looking single words
        if " " not in term and count < 2 and not re.search(r"(tion|ment|ity|ness|ism|ology|graphy|metric|ysis|esis)$", term, re.I):
            continue
        out.append({"term": term, "count": count, "context": contexts.get(term, "")})
    return out[:limit]


def prepare(input_dir: str, work_dir: str, max_pages: int = 0) -> Dict[str, Any]:
    try:
        import fitz  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "PyMuPDF is required for layout-accurate parsing. "
            "Install it with: pip install -r requirements.txt"
        ) from exc
    os.makedirs(work_dir, exist_ok=True)
    parse_dir = os.path.join(work_dir, "parse")
    result = pipeline.run(input_dir, parse_dir, max_pages=max_pages or None, verbose=False)
    doc_path = os.path.join(parse_dir, "document.json")
    if not os.path.isfile(doc_path):
        raise SystemExit("parser did not write document.json: %s" % result.get("status"))
    doc = _read_json(doc_path)
    case_path = os.path.join(input_dir, "case.json")
    case = _read_json(case_path) if os.path.isfile(case_path) else {}
    if case:
        _write_json(os.path.join(work_dir, "case.json"), case)

    blocks = sorted(doc.get("blocks", []), key=lambda b: b.get("reading_order", 0))
    merged = _merge_fragments(blocks)

    segments: List[Dict[str, Any]] = []
    for i, b in enumerate(merged, 1):
        text = _clean(b.get("text"))
        if not text:
            continue
        kind = _kind(b.get("type", ""))
        seg = {
            "seg_id": "S%03d" % i,
            "block_id": b.get("id"),
            "block_ids": b.get("block_ids", [b.get("id")]),
            "page": b.get("page_start", b.get("page")),
            "page_end": b.get("page_end", b.get("page")),
            "bbox": b.get("bbox"),
            "bboxes": b.get("bboxes", [b.get("bbox")]),
            "kind": kind,
            "section_id": b.get("section_id", ""),
            "level": b.get("level", 0),
            "text": text,
            "translatable": _translatable(kind, text),
            "protected": _protected(text),
            "merged_fragments": b.get("merged_fragments", 1),
        }
        if kind in ("authors", "affiliation", "reference"):
            seg["reason_not_translated"] = "names, affiliations and bibliographic entries are kept verbatim"
        segments.append(seg)

    # Table cells: one segment per non-empty cell, with row/column context.
    table_segments: List[Dict[str, Any]] = []
    for ti, table in enumerate(doc.get("tables", []), 1):
        tid = table.get("id", "T%02d" % ti)
        caption = table.get("caption", "")
        rows = table.get("n_rows", 0)
        for cell in table.get("cells", []):
            text = _clean(cell.get("text"))
            if not text:
                continue
            row, col = cell.get("row", 0), cell.get("col", 0)
            seg_id = "%s-R%02dC%02d" % (tid, row, col)
            table_segments.append({
                "seg_id": seg_id,
                "block_id": tid,
                "page": table.get("page"),
                "page_end": table.get("page"),
                "bbox": cell.get("bbox") or table.get("bbox"),
                "kind": "table_cell",
                "table_id": tid,
                "row": row, "col": col,
                "n_rows": rows, "n_cols": table.get("n_cols", 0),
                "rowspan": cell.get("rowspan", 1),
                "colspan": cell.get("colspan", 1),
                "header": bool(cell.get("header")),
                "caption": caption,
                "text": text,
                "translatable": bool(re.search(r"[A-Za-z]", text)),
                "protected": _protected(text),
            })
    segments.extend(table_segments)

    # Display formulas are protected evidence; keep them verbatim.
    for fi, formula in enumerate(doc.get("formulas", []), 1):
        text = formula.get("text_linear") or formula.get("text") or ""
        if not text:
            continue
        segments.append({
            "seg_id": "E%02d" % fi,
            "block_id": formula.get("id"),
            "page": formula.get("page"),
            "page_end": formula.get("page"),
            "bbox": formula.get("bbox"),
            "kind": "formula",
            "text": text,
            "latex": formula.get("latex") or formula.get("latex_guess", ""),
            "number": formula.get("number", ""),
            "translatable": False,
            "reason_not_translated": "display formula is kept verbatim",
            "protected": _protected(text),
        })

    uncertainty = [i for i in doc.get("uncertainty", [])
                   if i.get("code") not in ("caption_unmatched", "single_column_layout")]
    _write_json(os.path.join(work_dir, "segments.json"), {
        "case_id": case.get("case_id") or case.get("caseId") or case.get("id") or "",
        "target_language": case.get("target_language") or case.get("targetLanguage") or "zh-CN",
        "source": {"file": doc.get("source"), "sha256": doc.get("sha256"),
                   "page_count": doc.get("page_count"), "backend": doc.get("backend")},
        "n_segments": len(segments),
        "n_translatable": sum(1 for s in segments if s.get("translatable")),
        "segments": segments,
        "tables": [{k: t.get(k) for k in ("id", "page", "bbox", "n_rows", "n_cols",
                                           "header_rows", "caption", "cells")}
                   for t in doc.get("tables", [])],
        "formulas": doc.get("formulas", []),
        "figures": doc.get("figures", []),
        "sections": doc.get("sections", []),
        "metadata": doc.get("metadata", {}),
        "uncertainty": uncertainty,
    })

    with open(os.path.join(work_dir, "segments.md"), "w", encoding="utf-8") as fh:
        fh.write("# Translation segments\n\n")
        fh.write("Source: %s | pages: %s | segments: %d | translatable: %d\n\n" %
                 (doc.get("source"), doc.get("page_count"), len(segments),
                  sum(1 for s in segments if s.get("translatable"))))
        for seg in segments:
            fh.write("## %s · p%s · %s%s\n\n" % (
                seg["seg_id"], seg.get("page"), seg.get("kind"),
                " · NOT TRANSLATED" if not seg.get("translatable") else ""))
            if seg.get("caption"):
                fh.write("> context: %s\n\n" % seg["caption"])
            fh.write(seg.get("text", "") + "\n\n")

    # Glossary candidates from title/abstract/body only (not references).
    source_texts = [s["text"] for s in segments
                    if s.get("translatable") and s.get("kind") in
                    ("title", "abstract", "heading", "paragraph", "caption")]
    candidates = _candidates(source_texts)
    with open(os.path.join(work_dir, "glossary_candidates.csv"), "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["term", "count", "translation", "locked", "context"])
        for item in candidates:
            writer.writerow([item["term"], item["count"], "", "yes", item["context"]])
    _write_json(os.path.join(work_dir, "glossary_candidates.json"), candidates)

    summary = {
        "case_id": case.get("case_id") or case.get("caseId") or case.get("id") or "",
        "pages": doc.get("page_count"),
        "segments": len(segments),
        "translatable": sum(1 for s in segments if s.get("translatable")),
        "table_cells": len(table_segments),
        "formulas": len(doc.get("formulas", [])),
        "figures": len(doc.get("figures", [])),
        "candidates": len(candidates),
        "work": work_dir,
    }
    _write_json(os.path.join(work_dir, "prepare_summary.json"), summary)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Prepare a PDF for paragraph-level translation")
    ap.add_argument("--input", default="/input")
    ap.add_argument("--work", default="/app/work")
    ap.add_argument("--max-pages", type=int, default=0)
    args = ap.parse_args()
    try:
        summary = prepare(args.input, args.work, args.max_pages)
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"status": "failed", "error": str(exc)}, ensure_ascii=False))
        return 2
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
