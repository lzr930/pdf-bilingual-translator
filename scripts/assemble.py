#!/usr/bin/env python3
"""Stage 3: assemble translations, run QA, and write result.json.

The Agent supplies work/translations.json; this script never translates. It
checks that protected facts survived, that locked glossary terms were used, and
that every translatable segment has a translation. Failures become explicit
`needs_review` items, not silent omissions.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pdfdoc import contract  # noqa: E402

CITE = re.compile(r"\[\d{1,4}\]|\([A-Z][A-Za-z.\-]+(?:\s+(?:et al\.|and|&)\s+[A-Z][A-Za-z.\-]+)?,\s*(?:19|20)\d{2}[a-z]?\)")
NUM = re.compile(r"(?<![\w.])[-−+]?\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?")
UNIT = re.compile(r"(?<![\w.])(?:%|‰|mg|kg|ml|mL|mm|cm|km|Hz|kHz|MHz|Pa|kPa|MPa|°C|mol|mmol|μM|nM)(?![\w])")
FORMULA = re.compile(r"\$[^$]{1,200}\$")
LABEL = re.compile(r"\b(?:Fig(?:ure)?|Table|Eq(?:uation)?|Section|Sec\.)\s*\(?\d{1,3}\)?", re.I)
NEG_EN = re.compile(r"\b(?:not|no|never|without|neither|nor|none|cannot|can't|don't|doesn't|didn't|isn't|aren't|wasn't|weren't)\b", re.I)
NEG_ZH = re.compile(r"不|无|未|没|非|否|禁止|无法|不能|没有|绝不|从未|并非")


def _read(path: str, default: Any) -> Any:
    if not os.path.isfile(path):
        return default
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _write(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2)


def _norm(text: str) -> str:
    table = str.maketrans("０１２３４５６７８９［］【】", "0123456789[][]")
    text = (text or "").translate(table).replace("\u00a0", " ")
    return re.sub(r"\s+", " ", text).strip()


def _contains(haystack: str, needle: str) -> bool:
    return _norm(needle) in _norm(haystack)


def _numbers(text: str) -> List[str]:
    return sorted({m.group(0).strip() for m in NUM.finditer(text or "")})


def _citations(text: str) -> List[str]:
    return sorted({m.group(0).strip() for m in CITE.finditer(text or "")})


def _formulas(text: str) -> List[str]:
    return sorted({m.group(0).strip() for m in FORMULA.finditer(text or "")})


def _label_numbers(text: str) -> List[str]:
    out = []
    for m in LABEL.finditer(text or ""):
        nums = re.findall(r"\d{1,3}", m.group(0))
        out.extend(nums)
    return sorted(set(out))


def _translations_doc(work: str) -> Tuple[Dict[str, str], str]:
    doc = _read(os.path.join(work, "translations.json"), {})
    raw = doc.get("segments") if isinstance(doc, dict) else {}
    if not isinstance(raw, dict):
        raw = {}
    target = doc.get("target_language") if isinstance(doc, dict) else ""
    return {str(k): str(v) for k, v in raw.items() if isinstance(v, str)}, target or "zh-CN"


def _glossary(work: str) -> List[Dict[str, Any]]:
    doc = _read(os.path.join(work, "glossary.json"), {})
    rows = doc.get("terms") if isinstance(doc, dict) else []
    return [r for r in (rows or []) if isinstance(r, dict) and r.get("term")]


def _check_segment(seg: Dict[str, Any], translation: str,
                   glossary: List[Dict[str, Any]]) -> Dict[str, Any]:
    src = seg.get("text", "") or ""
    tgt = translation or ""
    kind = seg.get("kind", "")
    checks: List[Dict[str, Any]] = []

    def add(name: str, ok: bool, detail: str, level: str = "fail") -> None:
        checks.append({"name": name, "ok": bool(ok), "level": "info" if ok else level, "detail": detail})

    if not seg.get("translatable"):
        add("not_translatable", True, "kept verbatim: %s" % seg.get("reason_not_translated", "protected"), "info")
        return {"checks": checks, "flags": [], "term_hits": 0, "term_ok": 0}

    add("translated", bool(tgt.strip()), "empty translation" if not tgt.strip() else "present")
    if not tgt.strip():
        return {"checks": checks, "flags": ["untranslated"], "term_hits": 0, "term_ok": 0}

    nums = _numbers(src)
    missing_nums = [n for n in nums if not _contains(tgt, n)]
    add("numbers_preserved", not missing_nums, "missing: %s" % missing_nums[:8] if missing_nums else "%d number(s) preserved" % len(nums))

    units = sorted(set(UNIT.findall(src)))
    missing_units = [u for u in units if u not in tgt]
    add("units_preserved", not missing_units,
        "missing units: %s" % missing_units[:8] if missing_units else "%d unit(s) preserved" % len(units))

    cites = _citations(src)
    missing_cites = [c for c in cites if not _contains(tgt, c)]
    add("citations_preserved", not missing_cites, "missing: %s" % missing_cites[:5] if missing_cites else "%d citation(s) preserved" % len(cites))

    forms = _formulas(src)
    missing_forms = [f for f in forms if not _contains(tgt, f)]
    add("formulas_preserved", not missing_forms, "missing: %s" % missing_forms[:3] if missing_forms else "%d inline formula(s) preserved" % len(forms))

    labels = _label_numbers(src)
    missing_labels = [n for n in labels if not re.search(r"(?<!\d)" + re.escape(n) + r"(?!\d)", _norm(tgt))]
    add("figure_table_numbers_preserved", not missing_labels,
        "missing label numbers: %s" % missing_labels[:8] if missing_labels else "%d label number(s) preserved" % len(labels))

    if NEG_EN.search(src):
        add("negation_preserved", bool(NEG_ZH.search(tgt)), "source is negated; target has no negation cue")
    else:
        add("negation_preserved", True, "not negated", "info")

    term_total = term_ok = 0
    missing_terms = []
    for g in glossary:
        term, tr = g.get("term", ""), g.get("translation", "")
        if not term or not tr or not g.get("locked", True):
            continue
        if re.search(r"(?<![A-Za-z])" + re.escape(term) + r"(?![A-Za-z])", src, re.I):
            term_total += 1
            if _contains(tgt, tr):
                term_ok += 1
            else:
                missing_terms.append("%s→%s" % (term, tr))
    add("glossary_locked", not missing_terms,
        "missing: %s" % missing_terms[:8] if missing_terms else "%d/%d locked term(s) used" % (term_ok, term_total))
    add("not_empty_or_dump", len(tgt.strip()) >= max(2, int(0.08 * len(src.strip()))),
        "translation is suspiciously short (%d vs %d chars)" % (len(tgt), len(src)))

    flags = [c["name"] for c in checks if not c["ok"] and c["level"] == "fail"]
    return {"checks": checks, "flags": flags, "term_hits": term_total, "term_ok": term_ok}


def _table_artifacts(tables: List[Dict[str, Any]], tr: Dict[str, str],
                     segments: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_id = {s["seg_id"]: s for s in segments}
    out = []
    for table in tables:
        tid = table.get("id", "")
        cells = []
        grid: List[List[str]] = [["" for _ in range(table.get("n_cols", 0))]
                                 for _ in range(table.get("n_rows", 0))]
        for c in table.get("cells", []):
            sid = "%s-R%02dC%02d" % (tid, c.get("row", 0), c.get("col", 0))
            src = (c.get("text") or "").strip()
            seg = by_id.get(sid, {})
            tgt = tr.get(sid) or (src if not seg.get("translatable") else "")
            cells.append({
                "seg_id": sid, "row": c.get("row"), "col": c.get("col"),
                "rowspan": c.get("rowspan", 1), "colspan": c.get("colspan", 1),
                "header": bool(c.get("header")), "source": src, "translation": tgt,
                "translated": bool(tgt) or not seg.get("translatable"),
            })
            if 0 <= c.get("row", 0) < len(grid) and 0 <= c.get("col", 0) < len(grid[0]):
                grid[c["row"]][c["col"]] = tgt or src
        # table caption translation
        caption = table.get("caption", "")
        translated_caption = ""
        for s in segments:
            if s.get("kind") == "caption" and caption and (caption in s.get("text", "") or s.get("text", "") in caption):
                translated_caption = tr.get(s["seg_id"], "")
                break
        md = ""
        if grid:
            md = "| " + " | ".join(grid[0]) + " |\n| " + " | ".join("---" for _ in grid[0]) + " |\n"
            md += "\n".join("| " + " | ".join(row) + " |" for row in grid[1:])
        html_rows = []
        for ri in range(len(grid)):
            html_rows.append("<tr>" + "".join("<td>%s</td>" % html.escape(v) for v in grid[ri]) + "</tr>")
        out.append({
            "id": tid, "page": table.get("page"), "bbox": table.get("bbox"),
            "n_rows": table.get("n_rows"), "n_cols": table.get("n_cols"),
            "caption": caption, "translated_caption": translated_caption,
            "cells": cells, "markdown": md,
            "html": "<table>\n" + "\n".join(html_rows) + "\n</table>",
        })
    return out


def _build_bilingual_md(segments: List[Dict[str, Any]], tr: Dict[str, str],
                        tables: List[Dict[str, Any]]) -> str:
    out = ["# 双语对照 / Bilingual translation", ""]
    for s in segments:
        if s.get("kind") == "table_cell":
            continue
        tgt = tr.get(s["seg_id"], "")
        if not s.get("translatable"):
            tgt = s.get("text", "")
        out.append("## %s · p%s · %s" % (s["seg_id"], s.get("page"), s.get("kind")))
        out.append("")
        out.append("**原文**")
        out.append("")
        out.append(s.get("text", ""))
        out.append("")
        out.append("**译文**")
        out.append("")
        out.append(tgt or "（未译 / untranslated）")
        out.append("")
        out.append("<sub>page %s · bbox %s</sub>" % (s.get("page"), s.get("bbox")))
        out.append("")
    for t in tables:
        out.append("## %s · p%s · table" % (t.get("id"), t.get("page")))
        out.append("")
        if t.get("translated_caption"):
            out.append("**题注译文**：%s" % t["translated_caption"])
            out.append("")
        out.append(t.get("markdown", ""))
        out.append("")
    return "\n".join(out).strip() + "\n"


def assemble(input_dir: str, work: str, out_dir: str) -> Dict[str, Any]:
    t0 = time.time()
    seg_doc = _read(os.path.join(work, "segments.json"), {})
    segments = seg_doc.get("segments", [])
    if not segments:
        result = {"case_id": seg_doc.get("case_id", ""), "status": "failed",
                  "error": "no segments; run prepare.py first", "uncertainty": []}
        _write(os.path.join(out_dir, "result.json"), result)
        return result
    case = _read(os.path.join(input_dir, "case.json"), {}) or _read(os.path.join(work, "case.json"), {})
    tr, target = _translations_doc(work)
    if case.get("target_language"):
        target = case["target_language"]
    glossary = _glossary(work)

    bilingual: List[Dict[str, Any]] = []
    qa_items: List[Dict[str, Any]] = []
    untranslated: List[str] = []
    term_total = term_ok = 0
    for s in segments:
        tgt = tr.get(s["seg_id"], "")
        if not s.get("translatable"):
            tgt = s.get("text", "")
        elif not tgt.strip():
            untranslated.append(s["seg_id"])
        res = _check_segment(s, tgt, glossary)
        term_total += res["term_hits"]
        term_ok += res["term_ok"]
        item = {
            "seg_id": s["seg_id"], "block_id": s.get("block_id"),
            "page": s.get("page"), "page_end": s.get("page_end"),
            "bbox": s.get("bbox"), "bboxes": s.get("bboxes"),
            "kind": s.get("kind"), "section_id": s.get("section_id"),
            "source": s.get("text", ""), "translation": tgt,
            "translated": bool(tgt.strip()) or not s.get("translatable"),
            "protected": s.get("protected", {}),
            "checks": res["checks"], "flags": res["flags"],
        }
        bilingual.append(item)
        if res["flags"]:
            qa_items.append({"seg_id": s["seg_id"], "page": s.get("page"),
                             "flags": res["flags"], "checks": res["checks"]})

    tables = _table_artifacts(seg_doc.get("tables", []), tr, segments)

    def first(kind: str) -> Optional[Dict[str, Any]]:
        return next((s for s in segments if s.get("kind") == kind and s.get("text", "").strip()), None)

    title_seg, abs_seg = first("title"), first("abstract")
    translated_title = tr.get(title_seg["seg_id"], "") if title_seg else ""
    translated_abstract = tr.get(abs_seg["seg_id"], "") if abs_seg else ""

    sections = []
    for sec in seg_doc.get("sections", []):
        title = sec.get("title", "")
        translated = ""
        for s in segments:
            if s.get("kind") == "heading" and s.get("text", "").strip() == title.strip():
                translated = tr.get(s["seg_id"], "")
                break
        sections.append(dict(sec, translated_title=translated))

    n_translatable = sum(1 for s in segments if s.get("translatable"))
    n_translated = n_translatable - len(untranslated)
    critical_flags = {"untranslated", "numbers_preserved", "citations_preserved",
                      "formulas_preserved", "glossary_locked", "negation_preserved",
                      "figure_table_numbers_preserved"}
    critical_failures = [q for q in qa_items if set(q["flags"]) & critical_flags]
    uncertainty = [i for i in seg_doc.get("uncertainty", [])
                   if str(i.get("severity", "")).lower() in ("warning", "error")]
    status = "success"
    if n_translatable and n_translated == 0:
        status = "failed"
    elif untranslated or critical_failures:
        status = "partial"
    if uncertainty:
        status = "partial" if status == "success" else status

    qa = {
        "summary": {
            "segments": len(segments),
            "translatable": n_translatable,
            "translated": n_translated,
            "untranslated": len(untranslated),
            "segments_with_flags": len(qa_items),
            "term_occurrences": term_total,
            "term_occurrences_ok": term_ok,
            "term_consistency": round(term_ok / term_total, 3) if term_total else 1.0,
            "glossary_terms": len(glossary),
        },
        "untranslated": untranslated,
        "items": qa_items,
        "critical_failures": [q["seg_id"] for q in critical_failures],
        "note": "Flags are mechanical checks; a fluent translation still needs human review for meaning.",
    }

    uncertainty = [i for i in seg_doc.get("uncertainty", [])
                   if str(i.get("severity", "")).lower() in ("warning", "error")]
    for sid in untranslated:
        s = next((x for x in segments if x["seg_id"] == sid), {})
        uncertainty.append({"code": "untranslated_segment", "severity": "warning",
                            "message": "Segment %s has no translation." % sid,
                            "page": s.get("page"), "seg_id": sid})
    if critical_failures:
        uncertainty.append({"code": "qa_flags", "severity": "warning",
                            "message": "%d segment(s) failed protected-fact or glossary checks." % len(critical_failures)})

    canon: Dict[str, Any] = {
        "case_id": seg_doc.get("case_id") or case.get("case_id") or case.get("caseId") or case.get("id") or "",
        "status": status,
        "target_language": target,
        "source": seg_doc.get("source", {}),
        "page_count": seg_doc.get("source", {}).get("page_count"),
        "title": title_seg.get("text", "") if title_seg else "",
        "translated_title": translated_title,
        "abstract": abs_seg.get("text", "") if abs_seg else "",
        "translated_abstract": translated_abstract,
        "authors": [s.get("text") for s in segments if s.get("kind") == "authors"],
        "sections": sections,
        "bilingual_paragraphs": bilingual,
        "segments": segments,
        "translation": {
            "target_language": target,
            "title": translated_title,
            "abstract": translated_abstract,
            "paragraphs": [x for x in bilingual if x.get("kind") not in ("table_cell",)],
            "tables": tables,
            "glossary": glossary,
            "qa": qa,
        },
        "translations": tr,
        "tables": tables,
        "formulas": seg_doc.get("formulas", []),
        "figures": seg_doc.get("figures", []),
        "references": [s.get("text") for s in segments if s.get("kind") == "reference"],
        "glossary": glossary,
        "qa": qa,
        "untranslated": untranslated,
        "uncertainty": uncertainty,
        "markdown": "",
        "artifacts": [],
    }
    md = _build_bilingual_md(segments, tr, tables)
    canon["markdown"] = md

    contract_obj = case.get("output_contract") or case.get("contract") or case.get("output")
    fields = contract._leaf_names(contract_obj)
    result: Dict[str, Any] = dict(canon)
    resolution = {"fields": [], "unresolved": []}
    if fields:
        for f in fields:
            ok, val = contract._field_value(f, canon)
            result[f] = val if ok else None
            resolution["fields"].append(f)
            if not ok:
                resolution["unresolved"].append(f)
    result["case_id"] = canon["case_id"]
    result["status"] = status
    result["_contract_resolution"] = resolution
    result["_source"] = canon["source"]
    result["_run"] = {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)),
        "duration_s": round(time.time() - t0, 2),
        "python": sys.version.split()[0],
        "command": "assemble.py --input %s --work %s --output %s" % (input_dir, work, out_dir),
    }

    os.makedirs(out_dir, exist_ok=True)
    result["markdown"] = md
    with open(os.path.join(out_dir, "bilingual.md"), "w", encoding="utf-8") as fh:
        fh.write(md)
    _write(os.path.join(out_dir, "qa_report.json"), qa)
    _write(os.path.join(out_dir, "glossary.json"), {"terms": glossary})
    if os.path.isfile(os.path.join(work, "translations.json")):
        with open(os.path.join(work, "translations.json"), encoding="utf-8") as fh:
            _write(os.path.join(out_dir, "translations.json"), json.load(fh))
    if os.path.isfile(os.path.join(work, "segments.json")):
        with open(os.path.join(work, "segments.json"), encoding="utf-8") as fh:
            _write(os.path.join(out_dir, "segments.json"), json.load(fh))

    artifacts = []
    for root, _, files in os.walk(out_dir):
        for f in sorted(files):
            p = os.path.join(root, f)
            rel = os.path.relpath(p, out_dir).replace("\\", "/")
            if rel == "result.json":
                continue
            artifacts.append(rel)
    result["artifacts"] = artifacts
    _write(os.path.join(out_dir, "result.json"), result)
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description="Assemble bilingual translation and QA")
    ap.add_argument("--input", default="/input")
    ap.add_argument("--work", default="/app/work")
    ap.add_argument("--output", default="/app/output")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    try:
        result = assemble(args.input, args.work, args.output)
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"status": "failed", "error": str(exc)}, ensure_ascii=False))
        return 2
    if not args.quiet:
        print(json.dumps({
            "status": result.get("status"),
            "segments": len(result.get("bilingual_paragraphs", [])),
            "translated": result.get("qa", {}).get("summary", {}).get("translated"),
            "untranslated": result.get("qa", {}).get("summary", {}).get("untranslated"),
            "term_consistency": result.get("qa", {}).get("summary", {}).get("term_consistency"),
            "out": args.output,
        }, ensure_ascii=False, indent=2))
    return 0 if result.get("status") != "failed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
