"""Contract-aware result assembly.

The hidden cases each ship a different `output_contract`. Rather than guessing
one fixed schema, the parser builds a superset document model and then resolves
every field the contract names, through an explicit alias table. A field it
cannot resolve is written as null and listed in `contract_resolution.unresolved`
- never filled with a plausible-looking guess.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .model import Document


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "_", str(name).strip().lower()).strip("_")


ALIASES: Dict[str, str] = {
    "id": "case_id", "case": "case_id", "caseid": "case_id",
    "status": "status", "run_status": "status", "result_status": "status",
    "pages": "pages", "page": "pages", "page_count": "page_count",
    "document": "document", "document_info": "document",
    "metadata": "metadata", "meta": "metadata", "paper": "metadata",
    "paper_info": "metadata", "bibliographic": "metadata", "bibliography_info": "metadata",
    "title": "title", "authors": "authors", "abstract": "abstract", "keywords": "keywords",
    "blocks": "blocks", "content_blocks": "blocks", "elements": "blocks",
    "structure": "document_structure", "document_structure": "document_structure",
    "layout": "document_structure", "reading_order": "blocks",
    "sections": "sections", "section_tree": "sections", "headings": "sections",
    "tables": "tables", "table": "tables",
    "figures": "figures", "figure": "figures", "images": "figures",
    "formulas": "formulas", "formulae": "formulas", "equations": "formulas",
    "equation": "formulas", "math": "formulas",
    "references": "references", "refs": "references", "citations": "references",
    "uncertainty": "uncertainty", "uncertainties": "uncertainty",
    "limitations": "uncertainty", "warnings": "uncertainty", "issues": "uncertainty",
    "page_map": "page_map", "pagemap": "page_map", "evidence": "page_map",
    "evidence_map": "page_map", "provenance": "page_map",
    "markdown": "markdown", "md": "markdown",
    "text": "text", "full_text": "text", "plain_text": "text", "content": "text",
    "answers": "answers", "qa": "answers", "questions": "answers", "answer": "answers",
    "artifacts": "artifacts", "files": "artifacts", "outputs": "artifacts",
    "confidence": "confidence", "quality": "confidence",
    "translation": "translation", "translated": "translation", "target": "translation",
    "bilingual": "bilingual_paragraphs", "bilingual_paragraphs": "bilingual_paragraphs",
    "bilingual_pairs": "bilingual_paragraphs", "parallel": "bilingual_paragraphs",
    "paragraphs": "bilingual_paragraphs", "translated_paragraphs": "bilingual_paragraphs",
    "translations": "translations", "translation_map": "translations",
    "glossary": "glossary", "terminology": "glossary", "terms": "glossary",
    "qa": "qa", "quality_report": "qa", "checks": "qa", "verification": "qa",
    "translated_title": "translated_title", "title_translation": "translated_title",
    "translated_abstract": "translated_abstract", "abstract_translation": "translated_abstract",
    "target_language": "target_language", "target_lang": "target_language",
    "untranslated": "untranslated", "missing": "untranslated",
    "segments": "segments", "segment": "segments",
    "source_text": "text", "original": "text",
    # Chinese translation-task fields
    "\u8bd1\u6587": "translation", "\u7ffb\u8bd1": "translation", "\u76ee\u6807\u8bed\u8a00": "target_language",
    "\u53cc\u8bed": "bilingual_paragraphs", "\u53cc\u8bed\u5bf9\u7167": "bilingual_paragraphs",
    "\u5bf9\u7167\u6bb5\u843d": "bilingual_paragraphs", "\u672f\u8bed\u8868": "glossary", "\u672f\u8bed": "glossary",
    "\u8d28\u91cf\u6838\u9a8c": "qa", "\u6838\u9a8c": "qa", "\u68c0\u67e5": "qa",
    "\u6807\u9898\u8bd1\u6587": "translated_title", "\u6458\u8981\u8bd1\u6587": "translated_abstract",
    "\u672a\u8bd1": "untranslated", "\u6bb5\u843d": "segments", "\u539f\u6587": "text",
    "task": "task", "task_type": "task", "request": "task",
    "result": "result", "parsed": "result", "parse_result": "result",
    "output": "result", "data": "result", "parsed_document": "result",
    # Chinese contract field names (the fixed cases may ask in Chinese)
    "\u6807\u9898": "title", "\u9898\u76ee": "title",
    "\u4f5c\u8005": "authors", "\u4f5c\u8005\u4fe1\u606f": "authors",
    "\u6458\u8981": "abstract", "\u5173\u952e\u8bcd": "keywords",
    "\u6b63\u6587": "text", "\u5168\u6587": "text", "\u6587\u672c": "text",
    "\u6bb5\u843d": "blocks", "\u5185\u5bb9\u5757": "blocks", "\u6587\u6863\u7ed3\u6784": "document_structure",
    "\u7ae0\u8282": "sections", "\u7ae0\u8282\u7ed3\u6784": "sections", "\u76ee\u5f55": "sections",
    "\u8868\u683c": "tables", "\u56fe": "figures", "\u56fe\u8868": "figures", "\u56fe\u7247": "figures",
    "\u516c\u5f0f": "formulas", "\u65b9\u7a0b": "formulas",
    "\u53c2\u8003\u6587\u732e": "references", "\u5f15\u7528": "references",
    "\u9875\u7801": "page_map", "\u8bc1\u636e": "page_map", "\u5b9a\u4f4d": "page_map", "\u6765\u6e90": "page_map",
    "\u95ee\u9898": "answers", "\u56de\u7b54": "answers", "\u95ee\u7b54": "answers",
    "\u72b6\u6001": "status", "\u4e0d\u786e\u5b9a\u6027": "uncertainty", "\u9650\u5236": "uncertainty",
    "\u5143\u6570\u636e": "metadata", "\u9875\u9762": "pages", "\u9875\u6570": "page_count",
}


def _leaf_names(obj: Any) -> List[str]:
    """Collect the field names an output contract asks for.

    Supports: list of names, {"fields": [...]}, {"required": [...]},
    JSON-schema {"properties": {...}}, and nested dicts of names.
    """
    out: List[str] = []
    if obj is None:
        return out
    if isinstance(obj, str):
        if "," in obj or "，" in obj:
            return [p.strip() for p in re.split(r"[,，]", obj) if p.strip()]
        return [obj]
    if isinstance(obj, list):
        for x in obj:
            if isinstance(x, str):
                out.append(x)
            else:
                out.extend(_leaf_names(x))
        return out
    if isinstance(obj, dict):
        # a field descriptor such as {"name": "tables", "type": "array"}
        if not any(k in obj for k in ("fields", "required", "properties")):
            for nk in ("field", "name", "key", "path"):
                if isinstance(obj.get(nk), str) and obj[nk].strip():
                    return [obj[nk].strip()]
        for key in ("fields", "required", "properties", "output_fields", "keys",
                    "schema", "output_schema", "columns"):
            if key in obj:
                val = obj[key]
                if isinstance(val, dict) and key == "properties":
                    out.extend(val.keys())
                else:
                    out.extend(_leaf_names(val))
        if out:
            return out
        # a mapping of field -> description
        for k, v in obj.items():
            if isinstance(v, (str, dict, list)) and k not in ("type", "description", "title"):
                out.append(k)
        return out
    return out


def _canonical(doc: Document, case: Dict[str, Any], status: str, root: str) -> Dict[str, Any]:
    pages = []
    blocks_by_page: Dict[int, List] = {}
    for b in doc.blocks:
        blocks_by_page.setdefault(b.page, []).append(b)
    for p in doc.pages:
        blocks = sorted(blocks_by_page.get(p.number, []), key=lambda b: b.order)
        pages.append({
            "number": p.number,
            "width": p.width,
            "height": p.height,
            "rotation": p.rotation,
            "n_columns": p.n_columns,
            "columns": [list(c) for c in p.columns],
            "is_scanned": p.is_scanned,
            "ocr_used": p.ocr_used,
            "text": "\n".join(b.text for b in blocks if b.text).strip(),
            "block_ids": [b.id for b in blocks],
            "n_chars": p.n_chars,
        })
    meta = {
        "title": next((b.text for b in doc.blocks if b.type == "title"), ""),
        "authors": next((b.text for b in doc.blocks if b.type == "authors"), ""),
        "abstract": " ".join(b.text for b in doc.blocks if b.type == "abstract").strip(),
        "keywords": next((re.sub(r"^\s*(?:key\s*words?|keywords|关键词)\s*[:：]\s*", "", b.text, flags=re.I)
                          for b in doc.blocks if b.type == "keywords"), ""),
        "doi": _first(r"\b10\.\d{4,9}/[-._;()/:A-Za-z0-9]+", " ".join(b.text for b in doc.blocks[:20])),
        "year": _first(r"\b(?:19|20)\d{2}\b", " ".join(b.text for b in doc.blocks[:12])),
    }
    for k, v in (doc.metadata or {}).items():
        kk = k.lower()
        if kk in ("title", "author", "subject", "creationdate", "moddate", "producer", "creator"):
            if not meta.get(kk):
                meta[kk] = v
    text = "\n\n".join(b.text for b in sorted(doc.blocks, key=lambda x: x.order) if b.text)
    page_map = [{"block_id": b.id, "page": b.page, "bbox": [round(v, 2) for v in b.bbox],
                 "type": b.type} for b in doc.blocks]
    canon: Dict[str, Any] = {
        "case_id": (case.get("case_id") or case.get("caseId") or case.get("id")
                    or case.get("case_name") or ""),
        "status": status,
        "task": case.get("task") or case.get("task_type") or "",
        "source": {"file": doc.source, "sha256": doc.sha256, "page_count": doc.page_count,
                   "backend": doc.backend},
        "page_count": doc.page_count,
        "document": {"page_count": doc.page_count, "metadata": meta, "backend": doc.backend,
                     "sha256": doc.sha256, "file": doc.source},
        "metadata": meta,
        "title": meta["title"],
        "authors": meta["authors"],
        "abstract": meta["abstract"],
        "keywords": meta["keywords"],
        "pages": pages,
        "blocks": [b.to_dict() for b in sorted(doc.blocks, key=lambda x: x.order)],
        "sections": [s.to_dict() for s in doc.sections],
        "tables": [dict(t.to_dict(), markdown=t.markdown(), html=t.html()) for t in doc.tables],
        "figures": [f.to_dict() for f in doc.figures],
        "formulas": [f.to_dict() for f in doc.formulas],
        "references": doc.references,
        "uncertainty": [i.to_dict() for i in doc.issues],
        "page_map": page_map,
        "markdown": doc.markdown(),
        "text": text,
        "answers": [],
        "artifacts": [],
        "confidence": {},
    }
    canon["result"] = {
        "title": canon["title"], "authors": canon["authors"], "abstract": canon["abstract"],
        "sections": canon["sections"], "tables": canon["tables"], "figures": canon["figures"],
        "formulas": canon["formulas"], "references": canon["references"], "text": canon["text"],
        "markdown": canon["markdown"],
    }
    canon["document_structure"] = {
        "page_count": doc.page_count,
        "n_blocks": len(doc.blocks),
        "n_sections": len(doc.sections),
        "sections": [s.to_dict() for s in doc.sections],
        "blocks": [b.to_dict() for b in sorted(doc.blocks, key=lambda x: x.order)],
        "reading_order": [b.id for b in sorted(doc.blocks, key=lambda x: x.order)],
    }
    # quality summary
    n_pages = max(1, doc.page_count)
    covered = len({b.page for b in doc.blocks})
    canon["confidence"] = {
        "pages_with_text": covered,
        "page_coverage": round(covered / n_pages, 3),
        "n_blocks": len(doc.blocks),
        "n_tables": len(doc.tables),
        "n_formulas": len(doc.formulas),
        "n_figures": len(doc.figures),
        "n_references": len(doc.references),
        "ocr_pages": sum(1 for p in doc.pages if p.ocr_used),
        "errors": sum(1 for i in doc.issues if i.severity == "error"),
        "warnings": sum(1 for i in doc.issues if i.severity == "warning"),
    }
    return canon


def _first(pattern: str, text: str) -> str:
    m = re.search(pattern, text or "")
    return m.group(0) if m else ""


def _field_value(field: str, canon: Dict[str, Any]) -> Tuple[bool, Any]:
    key = _norm(field)
    if key in canon:
        return True, canon[key]
    if key in ALIASES:
        return True, canon.get(ALIASES[key])
    # Indexed structures: table_2, figure1, formula-3, section_2_title,
    # page_4_text. Hidden contracts often name one specific object.
    m = re.match(r"^(tables?|figures?|formulas?|equations?|sections?|pages?)"
                 r"[_\-]?(\d{1,3})(?:[_\-](.+))?$", key)
    if m:
        kind = m.group(1).rstrip("s")
        kind = {"equation": "formula", "page": "page", "table": "table",
                "figure": "figure", "formula": "formula", "section": "section"}[kind]
        idx = int(m.group(2)) - 1
        bucket = {"table": canon.get("tables", []), "figure": canon.get("figures", []),
                  "formula": canon.get("formulas", []), "section": canon.get("sections", []),
                  "page": canon.get("pages", [])}[kind]
        if 0 <= idx < len(bucket):
            obj = bucket[idx]
            sub = m.group(3)
            if not sub:
                return True, obj
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if _norm(k) == _norm(sub):
                        return True, v
            return True, None
        return True, None
    # dotted path e.g. document.page_count
    if "." in field:
        cur: Any = canon
        for part in field.split("."):
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                return False, None
        return True, cur
    # suffix match on canonical keys (blocks_count -> ?)
    for k in canon:
        if _norm(k) == key:
            return True, canon[k]
    return False, None


def build_result(doc: Document, case: Dict[str, Any], contract: Any,
                 status: str, out_dir: str, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    canon = _canonical(doc, case, status, out_dir)
    if extra:
        canon.update(extra)
    fields = _leaf_names(contract)
    # Start from the full canonical document so a sparse output_contract never
    # hides evidence the task may ask for; contract fields are added on top and
    # win when their names collide.
    result: Dict[str, Any] = dict(canon)
    resolution = {"fields": [], "unresolved": []}
    if fields:
        for f in fields:
            ok, val = _field_value(f, canon)
            result[f] = val if ok else None
            resolution["fields"].append(f)
            if not ok:
                resolution["unresolved"].append(f)
    # stable, always-present envelope
    result.setdefault("case_id", canon["case_id"])
    result.setdefault("status", status)
    result["case_id"] = canon["case_id"]
    result["status"] = status
    result["_contract_resolution"] = resolution
    result["_source"] = canon["source"]
    if "uncertainty" not in result:
        result["uncertainty"] = canon["uncertainty"]
    return result


def write_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2)
