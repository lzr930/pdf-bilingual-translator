"""End-to-end pipeline."""
from __future__ import annotations

import json
import os
import platform
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

from . import classify, contract, extract, figures, formulas, layout, qa, sections, tables
from .model import Document, Issue


def _find_pdf(case: Dict[str, Any], input_dir: str) -> Optional[str]:
    cands: List[str] = []

    def walk(obj: Any) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                kl = str(k).lower()
                if isinstance(v, str) and (v.lower().endswith(".pdf") or kl in ("pdf", "pdf_path", "file", "path")):
                    cands.append(v)
                else:
                    walk(v)
        elif isinstance(obj, list):
            for x in obj:
                walk(x)

    walk(case)
    for c in cands:
        p = c if os.path.isabs(c) else os.path.join(input_dir, c)
        if os.path.isfile(p) and p.lower().endswith(".pdf"):
            return p
    if os.path.isdir(input_dir):
        pdfs = []
        for root, _, files in os.walk(input_dir):
            for f in files:
                if f.lower().endswith(".pdf"):
                    pdfs.append(os.path.join(root, f))
        if pdfs:
            pdfs.sort(key=lambda p: os.path.getsize(p), reverse=True)
            return pdfs[0]
    return None


def _load_case(input_dir: str) -> Tuple[Dict[str, Any], str]:
    case: Dict[str, Any] = {}
    cpath = os.path.join(input_dir, "case.json")
    if os.path.isfile(cpath):
        try:
            with open(cpath, "r", encoding="utf-8") as fh:
                case = json.load(fh)
        except Exception as exc:  # noqa: BLE001
            case = {"_case_json_error": str(exc)}
    task_md = ""
    for name in ("task.md", "TASK.md", "instructions.md"):
        p = os.path.join(input_dir, name)
        if os.path.isfile(p):
            with open(p, "r", encoding="utf-8", errors="replace") as fh:
                task_md = fh.read()
            break
    return case, task_md


def _audit(doc: Document) -> None:
    if doc.page_count == 0:
        doc.issues.append(Issue("empty_document", "The PDF has no pages or could not be opened.", "error"))
        return
    empty = [p for p in doc.pages if p.n_chars == 0]
    if empty:
        doc.issues.append(Issue(
            "empty_pages", "%d page(s) have no text layer: %s." % (len(empty), ", ".join(str(p.number) for p in empty[:20])),
            "error" if len(empty) == doc.page_count else "warning"))
    for p in doc.pages:
        if p.is_scanned and not p.ocr_used:
            doc.issues.append(Issue(
                "no_text_layer",
                "Page %d looks scanned and no OCR text is available; only the page image is evidence." % p.number,
                "warning", page=p.number, bbox=(0, 0, p.width, p.height)))
        elif p.is_scanned and p.ocr_used:
            doc.issues.append(Issue(
                "ocr_text", "Page %d was read by OCR; characters may be misrecognised." % p.number,
                "warning", page=p.number, bbox=(0, 0, p.width, p.height)))
    # garbled / replacement characters
    total = sum(len(b.text) for b in doc.blocks) or 1
    bad = sum(b.text.count("\ufffd") for b in doc.blocks)
    if bad / total > 0.01:
        doc.issues.append(Issue("garbled_text",
                                "%d replacement characters found; the font encoding may be broken." % bad,
                                "warning"))
    if doc.pages and sum(1 for p in doc.pages if p.n_columns > 1) == 0:
        doc.issues.append(Issue("single_column_layout",
                                "No multi-column gutter was detected; reading order is top-to-bottom.", "info"))

    # page bbox sanity
    for b in doc.blocks:
        p = next((p for p in doc.pages if p.number == b.page), None)
        if p and (b.bbox[0] < -5 or b.bbox[1] < -5 or b.bbox[2] > p.width + 5 or b.bbox[3] > p.height + 5):
            doc.issues.append(Issue("block_out_of_page",
                                    "Block %s extends outside page %d." % (b.id, b.page),
                                    "warning", page=b.page, bbox=b.bbox, block_id=b.id))


def _selfcheck(doc: Document, result: Dict[str, Any], out_dir: str) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []

    def add(name: str, ok: bool, detail: str, level: str = "fail") -> None:
        checks.append({"check": name, "ok": bool(ok), "level": "ok" if ok else level, "detail": detail})

    ids = [b.id for b in doc.blocks]
    add("unique_block_ids", len(ids) == len(set(ids)), "%d blocks, %d unique ids" % (len(ids), len(set(ids))))
    in_bounds = True
    bad = []
    for b in doc.blocks:
        p = next((p for p in doc.pages if p.number == b.page), None)
        if p and (b.bbox[0] < -6 or b.bbox[1] < -6 or b.bbox[2] > p.width + 6 or b.bbox[3] > p.height + 6):
            in_bounds = False
            bad.append(b.id)
    add("blocks_in_page_bounds", in_bounds, "out of bounds: %s" % (bad[:8] or "none"))
    per_page_order = True
    for p in doc.pages:
        bs = sorted([b for b in doc.blocks if b.page == p.number], key=lambda x: x.order)
        vals = [b.order for b in bs]
        if vals != sorted(vals):
            per_page_order = False
    add("reading_order_monotonic", per_page_order, "per-page reading_order is non-decreasing")
    cell_ok = True
    for t in doc.tables:
        for c in t.cells:
            if c.bbox and (c.bbox[0] < t.bbox[0] - 3 or c.bbox[2] > t.bbox[2] + 3 or
                           c.bbox[1] < t.bbox[1] - 3 or c.bbox[3] > t.bbox[3] + 3):
                cell_ok = False
    add("table_cells_inside_table", cell_ok, "%d tables checked" % len(doc.tables))
    add("page_coverage", all(p.n_chars > 0 or p.ocr_used for p in doc.pages),
        "%d/%d pages carry text or OCR" % (sum(1 for p in doc.pages if p.n_chars > 0 or p.ocr_used), doc.page_count))
    unresolved = result.get("_contract_resolution", {}).get("unresolved", [])
    add("contract_fields_resolved", not unresolved, "unresolved: %s" % (unresolved or "none"), "warn")
    add("every_block_has_evidence", all(b.page >= 1 and len(b.bbox) == 4 for b in doc.blocks),
        "all blocks carry page + bbox")
    report = {
        "ok": all(c["ok"] for c in checks if c["level"] == "fail"),
        "checks": checks,
        "counts": {"blocks": len(doc.blocks), "tables": len(doc.tables), "figures": len(doc.figures),
                   "formulas": len(doc.formulas), "sections": len(doc.sections),
                   "references": len(doc.references), "issues": len(doc.issues)},
    }
    contract.write_json(os.path.join(out_dir, "selfcheck.json"), report)
    return report


def run(input_dir: str, out_dir: str, table_strategy: str = "auto", ocr: str = "auto",
        max_pages: Optional[int] = None, verbose: bool = True) -> Dict[str, Any]:
    t0 = time.time()
    doc: Optional[Document] = None
    case, task_md = _load_case(input_dir)
    os.makedirs(out_dir, exist_ok=True)
    pdf_path = _find_pdf(case, input_dir)
    if not pdf_path:
        result = {"case_id": case.get("case_id", ""), "status": "failed",
                  "error": "no PDF found in input directory", "uncertainty": []}
        contract.write_json(os.path.join(out_dir, "result.json"), result)
        return result

    ocr_engine = None
    if ocr != "off":
        ocr_engine = extract.OcrEngine()
        if not ocr_engine.available and ocr == "on":
            pass

    doc = extract.extract(pdf_path, ocr_engine)
    timing = {"extract": time.time() - t0}

    # keep only the first N pages when explicitly limited
    if max_pages and doc.page_count > max_pages:
        doc.issues.append(Issue("page_limit", "Only the first %d pages were parsed." % max_pages, "warning"))
        doc.pages = [p for p in doc.pages if p.number <= max_pages]
        lines = getattr(doc, "_lines_by_page", {})
        doc._lines_by_page = {k: v for k, v in lines.items() if k <= max_pages}  # type: ignore[attr-defined]
        doc.page_count = max_pages

    # --- layout stage
    t = time.time()
    lines_by_page = getattr(doc, "_lines_by_page", {})
    if lines_by_page:
        lines_by_page, furniture = layout.detect_furniture(doc, lines_by_page)
        doc.furniture = furniture
    else:
        furniture = []

    pdf = None
    if doc.backend == "pymupdf":
        try:
            try:
                import pymupdf
            except Exception:
                import fitz as pymupdf  # type: ignore
            pdf = pymupdf.open(pdf_path)
        except Exception as exc:  # noqa: BLE001
            doc.issues.append(Issue("reopen_failed", "Could not reopen the PDF for table/figure geometry: %s" % exc, "warning"))

    if pdf is not None:
        if max_pages and pdf.page_count > max_pages:
            pdf.select(list(range(max_pages)))
        doc.tables = tables.detect_tables_pymupdf(pdf, doc, out_dir)
        if not doc.tables and table_strategy in ("auto", "text"):
            doc.tables = tables.detect_tables_pdfplumber(pdf_path, doc)
            if doc.tables:
                doc.issues.append(Issue("table_backend_pdfplumber",
                                        "Tables were rebuilt with pdfplumber because no ruled table was found.", "info"))
        doc.tables = tables.merge_cross_page_tables(doc.tables, doc)
        doc.figures = figures.detect_figures(pdf, doc, out_dir)
    elif table_strategy in ("auto", "text"):
        doc.tables = tables.detect_tables_pdfplumber(pdf_path, doc)

    exclude_by_page: Dict[int, List[Tuple[float, float, float, float]]] = {}
    for tb in doc.tables:
        exclude_by_page.setdefault(tb.page, []).append(tb.bbox)
    for fg in doc.figures:
        # include the axis labels that usually sit just outside the plot frame
        exclude_by_page.setdefault(fg.page, []).append(
            (fg.bbox[0] - 16, fg.bbox[1] - 16, fg.bbox[2] + 16, fg.bbox[3] + 16))

    all_blocks = []
    for p in doc.pages:
        lines = lines_by_page.get(p.number, [])
        blocks, bands, gutters = layout.build_page_blocks(lines, p, 0, exclude_by_page.get(p.number, []))
        blocks = layout.reading_order(blocks, bands, gutters, p.width)
        all_blocks.extend(blocks)
    # global order
    all_blocks.sort(key=lambda b: (b.page, b.order))
    for i, b in enumerate(all_blocks):
        b.order = i
    doc.blocks = all_blocks
    doc.tables.sort(key=lambda t: (t.page, t.bbox[1]))
    doc.figures.sort(key=lambda f: (f.page, f.bbox[1]))
    timing["layout"] = time.time() - t

    # --- classification
    t = time.time()
    body = classify.body_font_size(doc)
    classify.classify(doc)
    body = classify.body_font_size(doc)
    for b in doc.blocks:
        if b.type == "title" and b.text.strip():
            doc.metadata["title"] = b.text.strip()
        elif b.type == "authors" and b.text.strip():
            doc.metadata["author"] = b.text.strip()
    formulas.extract_formulas(doc, body)
    tables.link_captions(doc.tables, doc.blocks)
    figures.link_captions(doc.figures, doc.blocks)
    figures.audit_figures(doc)
    sections.build_sections(doc)
    sections.parse_references(doc)
    classify.audit_reading_order(doc)
    formulas.audit_formulas(doc)
    _audit(doc)
    timing["classify"] = time.time() - t

    # --- question answering
    t = time.time()
    questions = qa.extract_questions(case, task_md)
    answers: List[Dict[str, Any]] = []
    evidence_pack = None
    if questions:
        evidence_pack = qa.build_evidence(doc, questions)
        for q in questions:
            answers.append(qa.answer_question(q, doc, evidence_pack))
        contract.write_json(os.path.join(out_dir, "evidence_pack.json"), evidence_pack)
        contract.write_json(os.path.join(out_dir, "answer_draft.json"), answers)
    timing["qa"] = time.time() - t

    # --- status
    unresolved = []
    contract_obj = case.get("output_contract") or case.get("contract") or case.get("output")
    n_err = sum(1 for i in doc.issues if i.severity == "error")
    coverage = sum(1 for p in doc.pages if p.n_chars > 0 or p.ocr_used) / max(1, doc.page_count)
    status = "success"
    if doc.page_count == 0 or not doc.blocks:
        status = "failed"
    elif n_err or coverage < 0.6:
        status = "partial"

    result = contract.build_result(doc, case, contract_obj, status, out_dir,
                                   extra={"answers": answers})
    # write the editable artifacts first, so the artifact list is complete
    doc.save(os.path.join(out_dir, "document.json"))
    with open(os.path.join(out_dir, "document.md"), "w", encoding="utf-8") as fh:
        fh.write(doc.markdown())
    tables.save_table_artifacts(doc.tables, out_dir)
    # artifacts list
    art = []
    for root, _, files in os.walk(out_dir):
        for f in sorted(files):
            p = os.path.join(root, f)
            rel = os.path.relpath(p, out_dir).replace("\\", "/")
            if rel in ("result.json", "selfcheck.json"):
                continue
            art.append(rel)
    result["artifacts"] = art
    if result.get("_contract_resolution", {}).get("unresolved"):
        result["status"] = "partial"
    result["_run"] = {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)),
        "duration_s": round(time.time() - t0, 2),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "backend": doc.backend,
        "pdf": os.path.basename(pdf_path),
        "sha256": doc.sha256,
        "stages_s": {k: round(v, 2) for k, v in timing.items()},
        "command": "parse_pdf.py --input %s --output %s" % (input_dir, out_dir),
    }
    result.setdefault("uncertainty", [i.to_dict() for i in doc.issues])

    # --- write
    contract.write_json(os.path.join(out_dir, "result.json"), result)
    check = _selfcheck(doc, result, out_dir)
    if verbose:
        print(json.dumps({
            "status": result["status"],
            "pages": doc.page_count,
            "blocks": len(doc.blocks),
            "columns": [p.n_columns for p in doc.pages],
            "tables": len(doc.tables),
            "figures": len(doc.figures),
            "formulas": len(doc.formulas),
            "sections": len(doc.sections),
            "references": len(doc.references),
            "questions": len(questions),
            "unresolved_contract": result["_contract_resolution"]["unresolved"],
            "selfcheck_ok": check["ok"],
            "out": out_dir,
        }, ensure_ascii=False))
    return result
