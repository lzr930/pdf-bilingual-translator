"""Table reconstruction.

PyMuPDF's line-based detector returns the grid, including repeated bboxes for
merged cells. We turn that into explicit row/col/rowspan/colspan cells and
keep the cell bbox so every value can be checked against the page. A text-only
fallback (pdfplumber) is used only when no ruled table was found at all.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .extract import clean_text
from .model import Cell, Document, Issue, PageInfo, Table

BBox = Tuple[float, float, float, float]


def _rect_key(b: Sequence[float]) -> Tuple[int, int, int, int]:
    return tuple(int(round(v)) for v in b)  # type: ignore[return-value]


def _cell_text(page, bbox: Sequence[float]) -> str:
    try:
        raw = page.get_text("text", clip=tuple(bbox))
    except Exception:
        return ""
    lines = [clean_text(x) for x in raw.splitlines()]
    lines = [x for x in lines if x]
    return " ".join(lines)


def _norm_box(page, b: BBox) -> Optional[BBox]:
    """Map a box from the uncropped PDF space onto the visible page."""
    x0, y0, x1, y1 = (float(v) for v in b)
    if page.rotation == 0:
        off = float(page.mediabox.y0)
        if off > 1.0:
            y0 -= off
            y1 -= off
    pw, ph = float(page.rect.width), float(page.rect.height)
    x0, x1 = max(0.0, min(pw, x0)), max(0.0, min(pw, x1))
    y0, y1 = max(0.0, min(ph, y0)), max(0.0, min(ph, y1))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    return (x0, y0, x1, y1)


def _table_from_pymupdf(tab, page, page_no: int, idx: int, page_area: float,
                        scan: bool) -> Optional[Table]:
    rows = getattr(tab, "rows", []) or []
    n_cols = int(getattr(tab, "col_count", 0) or 0)
    if len(rows) < 2 or n_cols < 2:
        return None
    bbox = _norm_box(page, tuple(float(v) for v in tab.bbox))
    if bbox is None:
        return None
    if (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]) < 0.004 * page_area:
        return None
    if (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]) > 0.85 * page_area:
        return None  # a page frame, not a table
    grid: List[List[Optional[BBox]]] = []
    for row in rows:
        cells = list(getattr(row, "cells", []) or [])
        if len(cells) < n_cols:
            cells = cells + [None] * (n_cols - len(cells))
        grid.append([_norm_box(page, c) if c else None for c in cells[:n_cols]])
    if not grid:
        return None

    out_cells: List[Cell] = []
    emitted = set()
    header_rows = 1
    if len(grid) >= 2:
        first = [c for c in grid[0] if c]
        if any(c is None for c in grid[0]) and all(c is not None for c in grid[1]):
            header_rows = 2
        elif first and not any(any(ch.isdigit() for ch in _cell_text(page, c)) for c in first):
            header_rows = 1
        else:
            header_rows = 0
    # grid lines inferred from every cell edge: the detector reports one bbox for
    # a merged cell and None for the slots it covers, so width/height in grid
    # units is the only reliable span signal
    def _cluster_lines(vals: List[float], tol: float = 3.0) -> List[float]:
        vals = sorted(vals)
        out: List[float] = []
        for v in vals:
            if not out or v - out[-1] > tol:
                out.append(v)
            else:
                out[-1] = (out[-1] + v) / 2.0
        return out

    xlines = _cluster_lines([v for row in grid for c in row if c for v in (c[0], c[2])])
    ylines = _cluster_lines([v for row in grid for c in row if c for v in (c[1], c[3])])

    def _span_index(lines: List[float], v: float) -> int:
        best, bd = 0, 1e18
        for i, x in enumerate(lines):
            d = abs(x - v)
            if d < bd:
                best, bd = i, d
        return best

    for ri, row in enumerate(grid):
        ci = 0
        while ci < n_cols:
            b = row[ci]
            if b is None:
                ci += 1
                continue
            key = _rect_key(b)
            if key in emitted:
                ci += 1
                continue
            colspan = 1
            if len(xlines) >= 2:
                colspan = max(1, _span_index(xlines, b[2]) - _span_index(xlines, b[0]))
            rowspan = 1
            if len(ylines) >= 2:
                rowspan = max(1, _span_index(ylines, b[3]) - _span_index(ylines, b[1]))
            # guard against a mis-clustered edge producing an absurd span
            colspan = min(colspan, n_cols - ci)
            rowspan = min(rowspan, len(grid) - ri)
            text = _cell_text(page, b)
            conf = 1.0
            if scan and not text:
                conf = 0.35
            out_cells.append(Cell(row=ri, col=ci, text=text, bbox=b, rowspan=rowspan,
                                  colspan=colspan, header=ri < header_rows, confidence=conf))
            emitted.add(key)
            ci += colspan
    if not out_cells:
        return None
    filled = len(out_cells)
    if filled < 2:
        return None
    avg_conf = sum(c.confidence for c in out_cells) / max(1, len(out_cells))
    return Table(
        id="p%d-t%d" % (page_no, idx), page=page_no, bbox=bbox,
        n_rows=len(grid), n_cols=n_cols, cells=out_cells, header_rows=header_rows,
        method="lines", confidence=round(avg_conf, 3),
    )


def detect_tables_pymupdf(pdf, doc: Document, out_dir: str, render=None) -> List[Table]:
    tables: List[Table] = []
    for pno in range(pdf.page_count):
        page = pdf[pno]
        page_area = max(1.0, page.rect.width * page.rect.height)
        found = []
        for strategy in ("lines_strict", "lines"):
            try:
                tabs = page.find_tables(strategy=strategy)
            except Exception:
                tabs = []
            if tabs:
                found = tabs
                break
        if not found:
            continue
        seen = []
        for k, tab in enumerate(found):
            t = _table_from_pymupdf(tab, page, pno + 1, len(tables) + 1, page_area,
                                    scan=doc.pages[pno].is_scanned if pno < len(doc.pages) else False)
            if t is None:
                continue
            # drop near-duplicate detections
            if any(abs(t.bbox[0] - s[0]) < 4 and abs(t.bbox[1] - s[1]) < 4 and
                   abs(t.bbox[2] - s[2]) < 4 and abs(t.bbox[3] - s[3]) < 4 for s in seen):
                continue
            seen.append(t.bbox)
            t.order = len(tables)
            tables.append(t)
            if len(t.cells) and any(c.confidence < 0.6 for c in t.cells):
                doc.issues.append(Issue(
                    "table_structure_uncertain",
                    "Table %s has cells without extractable text; structure is from ruling lines only." % t.id,
                    "warning", page=t.page, bbox=t.bbox, block_id=t.id))
    return tables


def detect_tables_pdfplumber(path: str, doc: Document) -> List[Table]:
    try:
        import pdfplumber
    except Exception:
        return []
    tables: List[Table] = []
    try:
        with pdfplumber.open(path) as pdf:
            for pno, page in enumerate(pdf.pages):
                if pno >= doc.page_count:
                    break
                try:
                    found = page.find_tables({
                        "vertical_strategy": "lines",
                        "horizontal_strategy": "lines",
                        "intersection_tolerance": 3,
                    })
                except Exception:
                    found = []
                for ft in found:
                    try:
                        grid = ft.extract()
                        bbox = (float(ft.bbox[0]), float(ft.bbox[1]),
                                float(ft.bbox[2]), float(ft.bbox[3]))
                    except Exception:
                        continue
                    if not grid or len(grid) < 2:
                        continue
                    n_cols = max(len(r) for r in grid)
                    if n_cols < 2:
                        continue
                    # pdfplumber may report shapes from the whole uncropped
                    # MediaBox; keep only boxes that lie inside this page's crop
                    pb = page.bbox
                    if not (bbox[0] >= pb[0] - 2 and bbox[1] >= pb[1] - 2
                            and bbox[2] <= pb[2] + 2 and bbox[3] <= pb[3] + 2):
                        continue
                    page_area = max(1.0, float(page.width) * float(page.height))
                    if (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]) > 0.85 * page_area:
                        continue
                    cells = []
                    for ri, row in enumerate(grid):
                        for ci, val in enumerate(row):
                            txt = clean_text((val or "").replace("\n", " "))
                            cells.append(Cell(row=ri, col=ci, text=txt, header=ri == 0))
                    tables.append(Table(
                        id="p%d-t%d" % (pno + 1, len(tables) + 1), page=pno + 1, bbox=bbox,
                        n_rows=len(grid), n_cols=n_cols, cells=cells, header_rows=1,
                        method="text_lines", confidence=0.7,
                    ))
                    doc.issues.append(Issue(
                        "table_bbox_estimated",
                        "Table %s was rebuilt by pdfplumber; its page bbox is an estimate." % tables[-1].id,
                        "warning", page=pno + 1))
    except Exception as exc:  # noqa: BLE001
        doc.issues.append(Issue("table_backend_failed", "pdfplumber table pass failed: %s" % exc, "warning"))
    return tables


def merge_cross_page_tables(tables: List[Table], doc: Document) -> List[Table]:
    """Merge a table that continues on the next page when the geometry and the
    column count agree and no other table sits between them."""
    by_page: Dict[int, List[Table]] = {}
    for t in tables:
        by_page.setdefault(t.page, []).append(t)
    merged: List[Table] = []
    used = set()
    for t in sorted(tables, key=lambda x: (x.page, x.bbox[1])):
        if t.id in used:
            continue
        cur = t
        while True:
            page = next((p for p in doc.pages if p.number == cur.page), None)
            if page is None:
                break
            nxt = None
            for cand in by_page.get(cur.page + 1, []):
                if cand.id in used:
                    continue
                if cand.n_cols == cur.n_cols and cand.bbox[1] < page.height * 0.30:
                    nxt = cand
                    break
            if nxt is None or cur.bbox[3] < page.height * 0.72:
                break
            # append rows, skipping a repeated header row
            offset = cur.n_rows
            skip = 0
            if nxt.header_rows and cur.header_rows:
                first = [c.text for c in nxt.cells if c.row == 0]
                prev_head = [c.text for c in cur.cells if c.row == 0]
                if first and prev_head and sum(a.strip() == b.strip() for a, b in zip(first, prev_head)) >= max(1, len(first) // 2):
                    skip = 1
            for c in nxt.cells:
                if c.row < skip:
                    continue
                c.row = c.row - skip + offset
                cur.cells.append(c)
            cur.n_rows = offset + max(0, nxt.n_rows - skip)
            cur.continued_on_pages.append(nxt.page)
            cur.bbox = (min(cur.bbox[0], nxt.bbox[0]), cur.bbox[1],
                        max(cur.bbox[2], nxt.bbox[2]), max(cur.bbox[3], nxt.bbox[3]))
            used.add(nxt.id)
            doc.issues.append(Issue(
                "cross_page_table",
                "Table %s continues on page %d and was merged (%d rows)." % (cur.id, nxt.page, cur.n_rows),
                "info", page=cur.page, bbox=cur.bbox, block_id=cur.id))
            break
        merged.append(cur)
    return merged


def link_captions(tables: List[Table], blocks: List, scan_range: float = 90.0) -> None:
    caps = [b for b in blocks if getattr(b, "type", "") == "caption"]
    for t in tables:
        best = None
        best_d = 1e9
        for b in caps:
            if b.page != t.page:
                continue
            if b.bbox[1] >= t.bbox[3] - 2:
                d = b.bbox[1] - t.bbox[3]
            elif b.bbox[3] <= t.bbox[1] + 2:
                d = t.bbox[1] - b.bbox[3]
            else:
                continue
            if d < best_d and d <= scan_range:
                best, best_d = b, d
        if best is not None:
            t.caption = best.text
            t.caption_block = best.id


def save_table_artifacts(tables: List[Table], out_dir: str) -> None:
    tdir = os.path.join(out_dir, "tables")
    os.makedirs(tdir, exist_ok=True)
    for t in tables:
        with open(os.path.join(tdir, t.id + ".csv"), "w", encoding="utf-8", newline="") as fh:
            fh.write(t.csv())
        with open(os.path.join(tdir, t.id + ".md"), "w", encoding="utf-8") as fh:
            fh.write(t.markdown() + "\n")
