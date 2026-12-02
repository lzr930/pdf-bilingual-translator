"""Figure regions and crops.

Raster images and dense vector drawings are detected geometrically, cropped to
PNG, and linked to the nearest caption. The parser records where a figure is;
it never claims to understand what the figure shows.
"""
from __future__ import annotations

import os
from typing import List, Optional, Tuple

from .model import Document, Figure, Issue

BBox = Tuple[float, float, float, float]


def _area(b: BBox) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _iou(a: BBox, b: BBox) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    if inter <= 0:
        return 0.0
    return inter / max(1.0, _area(a) + _area(b) - inter)


def _overlaps(a: BBox, b: BBox, frac: float = 0.5) -> bool:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    return inter > frac * min(_area(a), _area(b))


def _cluster(boxes: List[BBox], tol: float = 12.0) -> List[BBox]:
    groups: List[List[BBox]] = []
    for b in sorted(boxes, key=lambda x: (x[1], x[0])):
        placed = False
        for g in groups:
            gb = (min(x[0] for x in g), min(x[1] for x in g), max(x[2] for x in g), max(x[3] for x in g))
            if not (b[0] > gb[2] + tol or b[2] < gb[0] - tol or b[1] > gb[3] + tol or b[3] < gb[1] - tol):
                g.append(b)
                placed = True
                break
        if not placed:
            groups.append([b])
    out = []
    for g in groups:
        out.append((min(x[0] for x in g), min(x[1] for x in g), max(x[2] for x in g), max(x[3] for x in g)))
    return out


def _to_page_bbox(page, b: BBox) -> Optional[BBox]:
    """Clip a drawing/image box to the visible page rectangle.

    Some exporters (notably slide decks saved as PDF) keep one tall MediaBox and
    give each page a CropBox lower down. PyMuPDF reports text in cropped page
    coordinates but drawings in the uncropped space, so shift by the crop origin.
    """
    x0, y0, x1, y1 = b
    if page.rotation == 0:
        off = float(page.mediabox.y0)
        if off > 1.0:
            y0 -= off
            y1 -= off
    pw, ph = float(page.rect.width), float(page.rect.height)
    x0, x1 = max(0.0, min(pw, x0)), max(0.0, min(pw, x1))
    y0, y1 = max(0.0, min(ph, y0)), max(0.0, min(ph, y1))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    return (x0, y0, x1, y1)


def detect_figures(pdf, doc: Document, out_dir: str) -> List[Figure]:
    figures: List[Figure] = []
    figdir = os.path.join(out_dir, "figures")
    os.makedirs(figdir, exist_ok=True)
    table_boxes = [(t.page, t.bbox) for t in doc.tables]
    for pno in range(pdf.page_count):
        page = pdf[pno]
        info = doc.pages[pno] if pno < len(doc.pages) else None
        pw, ph = page.rect.width, page.rect.height
        page_area = max(1.0, pw * ph)
        candidates: List[Tuple[BBox, str]] = []

        # raster images
        try:
            images = page.get_images(full=True)
        except Exception:
            images = []
        seen = []
        for img in images:
            xref = img[0]
            try:
                rects = page.get_image_rects(xref)
            except Exception:
                rects = []
            for rect in rects:
                b = _to_page_bbox(page, (float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1)))
                if b is None:
                    continue
                if _area(b) < 0.015 * page_area or (b[3] - b[1]) < 40 or (b[2] - b[0]) < 40:
                    continue
                if info is not None and info.is_scanned and _area(b) > 0.8 * page_area:
                    continue  # the scan itself, not a figure
                if any(_iou(b, s) > 0.6 for s in seen):
                    continue
                if any(pg == pno + 1 and _overlaps(b, tb, 0.6) for pg, tb in table_boxes):
                    continue
                seen.append(b)
                candidates.append((b, "raster"))

        # vector drawings (plots made of paths)
        try:
            drawings = page.get_drawings()
        except Exception:
            drawings = []
        boxes = []
        for d in drawings:
            r = d.get("rect")
            if r is None:
                continue
            b = _to_page_bbox(page, (float(r.x0), float(r.y0), float(r.x1), float(r.y1)))
            if b is None:
                continue
            if _area(b) < 4:
                continue
            if _area(b) > 0.7 * page_area:
                continue
            boxes.append(b)
        for b in _cluster(boxes):
            if len(boxes) < 3:
                break
            if _area(b) < 0.035 * page_area or (b[3] - b[1]) < 60:
                continue
            if any(_overlaps(b, c[0], 0.5) for c in candidates):
                continue
            if any(pg == pno + 1 and _overlaps(b, tb, 0.5) for pg, tb in table_boxes):
                continue
            candidates.append((b, "vector"))

        for k, (b, kind) in enumerate(candidates):
            fid = "p%d-fig%d" % (pno + 1, len(figures) + 1)
            path = os.path.join(figdir, fid + ".png")
            try:
                pix = page.get_pixmap(clip=b, dpi=170)
                pix.save(path)
            except Exception:
                path = ""
            figures.append(Figure(id=fid, page=pno + 1, bbox=b, image_path=path, kind=kind))
    return figures


def link_captions(figures: List[Figure], blocks: List, scan_range: float = 110.0) -> None:
    caps = [b for b in blocks if getattr(b, "type", "") == "caption"]
    for f in figures:
        best, best_d = None, 1e9
        for b in caps:
            if b.page != f.page:
                continue
            if b.bbox[1] >= f.bbox[3] - 2:
                d = b.bbox[1] - f.bbox[3]
            elif b.bbox[3] <= f.bbox[1] + 2:
                d = f.bbox[1] - b.bbox[3]
            else:
                continue
            if d < best_d and d <= scan_range:
                best, best_d = b, d
        if best is not None:
            f.caption = best.text
            f.caption_block = best.id


def audit_figures(doc: Document) -> None:
    matched = {f.caption_block for f in doc.figures if f.caption_block}
    for b in doc.blocks:
        if b.type == "caption" and b.id not in matched:
            doc.issues.append(Issue(
                "caption_unmatched",
                "Caption %s could not be linked to a detected figure or table." % b.id,
                "warning", page=b.page, bbox=b.bbox, block_id=b.id))
