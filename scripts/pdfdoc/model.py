"""Core data model for the evidence-anchored PDF document parser.

Every object keeps a page number (1-based) and a bbox in PDF points so any
downstream answer can be traced back to a rectangle on a specific page.
Coordinates are never rescaled in place; a normalised copy is exposed next to
the absolute one.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Iterable, List, Optional, Tuple


def r(v: float, nd: int = 2) -> float:
    return round(float(v), nd)


def bbox_list(b: Iterable[float]) -> List[float]:
    x0, y0, x1, y1 = b
    return [r(x0), r(y0), r(x1), r(y1)]


@dataclass
class Span:
    text: str
    bbox: Tuple[float, float, float, float]
    size: float
    font: str
    flags: int
    color: int
    origin_y: float
    script: int = 0          # 1 superscript, -1 subscript, 0 baseline

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "bbox": bbox_list(self.bbox),
            "size": r(self.size),
            "font": self.font,
            "flags": self.flags,
            "script": ("sup" if self.script == 1 else "sub" if self.script == -1 else "base"),
        }


@dataclass
class Line:
    page: int
    bbox: Tuple[float, float, float, float]
    text: str
    spans: List[Span] = field(default_factory=list)
    size: float = 10.0
    bold: bool = False
    italic: bool = False
    font: str = ""
    direction: Tuple[float, float] = (1.0, 0.0)
    block_no: int = 0
    line_no: int = 0
    source: str = "text"     # text | ocr
    ocr_conf: float = 1.0

    @property
    def x0(self) -> float:
        return self.bbox[0]

    @property
    def y0(self) -> float:
        return self.bbox[1]

    @property
    def x1(self) -> float:
        return self.bbox[2]

    @property
    def y1(self) -> float:
        return self.bbox[3]

    @property
    def width(self) -> float:
        return max(0.0, self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> float:
        return max(0.0, self.bbox[3] - self.bbox[1])

    @property
    def cx(self) -> float:
        return (self.bbox[0] + self.bbox[2]) / 2.0

    @property
    def cy(self) -> float:
        return (self.bbox[1] + self.bbox[3]) / 2.0

    @property
    def baseline(self) -> float:
        if self.spans:
            return max(s.origin_y for s in self.spans)
        return self.bbox[3]


@dataclass
class Block:
    id: str
    page: int
    bbox: Tuple[float, float, float, float]
    type: str                      # title|authors|heading|paragraph|abstract|caption|footnote|reference|formula|other
    text: str
    lines: List[Line] = field(default_factory=list)
    order: int = 0
    level: int = 0
    number: str = ""
    section_id: str = ""
    column: int = 0
    continued_from: Optional[str] = None
    continued_to: Optional[str] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def y0(self) -> float:
        return self.bbox[1]

    @property
    def y1(self) -> float:
        return self.bbox[3]

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "id": self.id,
            "page": self.page,
            "bbox": bbox_list(self.bbox),
            "type": self.type,
            "text": self.text,
            "reading_order": self.order,
            "level": self.level,
            "column": self.column,
        }
        if self.number:
            d["number"] = self.number
        if self.section_id:
            d["section_id"] = self.section_id
        if self.continued_from:
            d["continued_from"] = self.continued_from
        if self.continued_to:
            d["continued_to"] = self.continued_to
        if self.meta:
            d["meta"] = self.meta
        return d


@dataclass
class Cell:
    row: int
    col: int
    text: str
    bbox: Optional[Tuple[float, float, float, float]] = None
    rowspan: int = 1
    colspan: int = 1
    header: bool = False
    confidence: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        d = {"row": self.row, "col": self.col, "text": self.text,
             "rowspan": self.rowspan, "colspan": self.colspan, "header": self.header}
        if self.bbox:
            d["bbox"] = bbox_list(self.bbox)
        if self.confidence < 1.0:
            d["confidence"] = r(self.confidence)
        return d


@dataclass
class Table:
    id: str
    page: int
    bbox: Tuple[float, float, float, float]
    n_rows: int
    n_cols: int
    cells: List[Cell] = field(default_factory=list)
    caption: str = ""
    caption_block: str = ""
    order: int = 0
    header_rows: int = 0
    method: str = "lines"
    confidence: float = 1.0
    continued_on_pages: List[int] = field(default_factory=list)
    image_path: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "id": self.id,
            "page": self.page,
            "bbox": bbox_list(self.bbox),
            "n_rows": self.n_rows,
            "n_cols": self.n_cols,
            "header_rows": self.header_rows,
            "cells": [c.to_dict() for c in self.cells],
            "method": self.method,
            "confidence": r(self.confidence),
        }
        if self.caption:
            d["caption"] = self.caption
        if self.caption_block:
            d["caption_block"] = self.caption_block
        if self.continued_on_pages:
            d["continued_on_pages"] = self.continued_on_pages
        if self.image_path:
            d["image_path"] = self.image_path
        return d

    def markdown(self) -> str:
        """Markdown grid. Merged labels sit in their top-left slot; covered
        slots stay empty and the exact rowspan/colspan lives in `cells`/HTML."""
        grid = [["" for _ in range(self.n_cols)] for _ in range(self.n_rows)]
        for c in self.cells:
            if 0 <= c.row < self.n_rows and 0 <= c.col < self.n_cols:
                grid[c.row][c.col] = (c.text or "").replace("|", "\\|").replace("\n", "<br>")
        if not grid:
            return ""
        lines = ["| " + " | ".join(grid[0]) + " |",
                 "| " + " | ".join("---" for _ in range(self.n_cols)) + " |"]
        for row in grid[1:]:
            lines.append("| " + " | ".join(row) + " |")
        return "\n".join(lines)

    def html(self) -> str:
        out = ["<table>"]
        for ri in range(self.n_rows):
            out.append("<tr>")
            for ci in range(self.n_cols):
                cell = next((c for c in self.cells if c.row == ri and c.col == ci), None)
                if cell is None:
                    # covered by a span that starts elsewhere
                    continue
                attrs = ""
                if cell.rowspan > 1:
                    attrs += ' rowspan="%d"' % cell.rowspan
                if cell.colspan > 1:
                    attrs += ' colspan="%d"' % cell.colspan
                tag = "th" if cell.header else "td"
                text = (cell.text or "").replace("&", "&amp;").replace("<", "&lt;")
                out.append("<%s%s>%s</%s>" % (tag, attrs, text, tag))
            out.append("</tr>")
        out.append("</table>")
        return "\n".join(out)

    def csv(self) -> str:
        import csv
        import io
        buf = io.StringIO()
        w = csv.writer(buf)
        grid = [["" for _ in range(self.n_cols)] for _ in range(self.n_rows)]
        for c in self.cells:
            if 0 <= c.row < self.n_rows and 0 <= c.col < self.n_cols:
                grid[c.row][c.col] = c.text
        for row in grid:
            w.writerow(row)
        return buf.getvalue()


@dataclass
class Figure:
    id: str
    page: int
    bbox: Tuple[float, float, float, float]
    caption: str = ""
    caption_block: str = ""
    image_path: str = ""
    kind: str = "raster"
    order: int = 0

    def to_dict(self) -> Dict[str, Any]:
        d = {"id": self.id, "page": self.page, "bbox": bbox_list(self.bbox), "kind": self.kind}
        if self.caption:
            d["caption"] = self.caption
        if self.caption_block:
            d["caption_block"] = self.caption_block
        if self.image_path:
            d["image_path"] = self.image_path
        return d


@dataclass
class Formula:
    id: str
    page: int
    bbox: Tuple[float, float, float, float]
    text: str
    latex: str = ""
    number: str = ""
    block: str = ""
    confidence: float = 1.0
    order: int = 0

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "id": self.id, "page": self.page, "bbox": bbox_list(self.bbox),
            "text": self.text, "text_linear": self.text,
            "latex": self.latex, "latex_guess": self.latex,
            "confidence": r(self.confidence),
        }
        if self.number:
            d["number"] = self.number
        if self.block:
            d["block"] = self.block
        return d


@dataclass
class Section:
    id: str
    title: str
    level: int
    number: str = ""
    page_start: int = 1
    page_end: int = 1
    block_id: str = ""
    parent_id: str = ""
    path: str = ""
    children: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "id": self.id, "title": self.title, "level": self.level,
            "page_start": self.page_start, "page_end": self.page_end,
            "block_id": self.block_id, "path": self.path,
        }
        if self.number:
            d["number"] = self.number
        if self.parent_id:
            d["parent_id"] = self.parent_id
        if self.children:
            d["children"] = self.children
        return d


@dataclass
class Issue:
    code: str
    message: str
    severity: str = "warning"      # info|warning|error
    page: Optional[int] = None
    bbox: Optional[Tuple[float, float, float, float]] = None
    block_id: str = ""
    detail: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = {"code": self.code, "severity": self.severity, "message": self.message}
        if self.page is not None:
            d["page"] = self.page
        if self.bbox:
            d["bbox"] = bbox_list(self.bbox)
        if self.block_id:
            d["block_id"] = self.block_id
        if self.detail:
            d["detail"] = self.detail
        return d


@dataclass
class PageInfo:
    number: int
    width: float
    height: float
    rotation: int = 0
    n_chars: int = 0
    n_lines: int = 0
    n_columns: int = 1
    columns: List[Tuple[float, float]] = field(default_factory=list)
    is_scanned: bool = False
    ocr_used: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "number": self.number,
            "width": r(self.width),
            "height": r(self.height),
            "rotation": self.rotation,
            "n_chars": self.n_chars,
            "n_lines": self.n_lines,
            "n_columns": self.n_columns,
            "columns": [[r(a), r(b)] for a, b in self.columns],
            "is_scanned": self.is_scanned,
            "ocr_used": self.ocr_used,
        }


@dataclass
class Document:
    source: str
    sha256: str
    page_count: int
    metadata: Dict[str, Any]
    pages: List[PageInfo] = field(default_factory=list)
    blocks: List[Block] = field(default_factory=list)
    tables: List[Table] = field(default_factory=list)
    figures: List[Figure] = field(default_factory=list)
    formulas: List[Formula] = field(default_factory=list)
    sections: List[Section] = field(default_factory=list)
    references: List[Dict[str, Any]] = field(default_factory=list)
    issues: List[Issue] = field(default_factory=list)
    furniture: List[Dict[str, Any]] = field(default_factory=list)
    backend: str = ""
    timing: Dict[str, float] = field(default_factory=dict)

    def block_by_id(self, bid: str) -> Optional[Block]:
        return next((b for b in self.blocks if b.id == bid), None)

    def to_dict(self, include_lines: bool = False) -> Dict[str, Any]:
        d = {
            "source": self.source,
            "sha256": self.sha256,
            "backend": self.backend,
            "page_count": self.page_count,
            "metadata": self.metadata,
            "pages": [p.to_dict() for p in self.pages],
            "blocks": [b.to_dict() for b in self.blocks],
            "tables": [t.to_dict() for t in self.tables],
            "figures": [f.to_dict() for f in self.figures],
            "formulas": [f.to_dict() for f in self.formulas],
            "sections": [s.to_dict() for s in self.sections],
            "references": self.references,
            "uncertainty": [i.to_dict() for i in self.issues],
            "page_furniture": self.furniture,
            "timing": {k: r(v, 3) for k, v in self.timing.items()},
        }
        return d

    def markdown(self) -> str:
        out: List[str] = []
        for b in self.blocks:
            if b.type in ("heading", "title"):
                out.append("%s %s" % ("#" * min(6, max(1, b.level + 1)), b.text))
            elif b.type == "caption":
                out.append("*%s*" % b.text)
            elif b.type == "reference":
                out.append("- " + b.text)
            else:
                out.append(b.text)
            out.append("")
        return "\n".join(out).strip() + "\n"

    def save(self, path: str, include_lines: bool = False) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(include_lines=include_lines), fh, ensure_ascii=False, indent=2)


def dump(obj: Any) -> Any:
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    if isinstance(obj, list):
        return [dump(x) for x in obj]
    return obj
