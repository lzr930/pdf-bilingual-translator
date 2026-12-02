"""Section hierarchy and reference-list parsing."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from .model import Block, Document, Issue, Section

_REF_NUM = re.compile(r"^\s*\[(\d{1,4})\]\s*(.+)$", re.S)
_REF_DOT = re.compile(r"^\s*(\d{1,4})[.)]\s+(.+)$", re.S)
_YEAR = re.compile(r"\b(18|19|20)\d{2}[a-z]?\b")
_DOI = re.compile(r"\b10\.\d{4,9}/[-._;()/:A-Za-z0-9]+\b")
_ARXIV = re.compile(r"\barXiv\s*:\s*(\d{4}\.\d{4,5})(?:v\d+)?\b", re.I)
_URL = re.compile(r"https?://[^\s,;]+")


def build_sections(doc: Document) -> None:
    heads = [b for b in doc.blocks if b.type == "heading"]
    heads.sort(key=lambda b: b.order)
    if not heads:
        doc.issues.append(Issue("no_sections", "No section headings were detected; the document is a single flow.", "warning"))
        return
    stack: List[Section] = []
    sections: List[Section] = []
    for i, b in enumerate(heads):
        level = max(1, b.level)
        while stack and stack[-1].level >= level:
            stack.pop()
        parent = stack[-1] if stack else None
        sid = "sec%02d" % (len(sections) + 1)
        if b.number:
            path = b.number
        elif parent is not None:
            path = parent.path + "." + str(sum(1 for s in sections if s.parent_id == parent.id) + 1)
        else:
            path = str(len([s for s in sections if not s.parent_id]) + 1)
        sec = Section(id=sid, title=b.text.strip(), level=level, number=b.number,
                      page_start=b.page, page_end=b.page, block_id=b.id,
                      parent_id=parent.id if parent else "", path=path)
        sections.append(sec)
        if parent:
            parent.children.append(sid)
        stack.append(sec)
        b.section_id = sid
        b.meta["section_path"] = path

    # assign following non-heading blocks to the most recent heading
    current = None
    for b in sorted(doc.blocks, key=lambda x: x.order):
        if b.type == "heading":
            current = b.section_id
            continue
        if current:
            b.section_id = current
    # page ranges
    for sec in sections:
        later = [s for s in sections if s.page_start >= sec.page_start and s.id != sec.id and s.level <= sec.level]
        sec.page_end = (min(s.page_start for s in later) if later else
                        max([b.page for b in doc.blocks] or [sec.page_start]))
        if sec.page_end < sec.page_start:
            sec.page_end = sec.page_start
    doc.sections = sections


def parse_references(doc: Document) -> None:
    refs: List[Dict[str, Any]] = []
    current = None
    for b in sorted(doc.blocks, key=lambda x: x.order):
        if b.type != "reference":
            continue
        m = _REF_NUM.match(b.text) or _REF_DOT.match(b.text)
        if m:
            if current:
                refs.append(current)
            index, body = m.group(1), m.group(2).strip()
            current = {"index": index, "text": body, "page": b.page, "bbox": b.bbox,
                       "block_id": b.id, "continued": []}
        elif current is not None:
            # a wrapped reference line
            current["text"] = current["text"].rstrip() + " " + b.text.strip()
            current["continued"].append(b.id)
        else:
            current = {"index": "", "text": b.text.strip(), "page": b.page, "bbox": b.bbox,
                       "block_id": b.id, "continued": []}
    if current:
        refs.append(current)
    for r in refs:
        text = r["text"]
        r["year"] = (_YEAR.search(text).group(0) if _YEAR.search(text) else "")
        r["doi"] = (_DOI.search(text).group(0) if _DOI.search(text) else "")
        r["arxiv"] = (_ARXIV.search(text).group(1) if _ARXIV.search(text) else "")
        r["url"] = (_URL.search(text).group(0).rstrip(".") if _URL.search(text) else "")
        # authors: text before the first period, capped; do not guess when absent
        head = text.split(". ")[0]
        r["authors_guess"] = head[:200] if head and len(head) < 200 else ""
        r["parse_confidence"] = 0.85 if r["index"] else 0.6
        if not r["year"]:
            r["parse_confidence"] -= 0.2
        r["parse_confidence"] = round(max(0.2, r["parse_confidence"]), 2)
        r["text"] = text.strip()
        r["bbox"] = [round(float(v), 2) for v in r["bbox"]]
    doc.references = refs
    if refs and all(not r["year"] for r in refs):
        doc.issues.append(Issue("reference_fields_incomplete",
                                "Reference list found but no publication years could be parsed.", "warning"))
