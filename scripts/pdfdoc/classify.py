"""Block classification: title, authors, abstract, headings, captions,
footnotes, references. Everything is inferred from geometry, font and wording;
nothing is invented when the evidence is missing.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from .layout import _KNOWN_HEADINGS, _NUMBERED_HEADING, _median, _norm_furniture
from .model import Block, Document, Issue

_CAPTION = re.compile(
    r"^\s*(?:(?:fig(?:ure)?|scheme|chart|table|extended\s+data\s+fig(?:ure)?)"
    r"[\s.]*\s*(?:[A-Z]{0,2}\d{1,3}[a-z]?|[IVX]{1,5})(?:\s*[.:：|]|\s*$)|图\s*\d|表\s*\d)",
    re.I,
)
_KEYWORDS = re.compile(r"^\s*(?:key\s*words?|keywords|关键词)\s*[:：]", re.I)
_ABSTRACT_START = re.compile(r"^\s*(?:abstract|summary|摘要)\s*(?:[—\-–:：.]|\s)", re.I)
_REF_HEADING = re.compile(r"^\s*(?:\d+\.?\s*)?(references|bibliography|literature cited|参考文献)\s*$", re.I)
_FOOTNOTE_START = re.compile(r"^\s*(?:[\*\u2020\u2021\u00a7\u00b6#]|\d{1,2}\s)")


def body_font_size(doc: Document) -> float:
    vals: List[float] = []
    for b in doc.blocks:
        if b.type in ("paragraph", "abstract") and b.text:
            fs = float(b.meta.get("font_size", 10) or 10)
            vals.extend([fs] * min(len(b.text), 400))
    return _median(vals, 10.0)


def _norm_head(text: str) -> str:
    return re.sub(r"^\s*\d+(?:\.\d+)*[.)]?\s*", "", text.strip().lower()).strip(" :：.")


def is_heading_block(b: Block, body_size: float) -> bool:
    text = b.text.strip()
    if not text or len(text) > 160 or "\n" in text:
        return False
    fs = float(b.meta.get("font_size", body_size) or body_size)
    if text.endswith((".", ",", ";", ":", "。", "，", "；")) and not _NUMBERED_HEADING.match(text):
        return False
    if _norm_head(text) in _KNOWN_HEADINGS:
        return True
    if _NUMBERED_HEADING.match(text) and len(text) <= 120:
        # a numbered list item that ends with a full stop is body text
        return not text.endswith((".", "。"))
    if fs >= body_size * 1.12 and len(text) <= 100:
        return True
    if any(l.bold for l in b.lines) and len(text) <= 80 and not text.endswith((".", "。")):
        if fs < body_size * 0.96:  # small bold run-in labels are not headings
            return False
        return True
    return False


def heading_level(b: Block, body_size: float, max_heading_size: float) -> Tuple[int, str]:
    text = b.text.strip()
    m = _NUMBERED_HEADING.match(text)
    if m:
        num = m.group("num")
        if re.match(r"^[IVXLC]+$", num):
            return 1, num
        depth = len(num.split("."))
        return min(6, max(1, depth)), num
    norm = _norm_head(text)
    if norm in ("abstract", "摘要"):
        return 1, ""
    if norm in ("references", "bibliography", "参考文献"):
        return 1, ""
    fs = float(b.meta.get("font_size", body_size) or body_size)
    if text.isupper() and len(text) <= 60:
        return 1, ""
    if fs >= body_size * 1.45:
        return 1, ""
    if fs >= body_size * 1.18:
        return 2, ""
    return 3, ""


def _merge_title(doc: Document) -> None:
    page1 = [b for b in doc.blocks if b.page == 1]
    if not page1:
        return
    first_page = next((p for p in doc.pages if p.number == 1), None)
    if first_page is None:
        return
    top = [b for b in page1 if b.bbox[3] < first_page.height * 0.55 and len(b.text) < 300]
    if not top:
        return
    sizes = [(float(b.meta.get("font_size", 0) or 0), b) for b in top]
    max_fs = max(s for s, _ in sizes)
    body = body_font_size(doc)
    if max_fs < body * 1.12:
        return
    cands = [b for s, b in sizes if s >= max_fs - 0.6]
    cands.sort(key=lambda b: b.bbox[1])
    title = cands[0]
    # absorb the next line(s) of a wrapped title
    changed = True
    while changed:
        changed = False
        followers = [b for b in page1 if b.bbox[1] > title.bbox[3] - 1 and
                     b.bbox[1] - title.bbox[3] < 1.2 * max(8.0, max_fs) and b.id != title.id]
        if followers:
            nxt = min(followers, key=lambda b: b.bbox[1])
            nfs = float(nxt.meta.get("font_size", 0) or 0)
            if nfs >= max_fs * 0.75 and len(nxt.text) < 220 and nxt.bbox[1] < first_page.height * 0.5:
                title.text = title.text.rstrip() + " " + nxt.text.lstrip()
                title.bbox = (min(title.bbox[0], nxt.bbox[0]), min(title.bbox[1], nxt.bbox[1]),
                              max(title.bbox[2], nxt.bbox[2]), max(title.bbox[3], nxt.bbox[3]))
                title.lines.extend(nxt.lines)
                doc.blocks.remove(nxt)
                changed = True
    if len(title.text) >= 4:
        title.type = "title"
        title.level = 0
        title.meta["font_size"] = round(max_fs, 2)
        # authors: next block before the abstract, within a plausible gap
        nxt = [b for b in doc.blocks if b.page == 1 and b.bbox[1] > title.bbox[3] - 1 and b.id != title.id]
        if nxt:
            nxt.sort(key=lambda b: b.bbox[1])
            au = nxt[0]
            if au.bbox[1] - title.bbox[3] < first_page.height * 0.12 and len(au.text) < 400:
                aufs = float(au.meta.get("font_size", body) or body)
                authorish = (("," in au.text or " and " in au.text or "@" in au.text
                              or re.search(r"[\u2020\u2021\*]", au.text))
                             and len(au.text) <= 180
                             and not au.text.rstrip().endswith((".", "\u3002"))
                             and au.text.count(",") <= 5
                             and aufs < max_fs * 0.82
                             and not re.match(r"^(abstract|\u6458\u8981)\b", au.text.strip(), re.I))
                if authorish:
                    au.type = "authors"
                    au.meta["affiliation_like"] = bool(re.search(r"\b(University|Institute|Department|College|Laboratory|大学|学院|研究所)\b", au.text, re.I))


def classify(doc: Document) -> None:
    body = body_font_size(doc)
    for p in doc.pages:
        pass
    _merge_title(doc)
    max_heading = max([float(b.meta.get("font_size", body) or body) for b in doc.blocks] or [body])

    # affiliation lines on the title page
    affil = re.compile(r"\b(University|Institute|Department|College|Laboratory|Hospital|School|"
                       r"Academy|Center|Centre)\b|大学|学院|研究所|实验室", re.I)
    p1 = next((p for p in doc.pages if p.number == 1), None)
    for b in doc.blocks:
        if b.page == 1 and b.type == "paragraph" and p1 and b.bbox[3] < p1.height * 0.62:
            if affil.search(b.text) and len(b.text) < 500:
                b.type = "affiliation"

    # headings
    for b in doc.blocks:
        if b.type in ("title", "authors"):
            continue
        if is_heading_block(b, body):
            lvl, num = heading_level(b, body, max_heading)
            b.type = "heading"
            b.level = lvl
            b.number = num

    # abstract by explicit marker or by heading
    abstract_mode = False
    for b in doc.blocks:
        if b.type == "heading" and _norm_head(b.text) in ("abstract", "summary", "摘要"):
            abstract_mode = True
            b.meta["abstract_heading"] = True
            continue
        if abstract_mode:
            if b.type == "heading":
                abstract_mode = False
            elif b.type == "paragraph":
                b.type = "abstract"
    for b in doc.blocks:
        if b.type == "paragraph" and _ABSTRACT_START.match(b.text) and len(b.text) > 120:
            b.type = "abstract"
            b.meta["abstract_marker"] = True

    # keywords / captions / footnotes / references
    ref_mode = False
    for b in doc.blocks:
        t = b.text.strip()
        if b.type == "heading" and _REF_HEADING.match(t):
            ref_mode = True
            b.meta["reference_heading"] = True
            continue
        if ref_mode:
            if b.type == "heading":
                ref_mode = False
            else:
                b.type = "reference"
                continue
        if b.type in ("paragraph", "abstract") and _KEYWORDS.match(t):
            b.type = "keywords"
            continue
        if b.type == "paragraph" and _CAPTION.match(t) and len(t) < 500:
            b.type = "caption"
            continue
        if b.type == "paragraph":
            p = next((p for p in doc.pages if p.number == b.page), None)
            fs = float(b.meta.get("font_size", body) or body)
            if p and b.bbox[1] > p.height * 0.80 and fs < body * 0.92 and len(t) < 500:
                if _FOOTNOTE_START.match(t) or fs < body * 0.85:
                    b.type = "footnote"
    # drop furniture-like duplicate headings that survived
    for b in doc.blocks:
        if b.type == "heading" and _norm_furniture(b.text) in ("#", "page #"):
            b.type = "other"


def mark_columns(doc: Document) -> None:
    for b in doc.blocks:
        pass


def audit_reading_order(doc: Document) -> None:
    """Flag pages where a block's vertical extent overlaps a spanning block,
    which is where a geometric reading order is least certain."""
    by_page: Dict[int, List[Block]] = {}
    for b in doc.blocks:
        by_page.setdefault(b.page, []).append(b)
    for pno, blocks in by_page.items():
        spans = [b for b in blocks if b.meta.get("spanning")]
        if not spans:
            continue
        for b in blocks:
            if b.meta.get("spanning"):
                continue
            for s in spans:
                if b.bbox[1] < s.bbox[1] - 2 and b.bbox[3] > s.bbox[1] + 2:
                    doc.issues.append(Issue(
                        "reading_order_overlap",
                        "Block %s overlaps spanning block %s vertically; order is inferred from columns." % (b.id, s.id),
                        "info", page=pno, bbox=b.bbox, block_id=b.id))
                    break
