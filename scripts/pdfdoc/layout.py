"""Layout analysis: page furniture, column detection, paragraph grouping and
reading-order reconstruction.

The reading order is reconstructed from geometry, never from the order in which
a PDF content stream happens to store its text. That is the central failure of
naive extraction on two-column papers: the stream interleaves the columns
line by line.
"""
from __future__ import annotations

import math
import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .model import Block, Document, Issue, Line, PageInfo

BBox = Tuple[float, float, float, float]

_ROMAN = re.compile(r"^[ivxlcdm]+$", re.I)
_PAGE_NO = re.compile(r"^(?:page\s*)?[-–—]?\s*\d{1,4}\s*[-–—]?$", re.I)
_NUMBERED_HEADING = re.compile(
    r"^(?P<num>(?:\d{1,2}(?:\.\d{1,2}){0,3})|(?:[IVXLC]{1,6}))[.)]?\s+(?P<title>\S.{0,110})$"
)
_KNOWN_HEADINGS = {
    "abstract", "introduction", "background", "related work", "methods", "method",
    "materials and methods", "methodology", "results", "results and discussion",
    "discussion", "conclusions", "conclusion", "references", "bibliography",
    "acknowledgements", "acknowledgments", "appendix", "supplementary material",
    "supplementary information", "keywords", "摘要", "引言", "前言", "方法", "材料与方法",
    "结果", "讨论", "结论", "参考文献", "致谢", "附录",
}
_BULLET = re.compile(r"^\s*(?:[•●▪◦‣∙·]|[-–—](?=\s)|\(?\d{1,2}[.)](?=\s)|\(?[a-zA-Z][.)](?=\s))")
_CAPTION_LINE = re.compile(
    r"^\s*(?:(?:fig(?:ure)?|scheme|chart|table|extended\s+data\s+fig(?:ure)?)"
    r"[\s.]*\s*(?:[A-Z]{0,2}\d{1,3}[a-z]?|[IVX]{1,5})|图\s*\d|表\s*\d)", re.I)
_TERMINAL = (".", "。", "!", "?", "！", "？", ":", "：")
_AFFIL = re.compile(r"\b(University|Universit\u00e4t|Institute|Department|College|Laboratory|"
                    r"Hospital|School|Academy|Center|Centre)\b|大学|学院|研究所|实验室", re.I)
_PAGE_RANGE = re.compile(r"^\d{1,5}\s*[-\u2013\u2014]\s*\d{1,5}\s*[.,;]?$")


def _median(vals: Sequence[float], default: float = 10.0) -> float:
    if not vals:
        return default
    s = sorted(vals)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def _pct(vals: Sequence[float], p: float, default: float = 0.0) -> float:
    if not vals:
        return default
    s = sorted(vals)
    i = min(len(s) - 1, max(0, int(round(p * (len(s) - 1)))))
    return s[i]


def _norm_furniture(text: str) -> str:
    t = re.sub(r"\d+", "#", text.lower())
    t = re.sub(r"\s+", " ", t).strip()
    return t


def norm_token(text: str) -> str:
    t = text.lower()
    t = re.sub(r"[\s\u00a0]+", "", t)
    t = re.sub(r"[^\w\u4e00-\u9fff]+", "", t)
    return t


def detect_furniture(doc: Document, lines_by_page: Dict[int, List[Line]]) -> Tuple[Dict[int, List[Line]], List[Dict]]:
    """Remove running headers, footers and page numbers.

    A margin line is furniture only when the same normalised string recurs on
    several pages; a one-off line in the margin is kept and flagged instead.
    """
    pages = sorted(lines_by_page)
    n_pages = max(1, len(pages))
    votes: Dict[str, set] = {}
    candidates: Dict[Tuple[int, int, int], Tuple[Line, str]] = {}
    for pno in pages:
        page = next((p for p in doc.pages if p.number == pno), None)
        if page is None:
            continue
        h = page.height
        for line in lines_by_page[pno]:
            in_margin = line.y1 <= h * 0.085 or line.y0 >= h * 0.915
            if not in_margin:
                continue
            if line.width > page.width * 0.92:
                continue
            key = _norm_furniture(line.text)
            if not key:
                continue
            votes.setdefault(key, set()).add(pno)
            candidates[(pno, line.block_no, line.line_no)] = (line, key)
    furniture_keys = {
        k for k, ps in votes.items()
        if len(ps) >= max(2, int(math.ceil(0.35 * n_pages))) and len(k) <= 120
    }
    kept: Dict[int, List[Line]] = {}
    furniture: List[Dict] = []
    for pno in pages:
        kept[pno] = []
        for line in lines_by_page[pno]:
            rec = candidates.get((pno, line.block_no, line.line_no))
            if rec and rec[1] in furniture_keys:
                furniture.append({"page": pno, "bbox": [round(v, 2) for v in line.bbox],
                                  "text": line.text, "kind": "header" if line.y1 < 200 else "footer"})
            else:
                kept[pno].append(line)
    return kept, furniture


def _page_area(lines: Sequence[Line], width: float) -> Tuple[float, float]:
    xs0 = [l.x0 for l in lines if l.width > 2]
    xs1 = [l.x1 for l in lines if l.width > 2]
    if not xs0:
        return 0.06 * width, 0.94 * width
    lo = _pct(xs0, 0.02)
    hi = _pct(xs1, 0.98)
    if hi - lo < 0.4 * width:
        lo, hi = 0.06 * width, 0.94 * width
    return max(0.0, lo), min(width, hi)


def _ocr_bands(lines: Sequence[Line], area_lo: float, area_hi: float,
               area_w: float) -> List[Tuple[float, float]]:
    """Columns from the clustering of left edges, for OCR pages.

    OCR boxes are often narrower than the column, so the width-based gutter vote
    used for born-digital pages over-segments them. Left edges still align.
    """
    xs = sorted((l.x0, l.x1) for l in lines)
    if not xs:
        return []
    tol = max(8.0, 0.025 * area_w)
    groups: List[List[Tuple[float, float]]] = [[xs[0]]]
    for x in xs[1:]:
        if x[0] - groups[-1][-1][0] <= tol:
            groups[-1].append(x)
        else:
            groups.append([x])
    cands = []
    for g in groups:
        if len(g) < 3:
            continue
        s = _median([v[0] for v in g])
        if s >= area_hi - 0.08 * area_w:
            continue
        cands.append((s, max((v[1] for v in g if v[1] - v[0] < 0.6 * area_w), default=s), len(g)))
    starts: List[Tuple[float, float]] = []
    for s, e, n in sorted(cands):
        if any(s0 < s < e0 - 5 for s0, e0 in starts):
            continue  # starts inside an already accepted column, not a margin
        starts.append((s, e))
    if len(starts) < 2:
        return []
    bands: List[Tuple[float, float]] = []
    for i, (s, e) in enumerate(starts):
        lo = max(area_lo, s - 2)
        hi = area_hi if i == len(starts) - 1 else max(lo + 10, starts[i + 1][0] - max(8.0, 0.02 * area_w))
        if hi - lo >= 0.12 * area_w:
            bands.append((lo, hi))
    if len(bands) < 2:
        return []
    return bands


def detect_columns(lines: Sequence[Line], page_width: float) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]]]:
    """Return (column bands, gutter bands) for one page.

    A gutter is a vertical strip crossed by almost no narrow line. Counting
    crossings, instead of requiring completely empty coverage, tolerates the one
    centred author line or short heading that legitimately sits across the
    middle of a two-column page.
    """
    area_lo, area_hi = _page_area(lines, page_width)
    area_w = max(1.0, area_hi - area_lo)
    med_size = _median([l.size for l in lines if l.width > 5 and l.size > 0], 10.0)
    ocr_lines = [l for l in lines if getattr(l, "source", "") == "ocr" and l.width > 8]
    if len(ocr_lines) >= 6 and len(ocr_lines) >= 0.5 * max(1, len(lines)):
        bands = _ocr_bands(ocr_lines, area_lo, area_hi, area_w)
        if bands:
            return bands, [(bands[i][1], bands[i + 1][0]) for i in range(len(bands) - 1)]
    narrow = [l for l in lines if l.width > 8 and l.width < 0.62 * area_w
              and l.size <= med_size * 1.28]
    if len(narrow) < 6:
        return [(area_lo, area_hi)], []
    n = len(narrow)
    tol = max(1.6, 0.09 * n)
    step = 2.0
    cands: List[Tuple[float, float, float, int, int, int]] = []
    x = area_lo + 0.16 * area_w
    while x <= area_hi - 0.16 * area_w:
        a, b = x - 6.0, x + 6.0
        crossing = sum(1 for l in narrow if l.x0 < a - 1 and l.x1 > b + 1)
        inside = sum(1 for l in narrow if not (l.x1 <= a or l.x0 >= b))
        left = sum(1 for l in narrow if l.x1 <= a + 1)
        right = sum(1 for l in narrow if l.x0 >= b - 1)
        if left >= 3 and right >= 3:
            score = crossing + 0.05 * inside
            if score <= tol:
                cands.append((score, x, a, b, left, right))
        x += step
    if not cands:
        return [(area_lo, area_hi)], []
    # keep local minima, then merge minima that are closer than 18 pt
    cands.sort(key=lambda c: c[0])
    chosen: List[Tuple[float, float]] = []
    for score, xc, a, b, left, right in cands:
        if any(abs(xc - (g0 + g1) / 2) < 18 for g0, g1 in chosen):
            continue
        if chosen and abs(xc - (chosen[-1][0] + chosen[-1][1]) / 2) < 0.13 * area_w:
            continue
        chosen.append((a, b))
    chosen.sort()
    # a ragged column edge can produce two minima a few points apart; the strip
    # between them holds no text, so fuse them into one gutter
    fused: List[Tuple[float, float]] = []
    for g in chosen:
        if fused and g[0] - fused[-1][1] < max(10.0, 0.045 * area_w):
            fused[-1] = (fused[-1][0], max(fused[-1][1], g[1]))
        else:
            fused.append(g)
    chosen = fused
    # validate bands
    bands: List[Tuple[float, float]] = []
    cursor = area_lo
    for g0, g1 in chosen:
        if g0 - cursor > 0.13 * area_w:
            if sum(1 for l in narrow if l.x0 >= cursor - 2 and l.x1 <= g0 + 2) >= 3:
                bands.append((cursor, g0))
        cursor = max(cursor, g1)
    if area_hi - cursor > 0.13 * area_w:
        if sum(1 for l in narrow if l.x0 >= cursor - 2) >= 3:
            bands.append((cursor, area_hi))
    if len(bands) < 2:
        return [(area_lo, area_hi)], []
    return bands, chosen


def _crosses_gutter(line: Line, gutters: Sequence[Tuple[float, float]]) -> bool:
    for g0, g1 in gutters:
        if line.x0 < g0 - 1.0 and line.x1 > g1 + 1.0:
            return True
    return False


def _is_spanning(line: Line, area_w: float, gutters: Sequence[Tuple[float, float]]) -> bool:
    if line.width > 0.72 * area_w:
        return True
    # crossing alone is not enough: a ragged column edge may graze the gutter
    return line.width > 0.42 * area_w and _crosses_gutter(line, gutters)


def _is_heading_line(line: Line, body_size: float) -> bool:
    text = line.text.strip()
    if not text or len(text) > 140:
        return False
    if text.endswith((".", ",", ";", ":", "。", "，", "；")):
        return False
    m = _NUMBERED_HEADING.match(text)
    if m and len(m.group("title")) <= 110:
        return True
    if text.lower().rstrip(":").strip() in _KNOWN_HEADINGS:
        return True
    if getattr(line, "source", "") == "ocr":
        # OCR box height is not a font size; only explicit markers are trusted
        return False
    if line.size >= body_size * 1.12 and len(text) <= 90:
        return True
    if line.bold and len(text) <= 80 and not text.endswith((".", "。")):
        return True
    return False


def _is_cjk(ch: str) -> bool:
    return bool(ch) and "\u4e00" <= ch <= "\u9fff"


def _join_line_text(prev: str, nxt: str) -> Tuple[str, bool]:
    """Join two physical lines; returns (text, dehyphenated)."""
    if not prev:
        return nxt, False
    if prev.endswith("-") and len(prev) > 1 and prev[-2].isalpha() and nxt[:1].islower():
        return prev[:-1] + nxt, True
    if _is_cjk(prev[-1]) and _is_cjk(nxt[0]):
        return prev + nxt, False
    return prev + " " + nxt, False


def _new_paragraph(prev: Line, cur: Line, body_size: float, col_lo: float,
                   indent_rule: bool = True) -> bool:
    gap = cur.baseline - prev.baseline
    h = max(prev.size, cur.size, body_size)
    if gap <= 0:
        gap = cur.y0 - prev.y1
    if gap > 1.55 * h:
        return True
    if abs(prev.size - cur.size) > max(0.9, 0.10 * body_size):
        return True
    if _AFFIL.search(cur.text) and not _AFFIL.search(prev.text):
        return True
    if "@" in cur.text and "@" not in prev.text:
        return True
    if prev.text.endswith(("-", "\u2010")):
        return False
    if indent_rule and cur.x0 - col_lo > 0.9 * body_size and not _BULLET.match(prev.text):
        return True
    if prev.text.rstrip().endswith((".", "。", "!", "?", "！", "？", ":", "：")):
        if gap > 1.45 * h and (cur.text[:1].isupper() or cur.text[:1].isdigit()):
            return True
    return False


_MATH_CHARS = set("=+-−×÷±∓≤≥≈≠<>∑∏∫√∂∇∞→←↔∈∉⊂⊃∪∩αβγδεζηθικλμνξοπρστυφχψωΓΔΘΛΞΠΣΦΨΩ")
_EQ_NUMBER = re.compile(r"^(?:\(|（)\s*\d{1,3}(?:\.\d{1,3})*\s*(?:\)|）)$")


def _mathish(line: Line) -> bool:
    t = line.text.strip()
    if len(t) > 140 or len(t) < 3:
        return False
    chars = [c for c in t if not c.isspace()]
    if not chars:
        return False
    ratio = sum(1 for c in chars if c in _MATH_CHARS) / len(chars)
    has_op = any(c in "=+-−×÷±≤≥≈≠<>∑∏∫√∂" for c in t)
    return ratio > 0.28 and has_op


def _group_column(lines: List[Line], col_lo: float, body_size: float, page: int, start_index: int,
                  col_idx: int, indent_rule: bool = True) -> List[Block]:
    lines = sorted(lines, key=lambda l: (round(l.baseline, 1), l.x0))
    maxw = max([l.width for l in lines] or [1.0])
    blocks: List[Block] = []
    cur: List[Line] = []
    idx = start_index

    def make_block(part: List[Line], kind: str = "paragraph", meta: Optional[Dict] = None) -> Block:
        text = part[0].text
        dehyph = 0
        for j, line in enumerate(part[1:], start=1):
            text, dh = _join_line_text(text, line.text)
            dehyph += int(dh)
        bbox = (min(l.x0 for l in part), min(l.y0 for l in part),
                max(l.x1 for l in part), max(l.y1 for l in part))
        m = {"dehyphenated": dehyph, "n_lines": len(part),
             "font_size": round(_median([l.size for l in part]), 2)}
        if meta:
            m.update(meta)
        return Block(id="p%d-b%04d" % (page, idx), page=page, bbox=bbox, type=kind,
                     text=text.strip(), lines=list(part), column=col_idx, meta=m)

    def flush() -> None:
        nonlocal cur, idx
        if not cur:
            return
        blocks.append(make_block(cur))
        idx += 1
        cur = []

    for line in lines:
        if _EQ_NUMBER.match(line.text.strip()) and blocks and blocks[-1].meta.get("math_candidate"):
            prevb = blocks[-1]
            prevb.lines.append(line)
            prevb.text = prevb.text.rstrip() + " " + line.text.strip()
            prevb.bbox = (min(prevb.bbox[0], line.x0), min(prevb.bbox[1], line.y0),
                          max(prevb.bbox[2], line.x1), max(prevb.bbox[3], line.y1))
            continue
        if _mathish(line):
            flush()
            blocks.append(make_block([line], meta={"math_candidate": True}))
            idx += 1
            continue
        if not cur:
            cur = [line]
            continue
        prev = cur[-1]
        heading_prev = _is_heading_line(prev, body_size)
        heading_cur = _is_heading_line(line, body_size)
        if heading_cur and not heading_prev:
            flush()
            cur = [line]
            continue
        if heading_prev and not heading_cur:
            flush()
            cur = [line]
            continue
        if heading_prev and heading_cur:
            title_like = prev.size >= body_size * 1.25
            if title_like and not _NUMBERED_HEADING.match(prev.text.strip()):
                cur.append(line)
                continue
            flush()
            cur = [line]
            continue
        if _new_paragraph(prev, line, body_size, col_lo, indent_rule):
            flush()
            cur = [line]
            continue
        # a bibliographic tail (doi:, page range) sits directly under a full line
        short_tail = (
            line.width < 0.55 * maxw and prev.width > 0.8 * maxw
            and abs(line.x0 - prev.x0) < 2.5
            and (line.baseline - prev.baseline) <= 1.3 * max(prev.size, body_size)
            and (line.text[:1].islower() or _PAGE_RANGE.match(line.text.strip()))
        )
        if short_tail:
            cur.append(line)
            continue
        cur.append(line)
    flush()
    return blocks


def build_page_blocks(lines: List[Line], page: PageInfo, start_index: int,
                      exclude: Sequence[BBox] = ()) -> Tuple[List[Block], List[Tuple[float, float]], List[Tuple[float, float]]]:
    """Build paragraph blocks for a page and return them with column bands."""
    body = [l for l in lines if l.width > 1 and l.text.strip()]
    if exclude:
        def inside(l: Line) -> bool:
            if _CAPTION_LINE.match(l.text.strip()):
                return False
            cx, cy = l.cx, l.cy
            return any(x0 - 1 <= cx <= x1 + 1 and y0 - 1 <= cy <= y1 + 1 for x0, y0, x1, y1 in exclude)
        body = [l for l in body if not inside(l)]
    if not body:
        return [], [(0.06 * page.width, 0.94 * page.width)], []
    body_size = _median([l.size for l in body if l.size > 0], 10.0)
    bands, gutters = detect_columns(body, page.width)
    area_lo, area_hi = bands[0][0], bands[-1][1]
    area_w = max(1.0, area_hi - area_lo)
    if len(bands) <= 1:
        spanning, normal = [], list(body)
    else:
        spanning = [l for l in body if _is_spanning(l, area_w, gutters)]
        normal = [l for l in body if not _is_spanning(l, area_w, gutters)]

    blocks: List[Block] = []
    idx = start_index
    # spanning lines: group with the same paragraph rules, but without the
    # first-line-indent rule (centred lines are not indented paragraphs)
    span_sorted = sorted(spanning, key=lambda l: (round(l.baseline, 1), l.x0))
    span_blocks = _group_column(span_sorted, area_lo, body_size, page.number, idx, -1,
                                indent_rule=False)
    for b in span_blocks:
        b.meta["spanning"] = True
    blocks.extend(span_blocks)
    idx = start_index + len(blocks)

    # column-local lines
    per_col: List[List[Line]] = [[] for _ in bands]
    for line in normal:
        best, best_dist = 0, 1e18
        for i, (b0, b1) in enumerate(bands):
            if b0 - 2 <= line.cx <= b1 + 2:
                best, best_dist = i, 0
                break
            d = min(abs(line.cx - b0), abs(line.cx - b1))
            if d < best_dist:
                best, best_dist = i, d
        per_col[best].append(line)
    for i, (b0, b1) in enumerate(bands):
        if per_col[i]:
            left = min(l.x0 for l in per_col[i])
        else:
            left = b0
        blocks.extend(_group_column(per_col[i], left, body_size, page.number, idx, i))
        idx = start_index + len(blocks)

    blocks = _merge_short_tails(blocks)
    page.n_columns = len(bands)
    page.columns = bands
    return blocks, bands, gutters


def _merge_short_tails(blocks: List[Block]) -> List[Block]:
    """Attach a short last line that fell below the spanning-width threshold to
    the full-width paragraph above it.

    A justified paragraph whose final line is short is geometrically
    indistinguishable from a one-line column block unless we use the fact that
    it continues the sentence of the block above, at the same left edge.
    """
    spans = [b for b in blocks if b.meta.get("spanning")]
    drop = set()
    for n in sorted(blocks, key=lambda b: b.bbox[1]):
        if n.meta.get("spanning") or n.id in drop:
            continue
        for s in spans:
            if s.id in drop:
                continue
            gap = n.bbox[1] - s.bbox[3]
            if gap < -2 or gap > 1.7 * max(float(s.meta.get("font_size", 10)), 8.0):
                continue
            if abs(s.bbox[0] - n.bbox[0]) > 6:
                continue
            if s.text.rstrip().endswith(_TERMINAL):
                if not (s.text.rstrip().endswith((":", "：")) and n.text.lstrip()[:1].islower()):
                    continue
            first = n.text.lstrip()[:1]
            if first and (first.islower() or first in "（(“‘" or _is_cjk(first)):
                s.text, _ = _join_line_text(s.text, n.text)
                s.lines.extend(n.lines)
                s.bbox = (min(s.bbox[0], n.bbox[0]), min(s.bbox[1], n.bbox[1]),
                          max(s.bbox[2], n.bbox[2]), max(s.bbox[3], n.bbox[3]))
                s.meta["n_lines"] = len(s.lines)
                s.meta["merged_tail"] = s.meta.get("merged_tail", 0) + 1
                drop.add(n.id)
                break
    return [b for b in blocks if b.id not in drop]


def reading_order(blocks: List[Block], bands: Sequence[Tuple[float, float]],
                  gutters: Sequence[Tuple[float, float]], page_width: float) -> List[Block]:
    """Sort blocks of one page: spanning elements delimit bands, each band is
    read column by column, top to bottom."""
    if not blocks:
        return []
    area_lo, area_hi = (bands[0][0], bands[-1][1]) if bands else (0.0, page_width)
    area_w = max(1.0, area_hi - area_lo)

    def is_span(b: Block) -> bool:
        w = b.bbox[2] - b.bbox[0]
        if w > 0.72 * area_w:
            return True
        for g0, g1 in gutters:
            if b.bbox[0] < g0 - 1 and b.bbox[2] > g1 + 1:
                return True
        return False

    spans = [b for b in blocks if is_span(b)]
    normal = [b for b in blocks if not is_span(b)]
    spans.sort(key=lambda b: (b.bbox[1], b.bbox[0]))
    ordered: List[Block] = []
    cursor = -1e9
    for sp in spans:
        sy0, sy1 = sp.bbox[1], sp.bbox[3]
        if sy0 < cursor - 2:
            # overlapping spanning blocks: keep vertical order, do not rewind
            sy0 = max(sy0, cursor - 2)
        band = [b for b in normal if cursor <= (b.bbox[1] + b.bbox[3]) / 2 <= sy0]
        band.sort(key=lambda b: (_col_index(b, bands), round(b.bbox[1], 1), b.bbox[0]))
        ordered.extend(band)
        ordered.append(sp)
        cursor = max(cursor, sy1)
    rest = [b for b in normal if (b.bbox[1] + b.bbox[3]) / 2 > cursor]
    rest.sort(key=lambda b: (_col_index(b, bands), round(b.bbox[1], 1), b.bbox[0]))
    ordered.extend(rest)
    for i, b in enumerate(ordered):
        b.order = i
    return ordered


def _col_index(b: Block, bands: Sequence[Tuple[float, float]]) -> int:
    if b.column >= 0 and b.column < len(bands):
        return b.column
    cx = (b.bbox[0] + b.bbox[2]) / 2
    for i, (b0, b1) in enumerate(bands):
        if b0 <= cx <= b1:
            return i
    return len(bands)


def link_continuations(doc: Document) -> None:
    """Link a paragraph that runs off the bottom of a page to the block that
    continues it at the top of the next page. The text is joined in `flow_text`
    but the two blocks keep their own page and bbox."""
    paras = [b for b in doc.blocks if b.type in ("paragraph", "abstract")]
    by_page: Dict[int, List[Block]] = {}
    for b in paras:
        by_page.setdefault(b.page, []).append(b)
    groups = 0
    for b in doc.blocks:
        if b.type not in ("paragraph", "abstract") or b.continued_to:
            continue
        if b.text.rstrip().endswith((".", "。", "!", "?", "！", "？", ":", "：")):
            continue
        page_blocks = sorted(by_page.get(b.page, []), key=lambda x: x.order)
        if not page_blocks or page_blocks[-1].id != b.id:
            continue
        nxt_page = sorted(by_page.get(b.page + 1, []), key=lambda x: x.order)
        if not nxt_page:
            continue
        nxt = nxt_page[0]
        if nxt.continued_from:
            continue
        first = nxt.text.lstrip()[:1]
        if not (first.islower() or first in "（(“‘" or _is_cjk(first)):
            continue
        b.continued_to = nxt.id
        nxt.continued_from = b.id
        b.meta["flow_text"] = b.text.rstrip() + (" " if not _is_cjk(b.text.rstrip()[-1:]) else "") + nxt.text.lstrip()
        nxt.meta["flow_text"] = b.meta["flow_text"]
        groups += 1
    if groups:
        doc.issues.append(Issue("cross_page_paragraphs",
                                "%d paragraph(s) continue across a page break; both halves are linked." % groups,
                                "info"))
