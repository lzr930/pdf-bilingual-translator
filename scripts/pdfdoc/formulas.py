"""Display-formula detection and linearisation.

The parser does not pretend to understand the mathematics. It preserves the
glyph sequence, reconstructs superscript/subscript runs from span geometry, and
offers a clearly-labelled LaTeX *guess* for the symbols it can map. Anything it
cannot represent stays in `text_linear` and lowers the confidence.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from .model import Block, Document, Formula, Issue, Line

MATH_CHARS = set(
    "=+-−×÷±∓≤≥≈≠<>≪≫∼∝∞∑∏∫∬∂∇√∈∉⊂⊃⊆⊇∪∩∧∨→←↔⇒⇔∀∃"
    "αβγδεζηθικλμνξοπρστυφχψωΓΔΘΛΞΠΣΦΨΩ"
)
_SUPERSCRIPTS = {"⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4", "⁵": "5",
                 "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9", "⁺": "+", "⁻": "-", "ⁿ": "n"}
_SUBSCRIPTS = {"₀": "0", "₁": "1", "₂": "2", "₃": "3", "₄": "4", "₅": "5",
               "₆": "6", "₇": "7", "₈": "8", "₉": "9", "₊": "+", "₋": "-"}
_GREEK = {
    "α": r"\alpha", "β": r"\beta", "γ": r"\gamma", "δ": r"\delta", "ε": r"\epsilon",
    "ζ": r"\zeta", "η": r"\eta", "θ": r"\theta", "ι": r"\iota", "κ": r"\kappa",
    "λ": r"\lambda", "μ": r"\mu", "ν": r"\nu", "ξ": r"\xi", "π": r"\pi",
    "ρ": r"\rho", "σ": r"\sigma", "τ": r"\tau", "υ": r"\upsilon", "φ": r"\phi",
    "χ": r"\chi", "ψ": r"\psi", "ω": r"\omega", "Γ": r"\Gamma", "Δ": r"\Delta",
    "Θ": r"\Theta", "Λ": r"\Lambda", "Ξ": r"\Xi", "Π": r"\Pi", "Σ": r"\Sigma",
    "Φ": r"\Phi", "Ψ": r"\Psi", "Ω": r"\Omega",
}
_SYMBOLS = {
    "×": r"\times", "÷": r"\div", "±": r"\pm", "∓": r"\mp", "·": r"\cdot",
    "≤": r"\leq", "≥": r"\geq", "≈": r"\approx", "≠": r"\neq", "∞": r"\infty",
    "∑": r"\sum", "∏": r"\prod", "∫": r"\int", "∂": r"\partial", "∇": r"\nabla",
    "→": r"\to", "←": r"\leftarrow", "↔": r"\leftrightarrow", "∈": r"\in",
    "∉": r"\notin", "⊂": r"\subset", "⊃": r"\supset", "∪": r"\cup", "∩": r"\cap",
    "∼": r"\sim", "∝": r"\propto", "√": r"\surd", "∀": r"\forall", "∃": r"\exists",
    "−": "-", "–": "-", "—": "-",
}
_NUMBER = re.compile(r"(?:\(|（)\s*(\d{1,3}(?:\.\d{1,3})*)\s*(?:\)|）)\s*$")


def _line_math(line: Line) -> str:
    out = ""
    prev = None
    for sp in line.spans:
        t = sp.text
        if not t:
            continue
        if out and prev is not None and not out.endswith((" ", "^{", "_{")) and not t.startswith(" "):
            gap = sp.bbox[0] - prev.bbox[2]
            if gap > max(0.25 * max(sp.size, 6), 1.5):
                out += " "
        if sp.script == 1:
            out += "^{" + t.strip() + "}"
        elif sp.script == -1:
            out += "_{" + t.strip() + "}"
        else:
            out += t
        prev = sp
    return re.sub(r"\s+", " ", out).strip()


def _math_ratio(text: str) -> float:
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return 0.0
    hits = sum(1 for c in chars if c in MATH_CHARS or c in _GREEK or c in _SYMBOLS)
    return hits / len(chars)


def _has_operator(text: str) -> bool:
    return any(c in text for c in "=+-−×÷±≤≥≈≠∑∏∫√∂<>")


def _latex_guess(text: str) -> Tuple[str, float]:
    mapped = 0
    total = 0
    out = []
    i = 0
    while i < len(text):
        c = text[i]
        nxt = text[i + 1] if i + 1 < len(text) else ""
        if c in _GREEK:
            out.append(_GREEK[c] + (" " if nxt.isalnum() else "")); mapped += 1; total += 1; i += 1
            continue
        if c in _SYMBOLS:
            out.append(_SYMBOLS[c] + (" " if nxt.isalnum() else "")); mapped += 1; total += 1; i += 1
            continue
        if c in _SUPERSCRIPTS:
            out.append("^{" + _SUPERSCRIPTS[c] + "}"); mapped += 1; total += 1; i += 1
            continue
        if c in _SUBSCRIPTS:
            out.append("_{" + _SUBSCRIPTS[c] + "}"); mapped += 1; total += 1; i += 1
            continue
        if c.isalnum():
            total += 1
        out.append(c)
        i += 1
    guess = "".join(out)
    guess = re.sub(r"\s+", " ", guess).strip()
    ratio = mapped / max(1, total)
    return guess, ratio


def is_display_formula(b: Block, page_width: float, body_size: float) -> bool:
    text = b.text.strip()
    if not text or len(text) > 320 or len(b.lines) > 4:
        return False
    if b.meta.get("spanning") and len(b.lines) > 2:
        return False
    ratio = _math_ratio(text)
    numbered = bool(_NUMBER.search(text))
    centered = abs((b.bbox[0] + b.bbox[2]) / 2 - page_width / 2) < 0.09 * page_width
    if numbered and ratio > 0.10 and len(text) < 220:
        return True
    if _has_operator(text) and ratio > 0.22 and (centered or len(text) < 90):
        return True
    if re.match(r"^\s*(?:\\?[A-Za-z]\s*\(|f\s*\(|P\s*\()", text) and ratio > 0.25 and centered:
        return True
    return False


def extract_formulas(doc: Document, body_size: float) -> None:
    keep: List[Block] = []
    eq_no = 0
    table_boxes = [(t.page, t.bbox) for t in doc.tables]
    for b in doc.blocks:
        page = next((p for p in doc.pages if p.number == b.page), None)
        if page is None or b.type not in ("paragraph", "other"):
            keep.append(b)
            continue
        if any(pg == b.page and not (b.bbox[2] < tb[0] or b.bbox[0] > tb[2] or
                                     b.bbox[3] < tb[1] or b.bbox[1] > tb[3])
               for pg, tb in table_boxes):
            keep.append(b)
            continue
        if not is_display_formula(b, page.width, body_size):
            keep.append(b)
            continue
        eq_no += 1
        lines_txt = [_line_math(l) for l in b.lines]
        text = " ".join(x for x in lines_txt if x)
        m = _NUMBER.search(text)
        number = m.group(1) if m else ""
        if m:
            text = text[:m.start()].strip()
        latex, coverage = _latex_guess(text)
        conf = 0.55 + (0.12 if number else 0.0) + min(0.18, coverage * 0.2)
        if len(b.lines) == 1:
            conf += 0.05
        conf = round(min(0.9, conf), 2)
        doc.formulas.append(Formula(
            id="p%d-eq%d" % (b.page, eq_no), page=b.page, bbox=b.bbox,
            text=text, latex=latex, number=number, block=b.id, confidence=conf,
            order=len(doc.formulas),
        ))
        doc.issues.append(Issue(
            "formula_latex_heuristic",
            "Formula %s: LaTeX is a symbol-level guess from glyph positions, not a verified transcription." % doc.formulas[-1].id,
            "info", page=b.page, bbox=b.bbox, block_id=doc.formulas[-1].id))
    doc.blocks = keep


def audit_formulas(doc: Document) -> None:
    seen: Dict[str, str] = {}
    for f in doc.formulas:
        if not f.number:
            continue
        if f.number in seen:
            doc.issues.append(Issue(
                "duplicate_formula_number",
                "Equation number (%s) appears twice (also %s); numbering in the source may restart per section." % (f.number, seen[f.number]),
                "warning", page=f.page, bbox=f.bbox, block_id=f.id))
        else:
            seen[f.number] = f.id
    if doc.formulas and not any(f.number for f in doc.formulas):
        doc.issues.append(Issue("formula_numbers_missing",
                                "Display formulas were found but none carries an equation number.", "info"))
