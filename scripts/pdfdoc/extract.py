"""PDF text extraction with a backend ladder.

Primary backend: PyMuPDF (fonts, sizes, flags, precise bboxes).
Fallbacks: pdfplumber, pypdf, then the poppler ``pdftotext`` binary.
The fallbacks cannot recover font metadata; that is reported, not guessed.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import tempfile
from typing import Any, Dict, List, Optional, Tuple

from .model import Document, Issue, Line, PageInfo, Span

_LIGATURES = {
    "\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi",
    "\ufb04": "ffl", "\ufb05": "st", "\ufb06": "st",
}
_REPLACEMENTS = {
    "\u00a0": " ", "\u2007": " ", "\u202f": " ", "\u2009": " ", "\u200a": " ",
    "\u200b": "", "\u200c": "", "\u200d": "", "\ufeff": "",
    "\u00ad": "", "\u2010": "-", "\u2011": "-", "\u2012": "-",
    "\u2013": "\u2013", "\u2014": "\u2014", "\u2026": "\u2026",
}


def clean_text(s: str) -> str:
    for k, v in _LIGATURES.items():
        s = s.replace(k, v)
    for k, v in _REPLACEMENTS.items():
        s = s.replace(k, v)
    return re.sub(r"[ \t]+", " ", s).strip()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _span_script(span: Dict[str, Any], base_y: float, line_size: float) -> int:
    size = float(span.get("size", line_size) or line_size)
    origin = float(span.get("origin", (0, base_y))[1])
    flags = int(span.get("flags", 0))
    if flags & 1:
        return 1
    if size < line_size * 0.92:
        if origin < base_y - line_size * 0.18:
            return 1
        if origin > base_y + line_size * 0.12:
            return -1
    return 0


def _join_spans(spans: List[Span]) -> str:
    out = ""
    prev: Optional[Span] = None
    for sp in spans:
        t = clean_text(sp.text)
        if not t:
            continue
        if prev is not None and out and not out.endswith(" ") and not t.startswith(" "):
            gap = sp.bbox[0] - prev.bbox[2]
            if gap > max(0.22 * max(sp.size, 6), 1.4):
                out += " "
        out += t
        prev = sp
    return clean_text(out)


def _lines_from_dict(page_dict: Dict[str, Any], page_no: int) -> List[Line]:
    lines: List[Line] = []
    for bi, block in enumerate(page_dict.get("blocks", [])):
        if block.get("type", 0) != 0:
            continue
        for li, raw in enumerate(block.get("lines", [])):
            raw_spans = raw.get("spans", [])
            if not raw_spans:
                continue
            sizes = [float(s.get("size", 0) or 0) for s in raw_spans]
            line_size = max(sizes) if sizes else 10.0
            base_y = max(float(s.get("origin", (0, raw["bbox"][1]))[1]) for s in raw_spans)
            spans: List[Span] = []
            for s in raw_spans:
                txt = s.get("text", "")
                if txt == "":
                    continue
                sp = Span(
                    text=txt,
                    bbox=tuple(float(v) for v in s.get("bbox", raw["bbox"])),
                    size=float(s.get("size", line_size) or line_size),
                    font=s.get("font", "") or "",
                    flags=int(s.get("flags", 0)),
                    color=int(s.get("color", 0)),
                    origin_y=float(s.get("origin", (0, base_y))[1]),
                )
                sp.script = _span_script(s, base_y, line_size)
                spans.append(sp)
            text = _join_spans(spans)
            if not text:
                continue
            flags = 0
            for s in spans:
                flags |= s.flags
            lines.append(Line(
                page=page_no,
                bbox=tuple(float(v) for v in raw["bbox"]),
                text=text,
                spans=spans,
                size=line_size,
                bold=bool(flags & 16),
                italic=bool(flags & 2),
                font=spans[0].font if spans else "",
                direction=tuple(raw.get("dir", (1.0, 0.0))),
                block_no=bi,
                line_no=li,
            ))
    lines.sort(key=lambda l: (round(l.y0, 1), l.x0))
    return lines


def _open_pymupdf(path: str):
    try:
        import pymupdf  # noqa: F401
    except Exception:  # older wheels expose only the fitz module name
        import fitz as pymupdf  # type: ignore
    return pymupdf.open(path)


def extract_pymupdf(path: str, doc: Document, ocr=None) -> bool:
    try:
        pdf = _open_pymupdf(path)
    except Exception as exc:  # noqa: BLE001
        doc.issues.append(Issue("backend_failed", "PyMuPDF could not open the PDF: %s" % exc, "warning"))
        return False
    if pdf.needs_pass:
        if not pdf.authenticate(""):
            doc.issues.append(Issue("encrypted_pdf", "PDF is password protected; text extraction skipped.", "error"))
            doc.page_count = pdf.page_count
            return True
        doc.issues.append(Issue("encrypted_pdf", "PDF was encrypted with an empty user password; opened read-only.", "warning"))
    doc.page_count = pdf.page_count
    meta = pdf.metadata or {}
    doc.metadata = {k: v for k, v in meta.items() if v}
    for pno in range(pdf.page_count):
        page = pdf[pno]
        rect = page.rect
        pdict = page.get_text("dict")
        lines = _lines_from_dict(pdict, pno + 1)
        n_chars = sum(len(l.text) for l in lines)
        scanned = n_chars < 40
        if scanned and ocr is not None:
            ocr_lines = ocr.ocr_page(page, pno + 1)
            if ocr_lines:
                lines = ocr_lines
                n_chars = sum(len(l.text) for l in lines)
        info = PageInfo(
            number=pno + 1, width=rect.width, height=rect.height,
            rotation=int(page.rotation), n_chars=n_chars, n_lines=len(lines),
            is_scanned=scanned, ocr_used=bool(scanned and lines and lines[0].source == "ocr"),
        )
        doc.pages.append(info)
        doc.blocks.extend([])  # blocks are built later
        # stash lines on the document through a private attribute
        doc._lines_by_page[pno + 1] = lines  # type: ignore[attr-defined]
        doc._page_objs[pno + 1] = page  # type: ignore[attr-defined]
    doc.backend = "pymupdf"
    return True


def extract_pdfplumber(path: str, doc: Document) -> bool:
    try:
        import pdfplumber
    except Exception:
        return False
    try:
        with pdfplumber.open(path) as pdf:
            doc.page_count = len(pdf.pages)
            for i, page in enumerate(pdf.pages):
                words = page.extract_words(use_text_flow=False, keep_blank_chars=False,
                                           extra_attrs=["size", "fontname"])
                # group words into lines by rounded top
                buckets: Dict[int, List[Dict[str, Any]]] = {}
                for w in words:
                    key = int(round(float(w["top"]) / 3.0))
                    buckets.setdefault(key, []).append(w)
                lines: List[Line] = []
                for key in sorted(buckets):
                    ws = sorted(buckets[key], key=lambda w: float(w["x0"]))
                    text = clean_text(" ".join(w["text"] for w in ws))
                    if not text:
                        continue
                    x0 = min(float(w["x0"]) for w in ws)
                    x1 = max(float(w["x1"]) for w in ws)
                    y0 = min(float(w["top"]) for w in ws)
                    y1 = max(float(w["bottom"]) for w in ws)
                    sizes = [float(w.get("size", 10) or 10) for w in ws]
                    fonts = [str(w.get("fontname", "")) for w in ws]
                    lines.append(Line(page=i + 1, bbox=(x0, y0, x1, y1), text=text,
                                      size=max(sizes) if sizes else 10.0,
                                      bold=any("Bold" in f for f in fonts),
                                      italic=any("Italic" in f or "Oblique" in f for f in fonts),
                                      font=fonts[0] if fonts else "", source="text"))
                doc.pages.append(PageInfo(number=i + 1, width=float(page.width), height=float(page.height),
                                          n_chars=sum(len(l.text) for l in lines), n_lines=len(lines),
                                          is_scanned=sum(len(l.text) for l in lines) < 40))
                doc._lines_by_page[i + 1] = lines  # type: ignore[attr-defined]
                doc._page_objs[i + 1] = page  # type: ignore[attr-defined]
        doc.backend = "pdfplumber"
        doc.metadata = {"producer": "pdfplumber"}
        return True
    except Exception as exc:  # noqa: BLE001
        doc.issues.append(Issue("backend_failed", "pdfplumber failed: %s" % exc, "warning"))
        return False


def extract_pypdf(path: str, doc: Document) -> bool:
    try:
        from pypdf import PdfReader
    except Exception:
        return False
    try:
        reader = PdfReader(path)
        doc.page_count = len(reader.pages)
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            lines: List[Line] = []
            y = 0.0
            for raw in text.splitlines():
                t = clean_text(raw)
                if not t:
                    continue
                lines.append(Line(page=i + 1, bbox=(0.0, y, 0.0, y + 10.0), text=t, source="text"))
                y += 12.0
            doc.pages.append(PageInfo(number=i + 1, width=612, height=792,
                                      n_chars=sum(len(l.text) for l in lines), n_lines=len(lines),
                                      is_scanned=not lines))
            doc._lines_by_page[i + 1] = lines  # type: ignore[attr-defined]
        doc.backend = "pypdf"
        doc.metadata = {"producer": "pypdf"}
        if any(p.is_scanned for p in doc.pages):
            doc.issues.append(Issue("no_bbox_backend",
                                    "Only pypdf was available; text has no reliable coordinates or columns.",
                                    "warning"))
        return True
    except Exception as exc:  # noqa: BLE001
        doc.issues.append(Issue("backend_failed", "pypdf failed: %s" % exc, "warning"))
        return False


def extract_pdftotext(path: str, doc: Document) -> bool:
    exe = shutil.which("pdftotext")
    if not exe:
        return False
    try:
        out = subprocess.run([exe, "-layout", "-enc", "UTF-8", path, "-"],
                             capture_output=True, timeout=180)
        if out.returncode != 0:
            return False
        pages = out.stdout.decode("utf-8", "replace").split("\f")
        for i, ptext in enumerate(pages):
            if not ptext.strip() and i == len(pages) - 1:
                continue
            lines: List[Line] = []
            y = 0.0
            for raw in ptext.splitlines():
                t = clean_text(raw)
                if not t:
                    continue
                lines.append(Line(page=i + 1, bbox=(0.0, y, 0.0, y + 10.0), text=t))
                y += 12.0
            doc.pages.append(PageInfo(number=i + 1, width=612, height=792,
                                      n_chars=sum(len(l.text) for l in lines), n_lines=len(lines),
                                      is_scanned=not lines))
            doc._lines_by_page[i + 1] = lines  # type: ignore[attr-defined]
        doc.page_count = len(doc.pages)
        doc.backend = "pdftotext"
        doc.issues.append(Issue("no_bbox_backend",
                                "Only pdftotext was available; coordinates and column order are approximate.",
                                "warning"))
        return True
    except Exception:  # noqa: BLE001
        return False


class OcrEngine:
    """Thin wrapper over pytesseract, with a pure-pip RapidOCR fallback."""

    def __init__(self, lang: str = "eng+chi_sim", dpi: int = 300):
        self.lang = lang
        self.dpi = dpi
        self.available = False
        self.reason = ""
        self.backend = ""
        self._pt = None
        self._rapid = None
        try:
            import pytesseract  # noqa: F401
            import PIL  # noqa: F401
            self._pt = pytesseract
            self.available = True
            self.backend = "tesseract"
        except Exception as exc:  # noqa: BLE001
            self.reason = "pytesseract not importable: %s" % exc
        if self.available and shutil.which("tesseract") is None:
            # pytesseract can still work if the binary is bundled elsewhere
            try:
                self._pt.get_tesseract_version()
            except Exception as exc:  # noqa: BLE001
                self.available = False
                self.backend = ""
                self.reason = "tesseract binary not found: %s" % exc
        if not self.available:
            exe = shutil.which("tesseract")
            if exe:
                # No pytesseract, but the native binary can emit TSV directly.
                self.available = True
                self.backend = "tesseract_cli"
                self.reason = ""
                self._exe = exe
                try:
                    langs = subprocess.run([exe, "--list-langs"], capture_output=True,
                                           text=True, timeout=10).stdout
                    if "chi_sim" in langs:
                        self.lang = "eng+chi_sim"
                    else:
                        self.lang = "eng"
                except Exception:  # noqa: BLE001
                    self.lang = "eng"
        if not self.available:
            try:
                from rapidocr_onnxruntime import RapidOCR  # noqa: F401
                self.available = True
                self.backend = "rapidocr"
                self.reason = ""
            except Exception as exc:  # noqa: BLE001
                if not self.reason:
                    self.reason = "no OCR backend: %s" % exc

    def _ocr_tesseract_cli(self, page, page_no: int) -> List[Line]:
        pix = page.get_pixmap(dpi=self.dpi)
        fd, img_path = tempfile.mkstemp(suffix=".png")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(pix.tobytes("png"))
            proc = subprocess.run([self._exe, img_path, "stdout", "-l", self.lang,
                                   "--psm", "6", "tsv"], capture_output=True, text=True,
                                  timeout=180)
            rows = proc.stdout.splitlines()
        finally:
            try:
                os.unlink(img_path)
            except OSError:
                pass
        if not rows:
            return []
        header = rows[0].split("\t")
        idx = {name: i for i, name in enumerate(header)}
        groups: Dict[Tuple[int, int, int], List[Dict[str, str]]] = {}
        for line in rows[1:]:
            cols = line.split("\t")
            if len(cols) < len(header):
                continue
            if cols[idx.get("level", 0)] != "5":
                continue
            word = cols[idx.get("text", 11)] if "text" in idx else ""
            if not word.strip():
                continue
            key = (int(cols[idx["block_num"]]), int(cols[idx["par_num"]]), int(cols[idx["line_num"]]))
            groups.setdefault(key, []).append({k: cols[i] for k, i in idx.items()})
        scale = 72.0 / self.dpi
        lines: List[Line] = []
        for key in sorted(groups):
            words = sorted(groups[key], key=lambda w: int(w["left"]))
            text = clean_text(" ".join(w["text"] for w in words))
            if not text:
                continue
            x0 = min(int(w["left"]) for w in words) * scale
            x1 = max(int(w["left"]) + int(w["width"]) for w in words) * scale
            y0 = min(int(w["top"]) for w in words) * scale
            y1 = max(int(w["top"]) + int(w["height"]) for w in words) * scale
            confs = []
            for w in words:
                try:
                    confs.append(float(w["conf"]))
                except ValueError:
                    pass
            lines.append(Line(page=page_no, bbox=(x0, y0, x1, y1), text=text,
                              size=max(7.0, (y1 - y0)),
                              ocr_conf=(sum(confs) / len(confs) / 100.0 if confs else 0.0),
                              source="ocr"))
        return lines

    def _ocr_rapid(self, page, page_no: int) -> List[Line]:
        import numpy as np
        if self._rapid is None:
            from rapidocr_onnxruntime import RapidOCR
            self._rapid = RapidOCR()
        pix = page.get_pixmap(dpi=self.dpi)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        if pix.n == 4:
            arr = arr[:, :, :3]
        result, _ = self._rapid(arr)
        scale = 72.0 / self.dpi
        lines: List[Line] = []
        for item in result or []:
            box, text, score = item[0], str(item[1]), float(item[2])
            if score < 0.30 or not text.strip():
                continue
            xs = [float(p[0]) for p in box]
            ys = [float(p[1]) for p in box]
            x0, x1 = min(xs) * scale, max(xs) * scale
            y0, y1 = min(ys) * scale, max(ys) * scale
            lines.append(Line(page=page_no, bbox=(x0, y0, x1, y1), text=clean_text(text),
                              size=max(7.0, (y1 - y0)), ocr_conf=score, source="ocr"))
        lines.sort(key=lambda l: (round(l.y0 / 3.0), l.x0))
        return lines

    def ocr_page(self, page, page_no: int) -> List[Line]:
        if not self.available:
            return []
        if self.backend == "tesseract_cli":
            try:
                return self._ocr_tesseract_cli(page, page_no)
            except Exception:
                return []
        if self.backend == "rapidocr":
            try:
                return self._ocr_rapid(page, page_no)
            except Exception:
                return []
        try:
            import pymupdf
            pix = page.get_pixmap(dpi=self.dpi)
            img = pix.pil_image()
            data = self._pt.image_to_data(img, lang=self.lang, output_type=self._pt.Output.DICT)
        except Exception:
            return []
        groups: Dict[Tuple[int, int, int], List[int]] = {}
        for i, word in enumerate(data.get("text", [])):
            if not str(word).strip():
                continue
            try:
                conf = float(data["conf"][i])
            except Exception:
                conf = -1
            if conf < 30:
                continue
            key = (int(data["block_num"][i]), int(data["par_num"][i]), int(data["line_num"][i]))
            groups.setdefault(key, []).append(i)
        scale = 72.0 / self.dpi
        lines: List[Line] = []
        for key in sorted(groups):
            idxs = sorted(groups[key], key=lambda i: data["left"][i])
            text = clean_text(" ".join(str(data["text"][i]) for i in idxs))
            if not text:
                continue
            x0 = min(data["left"][i] for i in idxs) * scale
            x1 = max(data["left"][i] + data["width"][i] for i in idxs) * scale
            y0 = min(data["top"][i] for i in idxs) * scale
            y1 = max(data["top"][i] + data["height"][i] for i in idxs) * scale
            confs = []
            for i in idxs:
                try:
                    confs.append(float(data["conf"][i]))
                except Exception:
                    pass
            lines.append(Line(page=page_no, bbox=(x0, y0, x1, y1), text=text,
                              size=max(7.0, (y1 - y0)),
                              ocr_conf=(sum(confs) / len(confs) / 100.0 if confs else 0.0),
                              source="ocr"))
        return lines


def extract(path: str, ocr: Optional[OcrEngine] = None) -> Document:
    doc = Document(source=os.path.basename(path), sha256=sha256_file(path), page_count=0, metadata={})
    doc._lines_by_page = {}  # type: ignore[attr-defined]
    doc._page_objs = {}      # type: ignore[attr-defined]
    for fn in (extract_pymupdf, extract_pdfplumber, extract_pypdf, extract_pdftotext):
        if fn is extract_pymupdf:
            ok = fn(path, doc, ocr)
        else:
            ok = fn(path, doc)
        if ok and doc.pages:
            break
        # reset partial state before the next backend
        if not ok:
            doc.pages = []
            doc._lines_by_page = {}  # type: ignore[attr-defined]
            doc._page_objs = {}      # type: ignore[attr-defined]
    if not doc.pages:
        doc.page_count = doc.page_count or 0
        doc.issues.append(Issue("extract_failed", "No PDF backend could read this file.", "error"))
    return doc
