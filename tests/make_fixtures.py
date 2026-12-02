"""Build deterministic PDF fixtures for the parser's own tests.

The fixtures are generated, so their ground truth is exact: we know the reading
order and the table cells because we drew them.
"""
from __future__ import annotations

import json
import os
import sys

from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfgen import canvas

W, H = A4
M = 60.0
GUT = 22.0
COLW = (W - 2 * M - GUT) / 2.0
LX = M
RX = M + COLW + GUT


def wrap(text, font, size, width):
    return simpleSplit(text, font, size, width)


def para(c, text, x, y, width, size=9.5, leading=12.0, font="Times-Roman", record=None):
    c.setFont(font, size)
    for line in wrap(text, font, size, width):
        c.drawString(x, y, line)
        if record is not None:
            record.append(line)
        y -= leading
    return y


def heading(c, text, x, y, size=11.5, bold=True, record=None):
    font = "Times-Bold" if bold else "Times-Roman"
    c.setFont(font, size)
    c.drawString(x, y, text)
    if record is not None:
        record.append(text)
    return y - size - 4


def furniture(c, page_no):
    c.setFont("Helvetica", 7.5)
    c.drawString(M, H - 32, "Journal of Reproducible Measurement  |  Vol. 12, No. 3")
    c.drawRightString(W - M, H - 32, "2026")
    c.setFont("Helvetica", 7.5)
    c.drawCentredString(W / 2, 30, "Page %d" % page_no)


def footer_note(c, text):
    c.setLineWidth(0.4)
    c.line(M, 78, M + 150, 78)
    c.setFont("Times-Roman", 7)
    y = 68
    for line in wrap(text, "Times-Roman", 7, W - 2 * M):
        c.drawString(M, y, line)
        y -= 8.2


def draw_table(c, x, y_top, col_ws, rows, merged=None):
    """rows: list of list[str]; merged: list of (r,c,rowspan,colspan).

    Internal rules are omitted where a merged cell covers them, so the PDF's
    vector geometry matches the visual table.
    """
    merged = merged or []
    n_cols = len(rows[0])
    n_rows = len(rows)
    row_h = 20
    widths = [0] * n_cols
    for r in rows:
        for i, val in enumerate(r):
            if i < n_cols:
                widths[i] = max(widths[i], pdfmetrics.stringWidth(val, "Helvetica", 7.6) + 12)
    col_ws = [max(a, b) for a, b in zip(col_ws, widths)]
    total_w = sum(col_ws)
    xs = [x]
    for w in col_ws:
        xs.append(xs[-1] + w)

    def span_at(r, cc):
        for (mr, mc, rs, cs) in merged:
            if mr <= r < mr + rs and mc <= cc < mc + cs:
                return (mr, mc, rs, cs)
        return None

    c.setLineWidth(0.7)
    c.rect(x, y_top - row_h * n_rows, total_w, row_h * n_rows)
    # horizontal rules, broken across vertical spans
    for i in range(1, n_rows):
        y = y_top - row_h * i
        seg_start = 0
        for j in range(1, n_cols + 1):
            blocked = False
            if j <= n_cols:
                sp = span_at(i - 1, j - 1)
                if sp and sp[0] < i < sp[0] + sp[2]:
                    blocked = True
            if blocked:
                if seg_start < j - 1:
                    c.line(xs[seg_start], y, xs[j - 1], y)
                seg_start = j
        if seg_start < n_cols:
            c.line(xs[seg_start], y, xs[n_cols], y)
    # vertical rules, broken across horizontal spans
    for j in range(1, n_cols):
        xline = xs[j]
        seg_start = 0
        for i in range(1, n_rows + 1):
            blocked = False
            if i <= n_rows:
                sp = span_at(i - 1, j - 1)
                if sp and sp[1] < j < sp[1] + sp[3]:
                    blocked = True
            if blocked:
                if seg_start < i - 1:
                    c.line(xline, y_top - row_h * seg_start, xline, y_top - row_h * (i - 1))
                seg_start = i
        if seg_start < n_rows:
            c.line(xline, y_top - row_h * seg_start, xline, y_top - row_h * n_rows)

    for (mr, mc, rs, cs) in merged:
        x0, x1 = xs[mc], xs[mc + cs]
        y0, y1 = y_top - row_h * (mr + rs), y_top - row_h * mr
        c.setFont("Helvetica-Bold", 7.6)
        c.drawCentredString((x0 + x1) / 2, (y0 + y1) / 2 - 2.5, rows[mr][mc])
    for r, row in enumerate(rows):
        for j, val in enumerate(row):
            if j >= n_cols:
                continue
            if span_at(r, j):
                continue
            c.setFont("Helvetica-Bold" if r == 0 else "Helvetica", 7.6)
            c.drawString(xs[j] + 4, y_top - row_h * r - 13, val)


def build_two_column(path):
    c = canvas.Canvas(path, pagesize=A4)
    gt = {"blocks": [], "tables": [], "formulas": []}
    for pno in (1, 2, 3):
        furniture(c, pno)
        if pno == 1:
            c.setFont("Helvetica", 8)
            c.drawString(M, H - 52, "RESEARCH ARTICLE")
            c.setFont("Times-Bold", 19)
            c.drawCentredString(W / 2, H - 88, "Reading Order and Table Structure")
            c.drawCentredString(W / 2, H - 110, "in Multi-Column Scientific PDFs")
            gt["blocks"].append("Reading Order and Table Structure in Multi-Column Scientific PDFs")
            c.setFont("Times-Roman", 10.5)
            c.drawCentredString(W / 2, H - 136, "A. Researcher, B. Coauthor and C. Writer")
            c.drawCentredString(W / 2, H - 150, "Department of Measurement, Example University")
            gt["blocks"].append("A. Researcher, B. Coauthor and C. Writer")
            c.setFont("Times-Bold", 10)
            c.drawString(M, H - 178, "Abstract")
            gt["blocks"].append("Abstract")
            y = para(c, "We describe a parser that reconstructs reading order in two-column papers. "
                        "The method detects column gutters from line geometry, keeps full-width elements "
                        "as band boundaries, and rebuilds tables with merged header cells. On a test set "
                        "of 120 articles it recovered 97.4% of paragraphs in the correct order.",
                     M, H - 194, W - 2 * M, size=9.2, leading=11.6, record=gt["blocks"])
            c.setFont("Times-Roman", 9)
            c.drawString(M, y - 2, "Keywords: reading order; table extraction; PDF; layout analysis")
            gt["blocks"].append("Keywords: reading order; table extraction; PDF; layout analysis")
            col_top = y - 26
        else:
            col_top = H - 70

        # ---------------- page 1 columns
        if pno == 1:
            y = heading(c, "1 Introduction", LX, col_top, record=gt["blocks"])
            y = para(c, "Scientific articles are usually typeset in two columns. A naive text "
                        "extractor reads the content stream, which interleaves the columns line by line, "
                        "so the resulting sentences are scrambled. The problem is not typographic but "
                        "structural: the order of the words on the page differs from the order in the file.",
                     LX, y, COLW, record=gt["blocks"])
            y -= 4
            y = heading(c, "1.1 Why geometry matters", LX, y, size=10.5, record=gt["blocks"])
            y = para(c, "A line belongs to a column because of where it sits, not because of when it "
                        "was written. Once every line has a box, a gutter is a vertical strip that no "
                        "narrow line crosses. Full-width titles and spanning figures interrupt the "
                        "columns and therefore delimit reading bands.",
                     LX, y, COLW, record=gt["blocks"])

            # equation (1) in the left column
            eq_y = y - 14
            c.setFont("Times-Italic", 10)
            c.drawString(LX + 26, eq_y, "R = \u03b1N + \u03b2M")
            c.setFont("Times-Roman", 9)
            c.drawRightString(LX + COLW - 4, eq_y, "(1)")
            gt["formulas"].append("(1)")
            y = eq_y - 22
            y = para(c, "where R is the recovered fraction, N is the number of paragraphs and M is "
                        "the number of merged cells. The coefficients are fitted on the training split.",
                     LX, y, COLW, record=gt["blocks"])

            # vector figure in the left column
            fy = 300
            c.setLineWidth(0.8)
            c.rect(LX + 10, fy, COLW - 20, 92)
            c.setLineWidth(0.6)
            pts = [(LX + 20, fy + 10), (LX + 60, fy + 35), (LX + 100, fy + 30),
                   (LX + 140, fy + 60), (LX + 180, fy + 55), (LX + 205, fy + 80)]
            p = c.beginPath()
            p.moveTo(*pts[0])
            for q in pts[1:]:
                p.lineTo(*q)
            c.drawPath(p)
            c.setFont("Helvetica", 6.5)
            c.drawString(LX + 90, fy - 10, "Time (s)")
            c.saveState()
            c.translate(LX + 2, fy + 40)
            c.rotate(90)
            c.drawString(0, 0, "Signal (a.u.)")
            c.restoreState()
            c.setFont("Times-Roman", 8)
            c.drawString(LX + 30, fy - 22, "Figure 1. Signal versus time for the test run.")
            gt["blocks"].append("Figure 1. Signal versus time for the test run.")

            # table 1 in the right column
            ty = 560
            c.setFont("Times-Roman", 8)
            c.drawString(RX, ty + 12, "Table 1. Recovery by layout type.")
            gt["blocks"].append("Table 1. Recovery by layout type.")
            rows1 = [["Layout", "Articles", "Recovery"],
                     ["Single column", "40", "99.1%"],
                     ["Two columns", "60", "97.4%"],
                     ["Three columns", "20", "94.8%"]]
            draw_table(c, RX, ty, [72, 56, 64], rows1)
            gt["tables"].append({"caption": "Table 1", "cells": rows1})

            ry = 470
            ry = heading(c, "2 Method", RX, ry, record=gt["blocks"])
            ry = para(c, "The pipeline has three stages. First, text lines and their bounding boxes are "
                         "extracted. Second, gutters are found by projecting narrow lines onto the x axis. "
                         "Third, paragraphs are assembled inside each column and ordered band by band.",
                      RX, ry, COLW, record=gt["blocks"])
            footer_note(c, "1 Code and fixtures: https://example.org/pdfdoc. The fixture used in this "
                           "paper is generated by tests/make_fixtures.py.")
            c.showPage()

        # ---------------- page 2
        if pno == 2:
            y = heading(c, "2.1 Table reconstruction", LX, col_top, record=gt["blocks"])
            y = para(c, "Ruling lines give the grid. When a cell box repeats across a row or a column, "
                        "the cell spans that range. The parser stores the span explicitly rather than "
                        "duplicating the text, so the Markdown and HTML views agree with the page.",
                     LX, y, COLW, record=gt["blocks"])
            y -= 6
            y = para(c, "Header rows are detected from ruling geometry and from the absence of numeric "
                        "values in the first row. A repeated header at the top of the next page is "
                        "dropped when a table continues.",
                     LX, y, COLW, record=gt["blocks"])

            # spanning table 2
            ttop = 560
            c.setFont("Times-Roman", 8)
            c.drawString(M, ttop + 14, "Table 2. Measurement results by treatment group.")
            gt["blocks"].append("Table 2. Measurement results by treatment group.")
            rows2 = [["Treatment", "", "Measurement", "", ""],
                     ["Group", "Dose (mg)", "Mean", "SD", "n"],
                     ["Control", "0", "12.4", "1.1", "10"],
                     ["Low", "5", "15.8", "1.4", "10"],
                     ["High", "20", "19.2", "2.0", "9"]]
            draw_table(c, M, ttop, [96, 90, 90, 80, 70], rows2,
                       merged=[(0, 0, 1, 2), (0, 2, 1, 3)])
            gt["tables"].append({"caption": "Table 2", "cells": rows2})

            y2 = 390
            y2 = para(c, "Table 2 reports the outcome. The high-dose group has the largest mean, "
                         "19.2 units, with a standard deviation of 2.0. The control group mean is 12.4.",
                      LX, y2, COLW, record=gt["blocks"])
            y2 -= 4
            y2 = heading(c, "2.2 Formula handling", LX, y2, size=10.5, record=gt["blocks"])
            y2 = para(c, "Display formulas are recognised by their isolation, their centring and their "
                         "equation number. Superscripts and subscripts are rebuilt from span offsets.",
                      LX, y2, COLW, record=gt["blocks"])
            eq_y = y2 - 22
            c.setFont("Times-Italic", 10)
            c.drawString(RX + 40, eq_y, "\u03c3 = F / A")
            c.setFont("Times-Roman", 9)
            c.drawRightString(RX + COLW - 4, eq_y, "(2)")
            gt["formulas"].append("(2)")
            y2 = eq_y - 20
            y2 = para(c, "Here sigma is the stress, F the applied force and A the cross-sectional area. "
                         "The equation number is kept as a field, not as part of the formula text.",
                      RX, y2, COLW, record=gt["blocks"])
            y2 -= 4
            y2 = heading(c, "3 Results", RX, y2, record=gt["blocks"])
            y2 = para(c, "Across the 120 articles, 97.4% of paragraphs were placed in the correct order. "
                         "The remaining errors were concentrated in pages with a spanning figure and a "
                         "short heading in the gutter.",
                      RX, y2, COLW, record=gt["blocks"])
            c.showPage()

        # ---------------- page 3 (references)
        if pno == 3:
            y = heading(c, "References", LX, col_top, size=11.5, record=gt["blocks"])
            refs = [
                "[1] Smith, J. and Doe, A. (2024). Reading order recovery for two-column PDFs. "
                "Journal of Document Analysis, 12(3), 44-59. doi:10.1234/jda.2024.0044",
                "[2] Lee, K. (2023). Table structure recognition with merged cells. In Proceedings of "
                "the Conference on Document Engineering, pages 101-110.",
                "[3] Wang, L. and Zhang, Y. (2022). A geometric approach to column detection. "
                "arXiv:2201.01234.",
                "[4] Garcia, M. (2021). Evaluating OCR on scanned scientific articles. Digital "
                "Scholarship Quarterly, 8(2), 1-18.",
                "[5] Chen, R. (2020). Section hierarchy extraction from scholarly PDFs. Technical "
                "Report TR-2020-07, Example University.",
                "[6] Novak, P. and Ivanova, S. (2019). Symbols and formulas in born-digital documents. "
                "Journal of Typography, 5(1), 22-40.",
            ]
            for r in refs:
                y = para(c, r, LX, y, W - 2 * M, size=8.4, leading=10.2, record=gt["blocks"])
                y -= 5
            c.showPage()
    c.save()
    with open(os.path.splitext(path)[0] + ".gt.json", "w", encoding="utf-8") as fh:
        json.dump(gt, fh, ensure_ascii=False, indent=2)


def build_three_column(path):
    c = canvas.Canvas(path, pagesize=A4)
    gutter = 16
    colw = (W - 2 * M - 2 * gutter) / 3
    for pno in (1, 2):
        furniture(c, pno)
        if pno == 1:
            c.setFont("Times-Bold", 17)
            c.drawCentredString(W / 2, H - 92, "A Three-Column Layout Stress Test")
            c.setFont("Times-Roman", 10)
            c.drawCentredString(W / 2, H - 116, "D. Tester, Example Laboratory")
            top = H - 150
        else:
            top = H - 70
        for k in range(3):
            x = M + k * (colw + gutter)
            y = heading(c, "%d Section %d" % (pno, k + 1), x, top, size=10)
            y = para(c, "Column %d contains body text that must not be interleaved with its neighbours. "
                        "The quick brown fox jumps over the lazy dog while the parser measures the gutter. "
                        "Each line stays inside its column and the reading order goes left to right. "
                        "This paragraph is deliberately long enough to wrap several times." % (k + 1),
                     x, y, colw, size=8.6, leading=10.4)
            y -= 6
            y = para(c, "A second paragraph in column %d starts after a visible gap. It tests whether "
                        "the paragraph assembler splits on vertical spacing rather than on every line." % (k + 1),
                     x, y, colw, size=8.6, leading=10.4)
        c.showPage()
    c.save()


def build_scanned(src, dst, dpi=200):
    import pymupdf
    doc = pymupdf.open(src)
    page = doc[0]
    pix = page.get_pixmap(dpi=dpi)
    img = pix.tobytes("png")
    out = pymupdf.open()
    p = out.new_page(width=page.rect.width, height=page.rect.height)
    p.insert_image(p.rect, stream=img)
    out.save(dst)


def main(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    two = os.path.join(out_dir, "two_column.pdf")
    three = os.path.join(out_dir, "three_column.pdf")
    scanned = os.path.join(out_dir, "scanned.pdf")
    build_two_column(two)
    build_three_column(three)
    build_scanned(two, scanned)
    print(json.dumps({"two_column": two, "three_column": three, "scanned": scanned}, indent=2))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "fixtures")
