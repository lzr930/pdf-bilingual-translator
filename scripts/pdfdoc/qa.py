"""Evidence retrieval and extractive question answering.

This module never invents an answer. It returns a quoted sentence or a table
cell, the page and bbox it came from, and a confidence. When no passage clears
the floor it says so and marks the question for review instead of guessing.
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .model import Block, Document

_STOP = set("""a an the is are was were be been being of in on at to for from by with and or
as that this these those it its their his her they we you i not no do does did can could
should would may might will shall about into over under between among during before after
what which who whom whose when where why how many much value values result results paper
study table figure fig show shows shown reported report according present presented
请问 什么 哪些 多少 如何 是否 以及 这个 那个 其中 根据 论文 文章 表格 图 中 的 是 有 和 与""".split())


def tokenize(text: str) -> List[str]:
    text = text.lower()
    toks = re.findall(r"[a-z0-9]+(?:[.\-/][a-z0-9]+)*", text)
    cjk = re.findall(r"[\u4e00-\u9fff]", text)
    toks.extend(cjk)
    for i in range(len(cjk) - 1):
        toks.append(cjk[i] + cjk[i + 1])
    return [t for t in toks if t not in _STOP and len(t) > 1 or (len(t) == 1 and "\u4e00" <= t <= "\u9fff")]


class BM25:
    def __init__(self, docs: List[List[str]], k1: float = 1.5, b: float = 0.75):
        self.docs = docs
        self.k1 = k1
        self.b = b
        self.N = max(1, len(docs))
        self.avg = sum(len(d) for d in docs) / self.N or 1.0
        self.df: Dict[str, int] = {}
        for d in docs:
            for t in set(d):
                self.df[t] = self.df.get(t, 0) + 1

    def score(self, query: List[str], idx: int) -> float:
        d = self.docs[idx]
        if not d:
            return 0.0
        tf: Dict[str, int] = {}
        for t in d:
            tf[t] = tf.get(t, 0) + 1
        s = 0.0
        for q in set(query):
            if q not in tf:
                continue
            idf = math.log(1 + (self.N - self.df.get(q, 0) + 0.5) / (self.df.get(q, 0) + 0.5))
            f = tf[q]
            s += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(d) / self.avg))
        return s


def sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?。！？；;])\s+|\n+", text)
    return [p.strip() for p in parts if p.strip()]


def _qtype(q: str) -> str:
    ql = q.lower()
    if re.search(r"how many|how much|what (?:is|was) the (?:value|number|ratio|percentage)|"
                 r"percent|percentage|多少|几个|多大|百分比|比例|数值|数量", ql):
        return "numeric"
    if re.search(r"what year|which year|when did|in what year|哪一年|哪年|何时", ql):
        return "year"
    if re.search(r"^(?:is|are|does|do|did|can|could|was|were|has|have)\b|是否|有没有|能否", ql):
        return "yesno"
    if re.search(r"who|which (?:author|group|researcher)|谁|哪位|哪个作者", ql):
        return "name"
    if re.search(r"list|what are|哪些|列出", ql):
        return "list"
    return "fact"


_NUM = re.compile(r"[-−]?\d+(?:[.,]\d+)?\s*(?:%|‰|×\s*10\s*[-−]?\d+)?")


def _best_sentence(q: str, text: str, qtype: str) -> Tuple[str, float]:
    sents = sentences(text)
    if not sents:
        return "", 0.0
    qtok = tokenize(q)
    best, best_s = "", -1e9
    for s in sents:
        stok = tokenize(s)
        overlap = len(set(qtok) & set(stok)) / max(1, len(set(qtok)))
        score = overlap * 3.0
        if qtype == "numeric" and _NUM.search(s):
            score += 1.2
        if qtype == "year" and re.search(r"\b(?:19|20)\d{2}\b", s):
            score += 1.2
        if qtype == "yesno" and re.search(r"\b(?:not|no|never|did|does|is|are|was|were)\b", s):
            score += 0.3
        score -= 0.004 * len(s)
        if score > best_s:
            best, best_s = s, score
    return best, max(0.0, min(1.0, best_s / 4.0))


def _table_answer(q: str, doc: Document) -> Optional[Dict[str, Any]]:
    m = re.search(r"(?:table|表)\s*([0-9]{1,2}|[IVX]{1,4})", q, re.I)
    if not m or not doc.tables:
        return None
    want = m.group(1).lower()
    cands = []
    for t in doc.tables:
        cap = (t.caption or "").lower()
        if re.search(r"(?:table|表)\s*%s\b" % re.escape(want), cap):
            cands.append(t)
    if not cands:
        return None
    t = cands[0]
    qtok = set(tokenize(re.sub(r"(?:table|表)\s*\S+", " ", q, flags=re.I)))
    # header lookup
    headers = {c.col: tokenize(c.text) for c in t.cells if c.header or (t.header_rows and c.row < t.header_rows)}
    qlow = q.lower()
    best_col, best_key = None, (-1.0, -1.0)
    for col, toks in headers.items():
        h = len(qtok & set(toks)) / max(1, len(toks))
        pos = min([qlow.find(t) for t in toks if t in qlow] or [10 ** 6])
        key = (h, -pos)
        if h > 0 and key > best_key:
            best_col, best_key = col, key
    best_row, best_r = None, 0.0
    for r in range(t.header_rows, t.n_rows):
        row_cells = [c for c in t.cells if c.row == r and c.col == 0]
        if not row_cells:
            continue
        rtext = " ".join(c.text for c in t.cells if c.row == r)
        rscore = len(qtok & set(tokenize(rtext))) / max(1, len(qtok))
        if rscore > best_r:
            best_row, best_r = r, rscore
    if best_col is None and best_row is None:
        return None
    if best_col is None:
        best_col = 0
    if best_row is None:
        best_row = t.header_rows
    cell = next((c for c in t.cells if c.row == best_row and c.col == best_col), None)
    if cell is None:
        cell = next((c for c in t.cells if c.row == best_row), None)
    if cell is None:
        return None
    conf = 0.35 + 0.3 * max(0.0, best_key[0]) + 0.25 * best_r
    return {
        "answer": cell.text,
        "evidence": [{"block_id": t.id, "page": t.page, "bbox": [round(v, 2) for v in (cell.bbox or t.bbox)],
                      "quote": cell.text, "kind": "table_cell", "row": cell.row, "col": cell.col}],
        "confidence": round(min(0.85, conf), 2),
        "method": "table_lookup",
    }


def build_evidence(doc: Document, questions: List[str], top_k: int = 6) -> Dict[str, Any]:
    units: List[Dict[str, Any]] = []
    for b in doc.blocks:
        if not b.text.strip() or b.type in ("title", "authors"):
            continue
        units.append({"id": b.id, "page": b.page, "bbox": b.bbox, "text": b.text,
                      "kind": b.type, "section": b.section_id})
    for t in doc.tables:
        for c in t.cells:
            if c.text.strip():
                units.append({"id": "%s:r%dc%d" % (t.id, c.row, c.col), "page": t.page,
                              "bbox": c.bbox or t.bbox, "text": " | ".join(
                                  x.text for x in t.cells if x.row == c.row),
                              "kind": "table_row", "table": t.id})
    toks = [tokenize(u["text"]) for u in units]
    bm = BM25(toks)
    out_qs = []
    for qi, q in enumerate(questions):
        qt = tokenize(q)
        scored = []
        for i, u in enumerate(units):
            s = bm.score(qt, i)
            if u["kind"] in ("heading", "caption"):
                s *= 1.15
            if s > 0:
                scored.append((s, i))
        scored.sort(reverse=True)
        picked = []
        seen_pages = set()
        for s, i in scored[:top_k * 3]:
            u = units[i]
            if u["page"] in seen_pages and len(picked) >= 3:
                continue
            seen_pages.add(u["page"])
            picked.append({"score": round(s, 3), "block_id": u["id"], "page": u["page"],
                           "bbox": [round(v, 2) for v in u["bbox"]], "kind": u["kind"],
                           "quote": u["text"][:900]})
            if len(picked) >= top_k:
                break
        out_qs.append({"index": qi + 1, "question": q, "passages": picked})
    return {"n_questions": len(questions), "questions": out_qs,
            "note": "Passages are candidates for grounding; a final answer must quote or cite one of them."}


def answer_question(q: str, doc: Document, evidence: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    qtype = _qtype(q)
    if re.search(r"table|表", q, re.I):
        ta = _table_answer(q, doc)
        if ta and ta["answer"]:
            return dict(ta, question=q, answer_type="table_cell", needs_review=False)
    qt = tokenize(q)
    best = None
    best_score = 0.0
    for b in doc.blocks:
        if not b.text.strip() or b.type in ("title", "authors"):
            continue
        quote, conf = _best_sentence(q, b.text, qtype)
        if not quote:
            continue
        overlap = len(set(qt) & set(tokenize(b.text))) / max(1, len(set(qt)))
        score = conf * 0.7 + overlap * 0.3
        if b.type == "heading" and qt:
            hcov = len(set(qt) & set(tokenize(b.text))) / max(1, len(set(qt)))
            if hcov >= 0.3:
                score = max(score, 0.45 + 0.55 * hcov)
        if qtype == "numeric" and not _NUM.search(quote):
            score *= 0.35
        if score > best_score:
            best_score, best = score, (quote, b)
    if best is None or best_score < 0.18:
        return {"question": q, "answer": None, "answer_type": qtype,
                "evidence": [], "confidence": round(best_score, 2), "needs_review": True,
                "method": "abstain", "note": "No passage cleared the evidence floor."}
    quote, b = best
    answer = quote
    if qtype == "numeric":
        nums = _NUM.findall(quote)
        if nums:
            answer = nums[0].strip()
    return {
        "question": q,
        "answer": answer,
        "answer_type": qtype,
        "evidence": [{"block_id": b.id, "page": b.page, "bbox": [round(v, 2) for v in b.bbox],
                      "quote": quote, "kind": b.type}],
        "confidence": round(min(0.78, best_score), 2),
        "needs_review": best_score < 0.4,
        "method": "extractive_sentence",
    }


def extract_questions(case: Dict[str, Any], task_md: str = "") -> List[str]:
    qs: List[str] = []

    def walk(obj: Any) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                kl = str(k).lower()
                if kl in ("question", "query") and isinstance(v, str):
                    qs.append(v)
                elif kl in ("questions", "qa", "qas") and isinstance(v, list):
                    for item in v:
                        if isinstance(item, str):
                            qs.append(item)
                        elif isinstance(item, dict):
                            for key in ("question", "q", "prompt", "text"):
                                if key in item and isinstance(item[key], str):
                                    qs.append(item[key])
                                    break
                else:
                    walk(v)
        elif isinstance(obj, list):
            for x in obj:
                walk(x)

    walk(case)
    if not qs and task_md:
        # Questions in the task markdown: numbered/bulleted, or any standalone
        # line that is clearly interrogative.
        for line in task_md.splitlines():
            raw = line.strip()
            if not raw or len(raw) < 8 or len(raw) > 400:
                continue
            m = re.match(r"^(?:\d+[.)、]|[-*])\s+(.+)$", raw)
            body = m.group(1).strip() if m else raw
            if "|" in body and ("?" in body or "？" in body):
                for cell in body.split("|"):
                    cell = cell.strip()
                    if len(cell) >= 8 and ("?" in cell or "？" in cell):
                        qs.append(cell)
                continue
            if ("?" in body or "？" in body or
                    re.match(r"^(what|which|how|why|who|when|where|is|are|does|do|请|哪|什么|如何|是否)", body, re.I)):
                qs.append(body)
    # dedupe, keep order
    seen = set()
    out = []
    for q in qs:
        if q not in seen:
            seen.add(q)
            out.append(q)
    return out
