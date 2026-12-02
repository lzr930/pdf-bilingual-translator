#!/usr/bin/env python3
"""Glossary lifecycle: initialise, validate, and enforce term translations.

The Agent edits glossary.csv (one row per term). This script never invents a
translation; it only validates the table and reports where a locked term was not
used in the paragraph that contains its source form.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from typing import Any, Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pdfdoc.contract import write_json  # noqa: E402


def _read_json(path: str) -> Any:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def load_csv(path: str) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with open(path, encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            term = (row.get("term") or "").strip()
            if not term:
                continue
            rows.append({
                "term": term,
                "translation": (row.get("translation") or "").strip(),
                "locked": (row.get("locked") or "yes").strip().lower() in ("yes", "true", "1", "y"),
                "count": int(float(row.get("count") or 0)),
                "context": (row.get("context") or "").strip(),
            })
    return rows


def build(work: str, strict: bool = False) -> Dict[str, Any]:
    path = os.path.join(work, "glossary.csv")
    if not os.path.isfile(path):
        raise SystemExit("missing glossary.csv; copy glossary_candidates.csv and fill translation")
    rows = load_csv(path)
    errors: List[str] = []
    seen: Dict[str, str] = {}
    for r in rows:
        key = r["term"].lower()
        if key in seen:
            errors.append("duplicate term: %s" % r["term"])
        seen[key] = r["translation"]
        if r["locked"] and not r["translation"]:
            errors.append("locked term has no translation: %s" % r["term"])
    terms = [r for r in rows if r["translation"]]
    out = {
        "n_terms": len(rows),
        "n_translated": len(terms),
        "n_locked": sum(1 for r in rows if r["locked"]),
        "terms": rows,
        "errors": errors,
    }
    write_json(os.path.join(work, "glossary.json"), out)
    if strict and errors:
        return {"ok": False, "errors": errors}
    return {"ok": not errors, "n_terms": len(rows), "n_translated": len(terms), "errors": errors}


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().lower()


def enforce(segments: List[Dict[str, Any]], translations: Dict[str, str],
            glossary: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    """Return one violation per (segment, locked term) missing its translation."""
    violations: List[Dict[str, Any]] = []
    for seg in segments:
        sid = seg.get("seg_id")
        src = _norm(seg.get("text", ""))
        tgt = translations.get(sid, "") or ""
        for g in glossary:
            term = g.get("term", "")
            tr = g.get("translation", "")
            if not term or not tr or not g.get("locked", True):
                continue
            if term.lower() in src and tr not in tgt:
                violations.append({
                    "seg_id": sid,
                    "term": term,
                    "expected_translation": tr,
                    "page": seg.get("page"),
                    "kind": seg.get("kind"),
                })
    return violations


def main() -> int:
    ap = argparse.ArgumentParser(description="Validate and enforce a translation glossary")
    ap.add_argument("--work", default="/app/work")
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args()
    result = build(args.work, args.strict)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
