#!/usr/bin/env python3
"""Merge one translation batch into work/translations.json.

Accept any of:
    {"segments": {"S001": "...", "S002": "..."}}
    {"S001": "...", "S002": "..."}
    [{"seg_id": "S001", "translation": "..."}, ...]

Unknown segment ids are rejected so a typo cannot silently drop a paragraph.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List


def _read(path: str, default: Any) -> Any:
    if not os.path.isfile(path):
        return default
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _items(batch: Any) -> Dict[str, str]:
    if isinstance(batch, list):
        out = {}
        for item in batch:
            if isinstance(item, dict):
                sid = item.get("seg_id") or item.get("id") or item.get("segment_id")
                text = item.get("translation") or item.get("target") or item.get("zh")
                if sid and isinstance(text, str):
                    out[str(sid)] = text
        return out
    if isinstance(batch, dict):
        inner = batch.get("segments") or batch.get("translations") or batch.get("results")
        if isinstance(inner, (dict, list)):
            return _items(inner)
        out = {}
        for k, v in batch.items():
            if isinstance(v, str) and (str(k).startswith("S") or "-R" in str(k) or str(k).startswith("E")):
                out[str(k)] = v
            elif isinstance(v, dict):
                text = v.get("translation") or v.get("target") or v.get("zh")
                if isinstance(text, str):
                    out[str(k)] = text
        return out
    return {}


def main() -> int:
    ap = argparse.ArgumentParser(description="Merge a translation batch")
    ap.add_argument("--work", default="/app/work")
    ap.add_argument("--batch", required=True)
    ap.add_argument("--allow-overwrite", action="store_true")
    args = ap.parse_args()

    seg_path = os.path.join(args.work, "segments.json")
    with open(seg_path, encoding="utf-8") as fh:
        seg_doc = json.load(fh)
    known = {s["seg_id"] for s in seg_doc.get("segments", [])}
    batch = _read(args.batch, {})
    incoming = _items(batch)
    if not incoming:
        print(json.dumps({"ok": False, "error": "no seg_id -> translation pairs found"}, ensure_ascii=False))
        return 2
    unknown = sorted(set(incoming) - known)
    if unknown:
        print(json.dumps({"ok": False, "error": "unknown seg_id", "unknown": unknown[:20]},
                         ensure_ascii=False))
        return 2

    tr_path = os.path.join(args.work, "translations.json")
    doc = _read(tr_path, {"target_language": seg_doc.get("target_language", "zh-CN"),
                          "segments": {}})
    current = doc.get("segments") if isinstance(doc.get("segments"), dict) else {}
    replaced = 0
    for sid, text in incoming.items():
        if sid in current and current[sid] and not args.allow_overwrite:
            continue
        if sid in current and current[sid]:
            replaced += 1
        current[sid] = text.strip()
    doc["segments"] = current
    doc.setdefault("target_language", seg_doc.get("target_language", "zh-CN"))
    with open(tr_path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=2)
    remaining = [s["seg_id"] for s in seg_doc["segments"]
                 if s.get("translatable") and not current.get(s["seg_id"])]
    print(json.dumps({
        "ok": True,
        "added": len(incoming),
        "replaced": replaced,
        "translated_total": sum(1 for v in current.values() if v),
        "remaining_translatable": len(remaining),
        "next_missing": remaining[:10],
        "output": tr_path,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
