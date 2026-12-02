#!/usr/bin/env python3
"""End-to-end checks for the translation workflow on the synthetic sample case."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import assemble  # noqa: E402
import glossary  # noqa: E402
import merge_batch  # noqa: E402
import prepare  # noqa: E402

SAMPLE = os.path.join(ROOT, "tests", "sample_case")


class WorkflowTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="pdf-translator-test-")
        self.input = os.path.join(self.tmp, "input")
        self.work = os.path.join(self.tmp, "work")
        self.out = os.path.join(self.tmp, "out")
        shutil.copytree(SAMPLE, self.input)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _prepare(self, with_translations: bool = True) -> dict:
        summary = prepare.prepare(self.input, self.work)
        self.assertGreaterEqual(summary["segments"], 60)
        self.assertGreaterEqual(summary["translatable"], 35)
        if with_translations:
            shutil.copyfile(os.path.join(self.input, "glossary.csv"),
                            os.path.join(self.work, "glossary.csv"))
            shutil.copyfile(os.path.join(self.input, "translations.json"),
                            os.path.join(self.work, "translations.json"))
            glossary.build(self.work)
        return summary

    def test_sample_translation_is_complete_and_consistent(self) -> None:
        summary = self._prepare()
        result = assemble.assemble(self.input, self.work, self.out)
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["case_id"], "translate-sample-001")
        self.assertEqual(result["qa"]["summary"]["untranslated"], 0)
        self.assertEqual(result["qa"]["summary"]["term_consistency"], 1.0)
        self.assertEqual(result["qa"]["summary"]["segments_with_flags"], 0)
        self.assertTrue(os.path.isfile(os.path.join(self.out, "result.json")))
        self.assertTrue(os.path.isfile(os.path.join(self.out, "bilingual.md")))
        self.assertTrue(os.path.isfile(os.path.join(self.out, "qa_report.json")))
        self.assertEqual(summary["case_id"], "translate-sample-001")

    def test_contract_fields_are_resolved(self) -> None:
        self._prepare()
        result = assemble.assemble(self.input, self.work, self.out)
        for field in ("case_id", "status", "target_language", "translated_title",
                      "translated_abstract", "bilingual_paragraphs", "tables",
                      "glossary", "qa"):
            self.assertIn(field, result)
        self.assertTrue(result["translated_title"])
        self.assertTrue(result["translated_abstract"])
        self.assertGreaterEqual(len(result["bilingual_paragraphs"]), 60)

    def test_missing_translation_is_reported_not_faked(self) -> None:
        self._prepare(with_translations=False)
        result = assemble.assemble(self.input, self.work, self.out)
        self.assertEqual(result["status"], "failed")
        self.assertGreater(result["qa"]["summary"]["untranslated"], 0)
        self.assertTrue(result["untranslated"])

    def test_merge_rejects_unknown_segment(self) -> None:
        self._prepare(with_translations=False)
        batch = os.path.join(self.tmp, "batch.json")
        with open(batch, "w", encoding="utf-8") as fh:
            json.dump({"segments": {"S999": "不存在"}}, fh, ensure_ascii=False)
        proc = subprocess.run(
            [sys.executable, os.path.join(ROOT, "scripts", "merge_batch.py"),
             "--work", self.work, "--batch", batch],
            capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
        self.assertIn("unknown seg_id", proc.stdout)

    def test_bilingual_markdown_keeps_source_and_translation(self) -> None:
        self._prepare()
        assemble.assemble(self.input, self.work, self.out)
        with open(os.path.join(self.out, "bilingual.md"), encoding="utf-8") as fh:
            md = fh.read()
        self.assertIn("Reading Order and Table Structure", md)
        self.assertIn("多栏科研 PDF 中的阅读顺序与表格结构", md)
        self.assertIn("**原文**", md)
        self.assertIn("**译文**", md)


if __name__ == "__main__":
    unittest.main(verbosity=2)
