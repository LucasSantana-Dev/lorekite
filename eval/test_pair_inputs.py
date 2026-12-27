#!/usr/bin/env python3
"""Offline tests for paired diagnostic orchestration, no models required."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pair_inputs as paired


class PairedTest(unittest.TestCase):
    def test_isolated_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "test: corpus"
            injected = {"RAG_HOME": "/private", "RAG_DB": "/private/db", "RAG_SOURCES": "/private/sources",
                        "RAG_QLOG": "on", "RAG_EVAL_EXCLUDE_SYMBOL_LOOKUP": "1",
                        "HF_TOKEN": "not-forwarded", "PYTHONPATH": "/private/py"}
            with patch.dict(os.environ, injected):
                env = paired.isolated_env(root / "job", corpus, "offline-model", root / "cache")
            self.assertEqual(env["HF_HUB_OFFLINE"], "1")
            self.assertEqual(env["RAG_CLIENT"], "none")
            self.assertEqual(Path(env["RAG_HOME"]), root / "job/rag")
            self.assertEqual(Path(env["RAG_DB"]), root / "job/rag/index.sqlite")
            self.assertEqual(json.loads(Path(env["RAG_SOURCES"]).read_text()),
                             {"repos": [str(corpus)], "sources": [], "clients": {}})
            for key in ("RAG_QLOG", "RAG_EVAL_EXCLUDE_SYMBOL_LOOKUP", "HF_TOKEN", "PYTHONPATH"):
                self.assertNotIn(key, env)

    def test_compare_rejects_mismatched_cases(self):
        before = {"n": 1, "per_case": [{"query": "a", "scope": "code", "expect": "x"}]}
        after = {"n": 1, "per_case": [{"query": "b", "scope": "code", "expect": "x"}]}
        with self.assertRaisesRegex(ValueError, "case sets differ"):
            paired.compare(before, after)


if __name__ == "__main__":
    unittest.main()
