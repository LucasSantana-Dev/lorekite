#!/usr/bin/env python3
"""Offline tests for paired diagnostic orchestration, no models required."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import paired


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

    def test_real_git_snapshots_and_three_way_runner(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "repo"
            repo.mkdir()
            def git(*args):
                return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()
            git("init", "--quiet")
            git("config", "user.name", "Fixture")
            git("config", "user.email", "fixture@example.invalid")
            git("config", "commit.gpgsign", "false")
            (repo / "eval").mkdir()
            (repo / "knowledge.py").write_text("frozen", encoding="utf-8")
            (repo / "indexer.py").write_text(
                """
import os, json
from pathlib import Path
source = json.loads(Path(os.environ['RAG_SOURCES']).read_text())
corpus = Path(source['repos'][0])
assert not (corpus / '.git').exists()
assert not (corpus / 'untracked-secret.txt').exists()
assert not (corpus / 'eval/paired-result.json').exists()
Path(os.environ['RAG_HOME'], 'fixture.json').write_text(json.dumps({
    'corpus': str(corpus), 'value': (corpus / 'knowledge.py').read_text()
}))
""", encoding="utf-8")
            (repo / "eval/run.py").write_text(
                """
import os, json
from pathlib import Path
import argparse
ap = argparse.ArgumentParser()
ap.add_argument('--dataset')
ap.add_argument('--label')
args = ap.parse_args()
assert Path(args.dataset).read_text() == 'frozen questions'
state = json.loads(Path(os.environ['RAG_HOME'], 'fixture.json').read_text())
hit = state['value'] == 'frozen'
score = 1.0 if hit else 0.0
result = dict(n=1, mrr=score, **{'hit@1': score, 'hit@3': score, 'hit@5': score})
result['per_case'] = [dict(query='fixture', scope='code', expect='knowledge.py',
    hit_rank=1 if hit else None, top_hit=str(Path(state['corpus'], 'knowledge.py')) + ':1')]
Path(__file__).with_name(args.label + '.json').write_text(json.dumps(result))
""", encoding="utf-8")
            (repo / "eval/case_quality.py").write_text("# fixture", encoding="utf-8")
            (repo / "eval/dataset-public.jsonl").write_text("frozen questions", encoding="utf-8")
            git("add", ".")
            git("commit", "-m", "base", "--quiet")
            base = git("rev-parse", "HEAD")
            (repo / "knowledge.py").write_text("moving", encoding="utf-8")
            (repo / "eval/run.py").write_text("raise AssertionError('candidate evaluator leaked')", encoding="utf-8")
            (repo / "eval/dataset-public.jsonl").write_text("changed questions", encoding="utf-8")
            git("add", ".")
            git("commit", "-m", "candidate", "--quiet")
            candidate = git("rev-parse", "HEAD")
            (repo / "knowledge.py").write_text("dirty worktree", encoding="utf-8")
            (repo / "untracked-secret.txt").write_text("synthetic private fixture", encoding="utf-8")
            report = root / "result.json"
            argv = ["paired.py", "--base", base, "--candidate", candidate, "--model", "fixture",
                    "--cache", str(root / "cache"), "--output", str(report)]
            with patch.object(paired, "ROOT", repo), patch.object(sys, "argv", argv):
                self.assertEqual(paired.main(), 0)
            result = json.loads(report.read_text())
            self.assertEqual(result["base_sha"], base)
            self.assertEqual(result["candidate_sha"], candidate)
            self.assertEqual(result["engine_delta"]["changed_cases"], [])
            self.assertEqual(result["engine_delta"]["delta"]["hit@1"], 0)
            self.assertEqual(result["corpus_delta"]["delta"]["hit@1"], -1)
            self.assertEqual(result["results"]["candidate_fixed"]["per_case"][0]["top_hit"], "knowledge.py:1")
            self.assertEqual((repo / "knowledge.py").read_text(), "dirty worktree")

if __name__ == "__main__":
    unittest.main()
