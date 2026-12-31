"""Offline search contract for a fixed SQLite corpus in opposite insertion orders."""
import os
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np


class RankingTies(unittest.TestCase):
    def compare_orders(self, rows, query="quartz", hybrid=True, symbols=None, require=None):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sources = root / "sources.yaml"
            sources.write_text("repos: []\n")
            env = dict(RAG_HOME=tmp, RAG_SOURCES=str(sources), RAG_DB=str(root / "index.sqlite"),
                       RAG_CLIENT="none", RAG_QLOG="off", RAG_HYBRID=str(int(hybrid)))
            with patch.dict(os.environ, env, clear=True), patch.dict(sys.modules):
                for module in ("config", "indexer", "retrieval"):
                    sys.modules.pop(module, None)
                import indexer
                import retrieval

                scope = "code" if symbols else "adrs"

                def search(name, docs):
                    db = root / name
                    with closing(sqlite3.connect(db)) as conn:
                        conn.executescript(indexer.SCHEMA)
                        for path, text, cosine in docs:
                            vec = np.zeros(retrieval.DIM, dtype=np.float32)
                            vec[:2] = cosine, np.sqrt(1 - cosine**2)
                            conn.execute("""INSERT INTO chunks
                                (source_type, repo, path, symbol, start_line, end_line, text, file_sha, mtime, embedding)
                                VALUES (?, 'demo', ?, ?, 1, 1, ?, 'fixture', 1, ?)""",
                                         (scope, path, (symbols or {}).get(path), text, vec.tobytes()))
                        conn.commit()
                    with patch.object(retrieval, "query_dbs", return_value=[db]), \
                         patch.object(retrieval, "_get_model") as model:
                        model.return_value.encode.return_value = np.eye(1, retrieval.DIM, dtype=np.float32)
                        hits = retrieval.search(query, scope_types=[scope], scope_repos=["all"], rerank=False,
                                                require=require)
                    return [(h["path"], h["rrf"], h["bm25"]) for h in hits]

                forward = search("forward.sqlite", rows)
                backward = search("backward.sqlite", reversed(rows))
                self.assertEqual(forward, backward)
                return forward
    def test_required_term(self):
        rows = [(str(i), "recover via PostBoxPlus", .95) for i in range(100)]
        rows.append(("manual", "Guia do PostBox.", .1))
        for hybrid in (True, False):
            hits = self.compare_orders(rows, "Como recuperar?", hybrid, require="postbox")
            self.assertEqual([h[0] for h in hits], ["manual"])
            self.assertEqual(self.compare_orders(rows, hybrid=hybrid, require="absent"), [])

    def test_required_snippet(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules), \
                patch.dict(os.environ, {"RAG_HOME": tmp}, clear=True):
            for module in ("config", "retrieval"):
                sys.modules.pop(module, None)
            import retrieval
            text = "ordinary " * 100 + "AÇÃO!" + " ordinary" * 100
            window = retrieval.snippet(text, "ordinary", 32, require="ação")
            self.assertIn("AÇÃO", window)
            self.assertLessEqual(len(window), 32)
            for invalid in ("", "a b", ".*", True, "a" * 257):
                with self.assertRaises(ValueError):
                    retrieval.search("ordinary", require=invalid)

    def test_literal_lookup(self):
        for query, literal in [
            ("forge reset --keep-keys", "forge reset --keep-keys"),
            ("Where is `kit sync --force-local` documented?", "kit sync --force-local"),
            ("count(tasks) >= 3", "count(tasks) >= 3"),
            ("forge reset project", "`forge reset project`"),
            ("forge reset", "`forge reset project`"),
        ]:
            with self.subTest(query=query):
                docs = [("guide", " ".join(query.replace("`", "").split()[::-1]), 1),
                        ("target", "intro " * 140 + literal, .2),
                        ("a", "lake", .6), ("b", "hill", .5)]
                self.assertEqual(self.compare_orders(docs, query)[0][0], "target")
                self.assertEqual(self.compare_orders(docs, query, hybrid=False)[0][0], "guide")

    def test_literal_boundary(self):
        docs = [("guide", "deploy instructions dry run", 1),
                ("wrong", "intro " * 140 + "deploy --dry-runner", .2), ("a", "lake", .1), ("b", "hill", .1)]
        self.assertEqual(self.compare_orders(docs, "deploy --dry-run")[0][0], "guide")

    def test_snippet(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules), patch.dict(
            os.environ, {"RAG_HOME": tmp, "RAG_CLIENT": "none"}, clear=True
        ):
            import retrieval
        for query, literal in [
            ("count(tasks) >= 3", "count(tasks) >= 3"),
            ("Qual a condição de duplicidade de namespaces?", "if len(namespaces) > 1:"),
            ("Where is `kit sync --force-local` documented?", "kit sync --force-local"),
        ]:
            text = "prévia " * 130 + literal + " 🐈" * 150
            snippet = retrieval.snippet(text, query, 90)
            self.assertIn(literal, snippet)
            self.assertLessEqual(len(snippet), 90)
            self.assertIn(snippet.strip("…"), text)
        self.assertEqual(retrieval.snippet("abcdef", "absent", 4), "abc…")
        self.assertEqual(retrieval.snippet("abcdef", "anything", 0), "")


    def test_manual_evidence_windows(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules), patch.dict(
            os.environ, {"RAG_HOME": tmp, "RAG_CLIENT": "none"}, clear=True
        ):
            import retrieval
        for cap in (80, 400, 500):
            cmd = "river check --config staging --dry-run"
            text = "x" * (cap - 20) + "\n" + cmd + "\n" + "y" * cap
            with self.subTest(cap=cap, kind="command"):
                shown = retrieval.snippet(text, "river check", cap)
                self.assertIn(cmd, shown)
                self.assertLessEqual(len(shown), cap)
                self.assertEqual(retrieval.snippet(text, "river check", cap, exact_only=True), text[:cap])
            with self.subTest(cap=cap, kind="section"):
                text = "Configuration guide\n" + "z" * cap + "\nCache purge schedule: Sunday\n" + "w" * cap
                q = "Which configuration controls the purge schedule?"
                shown = retrieval.snippet(text, q, cap)
                self.assertIn("Cache purge schedule: Sunday", shown)
                self.assertLessEqual(len(shown), cap)
                self.assertEqual(retrieval.snippet(text, q, cap, exact_only=True), text[:cap])

    def test_symbol_intent(self):
        # The guide wins both signals. Only a lookup should prefer the definition.
        for name in ("rotate", "archive"):
            docs = [("guide", f"{name} keys {name} keys {name} keys", 1),
                    ("definition", f"def {name}(): return old_records", .4),
                    ("a", "wood", .3), ("b", "iron", .2), ("c", "lime", .1)]
            for query in (f"how do we {name} keys", f"{name.title()} keys safely"):
                with self.subTest(query=query):
                    control = self.compare_orders(docs, query, symbols={"definition": "unrelated"})
                    hits = self.compare_orders(docs, query, symbols={"definition": name})
                    self.assertEqual(control[0][0], "guide")
                    scores = {path: bm for path, _, bm in hits}
                    self.assertGreater(scores["guide"], scores["definition"])
                    self.assertEqual(hits[0][0], "guide")
            for query in (name, f"call {name}()", f"where is {name} defined",
                          f"explain `{name}`", f"the {name} function", f"module.{name}",
                          f"definition of {name}", f"function {name}"):
                with self.subTest(query=query):
                    hits = self.compare_orders(docs, query, symbols={"definition": name})
                    self.assertEqual(hits[0][0], "definition")
                    self.assertGreater(hits[0][1], 1 / 61 + 1.5 / 61)

    def test_code_shaped_symbols_in_prose(self):
        for name in ("rotate_keys", "rotateKeys"):
            docs = [("guide", "keys", 1), ("definition", f"def {name}(): pass", .4)]
            hits = self.compare_orders(docs, f"explain {name} behavior", symbols={"definition": name})
            self.assertEqual(hits[0][0], "definition")
            self.assertGreater(hits[0][1], 1 / 61 + 1.5 / 61)

    def test_no_lexical_matches(self):
        hits = self.compare_orders([("z", "storage", 1), ("a", "policy", 0)])
        self.assertEqual([h[2] for h in hits], [0, 0])
        self.assertEqual(hits[0][0], "z")

    def test_positive_lexical_tie(self):
        hits = self.compare_orders([("z", "quartz", 1), ("a", "quartz", .8),
                                    ("b", "wood", .6), ("c", "iron", .4), ("d", "lime", 0)])
        self.assertEqual(hits[0][0], "z")
        self.assertGreater(hits[0][2], 0)
        self.assertEqual(hits[0][2], hits[1][2])

    def test_tie_across_fusion_window(self):
        rows = [(f"doc-{i:03}", "storage", i / 100) for i in range(101)]
        hits = self.compare_orders(rows)
        self.assertEqual([h[0] for h in hits], [f"doc-{i:03}" for i in range(100, 95, -1)])

    def test_cosine_tie(self):
        hits = self.compare_orders([("a", "storage", 1), ("z", "quartz", 1), ("b", "wood", 0)])
        self.assertEqual(hits[0][0], "z")

    def test_both_tied(self):
        for hybrid in (True, False):
            with self.subTest(hybrid=hybrid):
                self.compare_orders([("z", "storage", 1), ("a", "storage", 1)], hybrid=hybrid)

    def test_distinct_scores_keep_weighted_ranks(self):
        docs = [("a", "quartz " * 5, .8), ("b", "wood " * 4, 1),
                ("c", "iron " * 3, .6), ("d", "lime " * 2, .4), ("e", "glass", 0)]
        hits = self.compare_orders(docs, "quartz wood iron lime glass")
        self.assertEqual(len({h[2] for h in hits}), 5)
        self.assertEqual(hits[0][:2], ("a", round(1 / 62 + 1.5 / 61, 4)))
        self.assertEqual(hits[1][:2], ("b", round(1 / 61 + 1.5 / 62, 4)))
        # A genuine change in lexical evidence should still change the winner.
        self.assertEqual(self.compare_orders(docs, "wood iron lime glass")[0][0], "b")


if __name__ == "__main__":
    unittest.main()
