#!/usr/bin/env python3
"""Exercise repository decision discovery through the indexer CLI, offline."""
import json
import os
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np


class SentenceTransformer:
    def __init__(self, name):
        pass

    def encode(self, texts, **kwargs):
        return np.zeros((len(texts), 384), dtype=np.float32)


def test_decisions():
    with tempfile.TemporaryDirectory() as tmp:
        home = Path(tmp).resolve()
        repo = home / "project"
        db = home / "index.sqlite"
        config = home / "sources.yaml"
        config.write_text(json.dumps({"repos": [str(repo)]}), encoding="utf-8")
        for name in ("README.md", "DECISIONS.md", "sub/DECISIONS.md", "notes.md", "docs/guide.md"):
            path = repo / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("# Project\n\nUse a local queue for retrying failed jobs.\n", encoding="utf-8")
        target = repo / "DECISIONS.md"

        def rows():
            with closing(sqlite3.connect(db)) as conn:
                return sorted((Path(p).relative_to(repo).as_posix(), scope)
                              for p, scope in conn.execute("SELECT path, source_type FROM chunks"))

        env = dict(RAG_HOME=str(home), RAG_DB=str(db), RAG_SOURCES=str(config), RAG_CLIENT="none")
        with patch.dict(os.environ, env), patch.dict(sys.modules, {"sentence_transformers": sys.modules[__name__]}):
            for module in ("config", "indexer"):
                sys.modules.pop(module, None)  # Always load the temporary configuration.
            import indexer

            with patch.object(sys, "argv", ["indexer.py", "--no-code"]):
                assert indexer.main() == 0
            full = rows()
            target.write_text("# Decision\n\nUse a durable queue for retrying failed jobs.\n", encoding="utf-8")
            with patch.object(sys, "argv", ["indexer.py", "--incremental", str(target)]):
                assert indexer.main() == 0
            updated = rows()
            expected = [("DECISIONS.md", "adrs"), ("README.md", "repo-readme"), ("docs/guide.md", "repo-docs")]
            assert full == updated == expected, (full, updated)
            with closing(sqlite3.connect(db)) as conn:
                text, = conn.execute("SELECT text FROM chunks WHERE path=?", (str(target),)).fetchone()
                assert "durable" in text
            target.unlink()
            with patch.object(sys, "argv", ["indexer.py", "--incremental", str(target)]):
                assert indexer.main() == 0
            assert rows() == expected[1:]


if __name__ == "__main__":
    test_decisions()
    print("Repository decisions OK")
