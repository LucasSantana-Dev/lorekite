"""Score one isolated engine with the reference evaluator and capture its evidence."""
import hashlib
import json
import os
import sqlite3
import sys
from contextlib import closing
from pathlib import Path


def main(engine, corpus, dataset, output):
    sys.path.insert(0, str(engine / 'eval'))
    import run  # pinned run.py imports retrieval from the engine root

    def relative(path):
        return Path(path).resolve().relative_to(corpus).as_posix()

    chunks = []
    with closing(sqlite3.connect(os.environ['RAG_DB'])) as db:
        sql = ('SELECT id, path, source_type, start_line, end_line, text, embedding '
               'FROM chunks ORDER BY id')
        for row, path, scope, start, end, text, vector in db.execute(sql):
            chunks.append(dict(id=row, path=relative(path), scope=scope, start=start, end=end,
                               text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                               embedding_sha256=hashlib.sha256(vector).hexdigest()))
    if not chunks:
        raise ValueError('empty index')

    search = run.search
    scores = []

    def traced(*args, **kwargs):
        hits = search(*args, **kwargs)
        scores.append([dict(path=relative(h['path']), **{k: h[k] for k in
                       ('rank', 'start_line', 'end_line', 'cos', 'bm25', 'rrf')}) for h in hits])
        return hits

    run.search = traced
    run.display_path = relative
    cases = run.load(dataset)
    result = run.run(cases, top=5, rerank=False)
    if len(scores) != len(cases) or result['n'] != len(cases):
        raise ValueError('incomplete evaluation')
    result.update(chunks=chunks, scores=scores)
    output.write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main(*(Path(arg) for arg in sys.argv[1:]))
