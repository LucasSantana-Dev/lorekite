"""Offline controls with a real git history and the frozen evaluator."""
import json
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import contract

ROOT = Path(__file__).resolve().parent.parent
INDEX = """
import os, sqlite3, json
from pathlib import Path
root = Path(json.loads(Path(os.environ["RAG_SOURCES"]).read_text())["repos"][0])
with sqlite3.connect(os.environ["RAG_DB"]) as db:
    db.execute('CREATE TABLE chunks(id INTEGER PRIMARY KEY, path, source_type, start_line, end_line, text, embedding)')
    for file in sorted(root.glob('*.txt')):
        db.execute("INSERT INTO chunks VALUES(NULL,?,'code',1,1,?,?)",
                   (str(file), file.read_text(), b'vector'))
"""
ENGINE = """
import os, sqlite3
def search(query, top, **kwargs):
    with sqlite3.connect(os.environ["RAG_DB"]) as db:
        rows = db.execute("SELECT path,text FROM chunks").fetchall()
    ranked = sorted(rows, key=lambda row: (-row[1].count(query), row[0]))
    return [dict(path=p, start_line=1, end_line=1, rank=i, rrf=text.count(query), cos=0, bm25=text.count(query))
            for i, (p, text) in enumerate(ranked[:top], 1)]
"""


class Contract(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.repo = self.root / 'repo'
        self.repo.mkdir()
        self.git('init', '-q')
        self.git('config', 'user.name', 'Fixture')
        self.git('config', 'user.email', 'fixture@example.invalid')
        self.git('config', 'commit.gpgsign', 'false')
        (self.repo / 'eval').mkdir()
        for name in ['run.py', 'case_quality.py']:
            shutil.copyfile(ROOT / 'eval' / name, self.repo / 'eval' / name)
        self.write('indexer.py', INDEX)
        self.write('config.py', 'CURATED_REPOS = []')
        self.write('retrieval.py', ENGINE)
        self.write('target.txt', 'blue blue')
        self.write('other.txt', 'blue')
        self.write('eval/dataset-public.jsonl', json.dumps(dict(
            query='blue', expect_scope='code', expect_path_contains='target.txt')))
        self.write('eval/baseline-public-train.json', json.dumps(dict(
            n=1, mrr=1, **{'hit@1': 1, 'hit@3': 1, 'hit@5': 1},
            per_case=[dict(query='blue', scope='code', expect='target.txt', hit_rank=1,
                           top_hit='target.txt:1')])))
        (self.root / 'model').mkdir()
        self.base = self.commit('seed')
        self.write('added.txt', 'blue blue blue')
        self.write('eval/run.py', 'raise RuntimeError("candidate evaluator leaked")')
        self.write('indexer.py', INDEX.replace("sorted(root.glob('*.txt'))",
                                               "sorted(root.glob('*.txt'), reverse=True)"))
        self.extra = self.commit('new competitor and reversed insertion')
        self.write('retrieval.py', ENGINE.replace('-row[1]', 'row[1]'))
        self.broken = self.commit('incorrect ascending relevance')

    def write(self, name, text):
        (self.repo / name).write_text(text, encoding='utf-8')

    def git(self, *args):
        return subprocess.check_output(['git', '-C', str(self.repo), *args], text=True).strip()

    def commit(self, label):
        self.git('add', '.')
        self.git('commit', '-qm', label)
        return self.git('rev-parse', 'HEAD')

    def test_controls(self):
        for sha, expected in [(self.extra, 0), (self.broken, 1)]:
            out = self.root / (sha + '.json')
            status = contract.evaluate(self.repo, self.base, sha, self.root / "model", out)
            self.assertEqual(status, expected)
            r = json.loads(out.read_text())
            self.assertEqual(r['results']['base_fixed']['scores'][0][0]['bm25'], 2)
            if not expected:
                self.assertEqual(r['corpus_delta']['delta']['hit@1'], -1)
                for label in ['fixed', 'moving']:
                    self.assertEqual(r[label]['delta']['hit@1'], 0)
                self.assertNotEqual(r['results']['base_fixed']['chunks'],
                                    r['results']['candidate_fixed']['chunks'])
            else:
                self.assertIn('hit@1', r['fixed']['regressions'])

    def test_regression_only_on_moving_corpus(self):
        self.write('retrieval.py', ENGINE.replace(
            '    return [dict', '    if len(rows) > 2: return []\n    return [dict'))
        sha = self.commit('drop all results on larger input')
        with self.assertRaisesRegex(ValueError, 'no search results'):
            contract.evaluate(self.repo, self.base, sha, self.root / 'model', self.root / 'empty.json')
        self.write('retrieval.py', ENGINE.replace(
            '    return [dict', '    if len(rows) > 2: ranked = [ranked[0], ranked[2], ranked[1]]\n    return [dict'))
        sha = self.commit('demote target on larger input')
        out = self.root / 'moving.json'
        self.assertEqual(contract.evaluate(self.repo, self.base, sha, self.root / 'model', out), 1)
        report = json.loads(out.read_text())
        self.assertEqual(report['fixed']['regressions'], [])
        self.assertIn('mrr', report['moving']['regressions'])

    def test_input_mutation_fails_closed(self):
        self.write('indexer.py', INDEX + "\n(root / 'target.txt').write_text('changed')\n")
        sha = self.commit('mutate corpus during index build')
        with self.assertRaisesRegex(ValueError, 'input files changed'):
            contract.evaluate(self.repo, self.base, sha, self.root / 'model', self.root / 'bad.json')

    def test_model_cache_contract(self):
        from huggingface_hub import snapshot_download
        model = self.root / 'model'
        with patch('huggingface_hub.snapshot_download', autospec=snapshot_download,
                   return_value=str(model)) as download:
            with self.assertRaises(FileNotFoundError):
                contract.model_snapshot()
            for name in contract.MODEL_FILES:
                (model / name).parent.mkdir(exist_ok=True)
                (model / name).write_bytes(b'test')
            contract.model_snapshot(local_files_only=False)
            warm = download.call_args.kwargs
            contract.model_snapshot()
            offline = download.call_args.kwargs
            self.assertTrue(offline['local_files_only'])
            self.assertFalse(warm['local_files_only'])
            self.assertEqual(warm['allow_patterns'], offline['allow_patterns'])
            self.assertIn('model.safetensors', offline['allow_patterns'])
            self.assertNotIn('.eval_results/unused.yaml', offline['allow_patterns'])

    def test_both_engines_missing_target(self):
        self.write('retrieval.py', ENGINE)
        (self.repo / 'target.txt').rename(self.repo / 'not-target.txt')
        sha = self.commit('remove target but leave a suffix collision')
        with self.assertRaisesRegex(ValueError, 'unindexed target'):
            contract.evaluate(self.repo, self.base, sha, self.root / 'model', self.root / 'missing.json')

    def test_wrong_scope_and_outside_top_five(self):
        self.write('retrieval.py', ENGINE)
        for i in range(4):
            self.write(f'competitor{i}.txt', 'blue blue blue')
        sha = self.commit('five stronger competitors')
        out = self.root / 'outside.json'
        self.assertEqual(contract.evaluate(self.repo, self.base, sha, self.root / 'model', out), 0)
        r = json.loads(out.read_text())
        result = r['results']['candidate_moving']
        self.assertIsNone(result['per_case'][0]['hit_rank'])
        next(c for c in result['chunks'] if c['path'] == 'target.txt')['scope'] = 'other'
        with self.assertRaisesRegex(ValueError, 'unindexed target'):
            contract.validate_result(json.loads((self.repo / contract.HISTORY).read_text()),
                                     result, r['sources']['moving'])

    def test_partial_answers(self):
        dataset = self.repo / contract.DATASET
        question = json.loads(dataset.read_text())
        self.write(contract.DATASET, dataset.read_text() + '\n' + json.dumps(dict(question, query='red')))
        history = json.loads((self.repo / contract.HISTORY).read_text())
        history['per_case'].append(dict(history['per_case'][0], query='red'))
        history['n'] = 2
        self.write(contract.HISTORY, json.dumps(history))
        self.write('eval/run.py', (ROOT / 'eval/run.py').read_text())
        self.write('retrieval.py', ENGINE.replace('    return [dict',
                   '    if query == "red": return []\n    return [dict'))
        sha = self.commit('return no results for one of two queries')
        with self.assertRaisesRegex(ValueError, 'no search results'):
            contract.evaluate(self.repo, sha, sha, self.root / 'model', self.root / 'partial.json')

    def test_shared_degradation(self):
        # Same broken engine on both sides. Relative comparisons alone both pass.
        self.write('eval/run.py', (ROOT / 'eval/run.py').read_text())
        (self.repo / 'added.txt').unlink()
        sha = self.commit('shared regression')
        out = self.root / 'shared.json'
        self.assertEqual(contract.evaluate(self.repo, sha, sha, self.root / 'model', out), 1)
        r = json.loads(out.read_text())
        for key in ('fixed', 'moving'):
            self.assertFalse(r[key]['regressions'])
        for key in ('base_floor', 'candidate_floor'):
            self.assertIn('hit@1', r[key]['regressions'])

    def test_artifacts(self):
        out = self.root / 'contract-report.json'
        rolling = self.root / 'rolling.json'
        contract.evaluate(self.repo, self.base, self.extra, self.root / 'model', out, rolling)
        def check():
            return contract.verify(self.repo, self.base, self.extra, out, rolling)

        check()
        good = out.read_bytes()
        for target in ('sources', 'chunks', 'scores', 'per_case', 'mrr'):
            r = json.loads(good)
            if target == 'sources':
                r[target]['fixed'] = {}
            elif target == 'mrr':
                r['results']['base_fixed'][target] = 0
            else:
                r['results']['base_fixed'][target] = []
            out.write_text(json.dumps(r))
            with self.subTest(target=target), self.assertRaises(ValueError):
                check()
        out.write_bytes(good)
        rolling.write_text('{}')
        with self.assertRaisesRegex(ValueError, 'rolling'):
            check()
        rolling.unlink()
        with self.assertRaises(FileNotFoundError):
            check()

    def test_boundary(self):
        self.assertEqual(contract.regressions({'hit@1': -0.05}), [])
        self.assertEqual(contract.regressions({'hit@1': -0.051}), ['hit@1'])

    def test_mutated_question_set_rejected(self):
        self.write('eval/dataset-public.jsonl', '')
        sha = self.commit('drop questions')
        with self.assertRaisesRegex(ValueError, 'dataset'):
            contract.evaluate(self.repo, self.base, sha, self.root / 'model', self.root / 'bad.json')


if __name__ == '__main__':
    unittest.main()
