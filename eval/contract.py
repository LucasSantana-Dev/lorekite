"""Compare two engines on each of two identical-input pairs, offline."""
import argparse
import hashlib
import json
import math
import re
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from pair_inputs import ROOT, compare, dependency_versions, isolated_env, resolve_revision, snapshot

# Main at proposal time. Advance only through a separate policy review.
REFERENCE = '9c5b02858c4e5dfb8cfea05a8197c07be453c216'
MODEL = 'intfloat/multilingual-e5-small'
REVISION = '614241f622f53c4eeff9890bdc4f31cfecc418b3'
MODEL_FILES = [
    'config.json', 'modules.json', 'model.safetensors', 'sentence_bert_config.json',
    'special_tokens_map.json', 'tokenizer.json', 'tokenizer_config.json', '1_Pooling/config.json',
]
DATASET = 'eval/dataset-public.jsonl'
HISTORY = 'eval/baseline-public-train.json'


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            sha.update(block)
    return sha.hexdigest()


def manifest(folder):
    return {p.relative_to(folder).as_posix(): digest(p)
            for p in sorted(folder.rglob('*')) if p.is_file()}


def regressions(delta):
    return [key for key, value in delta.items() if value < -0.05]


def measure(job, engine, corpus, reference, model):
    for name in ('run.py', 'case_quality.py'):
        shutil.copyfile(reference / 'eval' / name, engine / 'eval' / name)
    env = isolated_env(job, corpus, str(model), job / 'cache')
    env.update(PYTHONHASHSEED='0', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
               OPENBLAS_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false',
               CUDA_VISIBLE_DEVICES='', PYTHONNOUSERSITE='1')
    output = job / 'result.json'
    subprocess.run([sys.executable, engine / 'indexer.py'], cwd=engine, env=env, check=True)
    subprocess.run([sys.executable, Path(__file__).with_name('trace_contract.py').resolve(),
                    engine, corpus, reference / DATASET, output], cwd=engine, env=env, check=True)
    return json.loads(output.read_text(encoding='utf-8'))


BLOCKING = ('fixed', 'moving', 'base_floor', 'candidate_floor')


def validate_result(history, result, sources):
    compare(history, result)  # question, target and scope in reference order
    index = {}
    last = 0
    for chunk in result['chunks']:
        if chunk['path'] not in sources or chunk['id'] <= last:
            raise ValueError('invalid ordered chunk manifest')
        last = chunk['id']
        for key in ('text_sha256', 'embedding_sha256'):
            if not re.fullmatch('[0-9a-f]{64}', chunk[key]):
                raise ValueError('invalid chunk digest')
        index.setdefault(chunk['scope'], set()).add((chunk['path'], chunk['start'], chunk['end']))
    cases = result['per_case']
    if len(result['scores']) != len(cases):
        raise ValueError('incomplete scores')
    for case, hits in zip(cases, result['scores']):
        targets = case['expect'] if isinstance(case['expect'], list) else [case['expect']]
        available = index.get(case['scope'], set())
        # Alternatives are OR. Match whole path components so not-target.txt
        # cannot stand in for target.txt. Never require a top-five hit here.
        if not any(path == t or path.endswith('/' + t) for path, _, _ in available for t in targets):
            raise ValueError(f"unindexed target in {case['scope']}: {targets}")
        if not hits:
            raise ValueError(f"no search results for {case['query']}")
        if len(hits) != min(5, len(available)):
            raise ValueError('incomplete ranking')
        for rank, hit in enumerate(hits, 1):
            key = (hit['path'], hit['start_line'], hit['end_line'])
            if key not in available or hit['rank'] != rank or not all(
                    math.isfinite(hit[field]) for field in ('cos', 'bm25', 'rrf')):
                raise ValueError('invalid ranked evidence')
        # Match the pinned evaluator's substring scoring, independent of coverage.
        expected_rank = next((h['rank'] for h in hits if any(t in h['path'] for t in targets)), None)
        if case['hit_rank'] != expected_rank or case['top_hit'] != f"{hits[0]['path']}:{hits[0]['start_line']}":
            raise ValueError('case and ranking disagree')

    def check_metrics(group, rows):
        ranks = [row['hit_rank'] for row in rows]
        n = len(ranks)
        scores = {f'hit@{k}': round(sum(1 for r in ranks if r and r <= k) / n, 3) for k in (1, 3, 5)}
        scores['mrr'] = round(sum(1 / r for r in ranks if r) / n, 3)
        if group['n'] != n or any(group[k] != v for k, v in scores.items()):
            raise ValueError('metrics and ranks disagree')

    check_metrics(result, cases)
    for scope in {c['scope'] for c in cases}:
        check_metrics(result['by_scope'][scope], [c for c in cases if c['scope'] == scope])


def comparisons(history, results):
    pairs = {
        'fixed': (results['base_fixed'], results['candidate_fixed']),
        'moving': (results['base_moving'], results['candidate_moving']),
        'base_floor': (history, results['base_fixed']),
        'candidate_floor': (history, results['candidate_fixed']),
        'corpus_delta': (results['candidate_fixed'], results['candidate_moving']),
        'rolling': (history, results['candidate_moving']),
    }
    checks = {key: compare(*pair) for key, pair in pairs.items()}
    for key in (*BLOCKING, 'rolling'):
        checks[key]['regressions'] = regressions(checks[key]['delta'])
    return checks


def rolling_result(report):
    return {k: v for k, v in report['results']['candidate_moving'].items() if k not in ('chunks', 'scores')}


def verify(repo, base, candidate, output, rolling):
    """Re-open both files and check against the actual Git archives before upload."""
    report = json.loads(output.read_text(encoding='utf-8'))
    if json.loads(rolling.read_text(encoding='utf-8')) != rolling_result(report):
        raise ValueError('inconsistent rolling report')
    if (report['base'], report['candidate'], report['tolerance_pp']) != (base, candidate, 5):
        raise ValueError('incorrect revisions or tolerance')
    with tempfile.TemporaryDirectory() as tmp:
        for scope, sha in [('fixed', base), ('moving', candidate)]:
            folder = Path(tmp) / scope
            snapshot(repo, sha, folder)
            files = manifest(folder)
            if files != report['sources'][scope]:
                raise ValueError('source manifest mismatch')
            if scope == 'fixed':
                history = json.loads((folder / HISTORY).read_text(encoding='utf-8'))
            for side in ('base', 'candidate'):
                validate_result(history, report['results'][side + '_' + scope], files)
    for key, check in comparisons(history, report['results']).items():
        if report[key] != check:
            raise ValueError(f'inconsistent {key} comparison')
    return report


def evaluate(repo, base, candidate, model, output, rolling=None):
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(prefix='sqlrecall-contract-') as tmp:
        root = Path(tmp).resolve()
        corpora = {key: root / key / 'sqlrecall' for key in ('fixed', 'moving')}
        fixed = corpora['fixed']
        snapshot(repo, base, fixed)
        snapshot(repo, candidate, corpora['moving'])
        sources = {k: manifest(v) for k, v in corpora.items()}
        for path in (DATASET, HISTORY):
            if sources['fixed'][path] != sources['moving'].get(path):
                raise ValueError(f'changed dataset or historical reference: {path}')
        history = json.loads((fixed / HISTORY).read_text(encoding='utf-8'))
        results = {}
        report = dict(base=base, candidate=candidate, sources=sources, results=results,
                      python=sys.version, system=platform.platform(), dependencies=dependency_versions(),
                      model=MODEL, revision=REVISION, model_files=manifest(model), tolerance_pp=5)
        for scope, corpus in corpora.items():
            for side, sha in [('base', base), ('candidate', candidate)]:
                name = f'{side}_{scope}'
                job = root / name
                engine = job / 'engine'
                snapshot(repo, sha, engine)
                print(f'=== {name} ===', flush=True)
                result = measure(job, engine, corpus, fixed, model)
                if any(manifest(folder) != sources[key] for key, folder in corpora.items()):
                    raise ValueError('input files changed during evaluation')
                validate_result(history, result, sources[scope])
                results[name] = result
        report.update(comparisons(history, results))
        if manifest(model) != report['model_files']:
            raise ValueError('model changed during evaluation')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as out:
        json.dump(report, out, indent=2, allow_nan=False)
    if rolling is not None:
        with rolling.open('x', encoding='utf-8') as out:
            json.dump(rolling_result(report), out, indent=2, allow_nan=False)
    for name, result in results.items():
        print(name, {key: result[key] for key in ('n', 'hit@1', 'hit@3', 'hit@5', 'mrr')})
    for key in (*BLOCKING, 'corpus_delta', 'rolling'):
        print(key, report[key]['delta'], 'regressions', report[key].get('regressions', []))
    return int(any(report[key]['regressions'] for key in BLOCKING))


def model_snapshot(*, local_files_only=True):
    # Request exactly the same files on cache fill and offline validation.
    # Unfiltered reads require unrelated upstream evaluation data on newer hubs.
    from huggingface_hub import snapshot_download
    model = Path(snapshot_download(MODEL, revision=REVISION, allow_patterns=MODEL_FILES,
                                   local_files_only=local_files_only)).resolve()
    for name in MODEL_FILES:
        if not (model / name).is_file():
            raise FileNotFoundError(f'incomplete model snapshot: {name}')
    return model


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--candidate', default='HEAD')
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--rolling', type=Path)
    ap.add_argument('--verify', action='store_true', help='check previously generated evidence without inference')
    args = ap.parse_args()
    base, candidate = resolve_revision(ROOT, REFERENCE), resolve_revision(ROOT, args.candidate)
    if args.verify:
        if args.rolling is None:
            ap.error('--verify requires --rolling')
        report = verify(ROOT, base, candidate, args.output, args.rolling)
        if report['model_files'] != manifest(model_snapshot()):
            raise ValueError('model manifest mismatch')
        if report['rolling']['regressions']:
            print('::warning::Historical rolling regression: ' + ', '.join(report['rolling']['regressions']))
        return 0
    model = model_snapshot()
    if digest(model / 'model.safetensors') != '1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477':
        raise ValueError('unexpected embedding weights')
    return evaluate(ROOT, base, candidate, model, args.output.resolve(), args.rolling)


if __name__ == '__main__':
    sys.exit(main())
