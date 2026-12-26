"""Compare two engines on each of two identical-input pairs, offline."""
import argparse
import hashlib
import json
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


def evaluate(repo, base, candidate, model, output):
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
                compare(history, result)  # validate every expected question, scope and target
                if not any(result['scores']):
                    raise ValueError('no search results')
                results[name] = result
            pair = compare(results['base_' + scope], results['candidate_' + scope])
            pair['regressions'] = regressions(pair['delta'])
            report[scope] = pair
        report['corpus_delta'] = compare(results['candidate_fixed'], results['candidate_moving'])
        report['rolling'] = compare(history, results['candidate_moving'])
        report['rolling']['regressions'] = regressions(report['rolling']['delta'])
        if manifest(model) != report['model_files']:
            raise ValueError('model changed during evaluation')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as out:
        json.dump(report, out, indent=2, allow_nan=False)
    for name, result in results.items():
        print(name, {key: result[key] for key in ('n', 'hit@1', 'hit@3', 'hit@5', 'mrr')})
    for key in ('fixed', 'moving', 'corpus_delta', 'rolling'):
        print(key, report[key]['delta'], 'regressions', report[key].get('regressions', []))
    if report['rolling']['regressions']:
        print('::warning::Historical rolling regression: ' + ', '.join(report['rolling']['regressions']))
    return int(bool(report['fixed']['regressions'] or report['moving']['regressions']))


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
    args = ap.parse_args()
    model = model_snapshot()
    if digest(model / 'model.safetensors') != '1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477':
        raise ValueError('unexpected embedding weights')
    return evaluate(ROOT, resolve_revision(ROOT, REFERENCE),
                    resolve_revision(ROOT, args.candidate), model, args.output.resolve())


if __name__ == '__main__':
    sys.exit(main())
