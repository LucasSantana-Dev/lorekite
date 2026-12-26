#!/usr/bin/env python3
"""Diagnose retrieval-engine changes separately from changes to indexed code.

Compare two committed engine revisions against the SAME tracked-file corpus,
then evaluate the candidate engine against its own source tree. This is a
diagnostic, not a replacement for eval/check.sh or its regression threshold.
No git history, local edits, personal sources, or holdout set enter the corpus.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
METRICS = ("mrr", "hit@1", "hit@3", "hit@5")


def resolve_revision(repo: Path, ref: str) -> str:
    """Resolve a local revision once; no network, no moving ref mid-run."""
    return subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}"],
        text=True,
    ).strip()


def snapshot(repo: Path, sha: str, dest: Path) -> None:
    """Materialize tracked files only; fail on links/special archive entries."""
    dest.mkdir(parents=True)
    raw = subprocess.check_output(["git", "-C", str(repo), "archive", "--format=tar", sha])
    with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
        for member in archive:
            path = dest / member.name
            if not path.resolve().is_relative_to(dest.resolve()):
                raise ValueError(f"unsafe archive path: {member.name}")
            if member.isdir():
                path.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                path.parent.mkdir(parents=True, exist_ok=True)
                source = archive.extractfile(member)
                if source is None:
                    raise ValueError(f"missing archive file: {member.name}")
                with source, path.open("xb") as output:
                    shutil.copyfileobj(source, output)
            else:
                raise ValueError(f"unsupported archive entry: {member.name}")


def isolated_env(job: Path, corpus: Path, model: str, cache: Path) -> dict[str, str]:
    home = job / "home"
    rag = job / "rag"
    home.mkdir(parents=True)
    rag.mkdir()
    source = rag / "sources.yaml"
    # JSON is valid YAML, including on systems with special characters in paths.
    source.write_text(json.dumps({"repos": [str(corpus)], "sources": [], "clients": {}}), encoding="utf-8")
    env = {key: os.environ[key] for key in ("PATH", "SYSTEMROOT", "WINDIR", "TMP", "TEMP") if key in os.environ}
    env.update(
        HOME=str(home), USERPROFILE=str(home), XDG_CACHE_HOME=str(home / ".cache"),
        XDG_CONFIG_HOME=str(home / ".config"),
        RAG_HOME=str(rag), RAG_DB=str(rag / "index.sqlite"), RAG_SOURCES=str(source),
        RAG_MODEL=model, RAG_CLIENT="none",
        HF_HUB_CACHE=str(cache), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    return env


def run_case(
    job: Path, engine: Path, corpus: Path, evaluator: Path, dataset: Path, model: str, cache: Path,
) -> dict:
    # Freeze the evaluator along with the questions, even if candidate modifies
    # eval/run.py. Keep scripts under the engine root for its imports.
    engine_eval = engine / "eval"
    engine_eval.mkdir(exist_ok=True)
    for name in ("run.py", "case_quality.py"):
        shutil.copyfile(evaluator / name, engine_eval / name)
    env = isolated_env(job, corpus, model, cache)
    label = "paired-result"
    subprocess.run([sys.executable, str(engine / "indexer.py")], cwd=engine, env=env, check=True)
    subprocess.run(
        [sys.executable, str(engine_eval / "run.py"), "--dataset", str(dataset), "--label", label],
        cwd=engine, env=env, check=True,
    )
    result = json.loads((engine_eval / f"{label}.json").read_text(encoding="utf-8"))
    # run.py emits an absolute source path when corpus != engine. Strip the
    # known temporary corpus prefix so per-case diffs are machine-independent.
    for case in result["per_case"]:
        hit = case.get("top_hit")
        if hit:
            normalized = hit.replace("\\", "/")
            prefix = corpus.as_posix().rstrip("/") + "/"
            if normalized.startswith(prefix):
                case["top_hit"] = normalized[len(prefix):]
    return result


def compare(before: dict, after: dict) -> dict:
    key = lambda case: (case["query"], case["expect"], case["scope"])
    if [key(c) for c in before["per_case"]] != [key(c) for c in after["per_case"]]:
        raise ValueError("evaluation case sets differ; comparison is invalid")
    if before["n"] != after["n"] or before["n"] != len(before["per_case"]) or before["n"] == 0:
        raise ValueError("evaluation case counts differ or are empty; comparison is invalid")
    changed = [
        {"query": a["query"], "scope": a["scope"], "before_rank": a["hit_rank"], "after_rank": b["hit_rank"],
         "before_hit": a["top_hit"], "after_hit": b["top_hit"]}
        for a, b in zip(before["per_case"], after["per_case"]) if a != b
    ]
    return {
        "delta": {metric: round(after[metric] - before[metric], 3) for metric in METRICS},
        "changed_cases": changed,
    }


def dependency_versions() -> dict:
    packages = ("sentence-transformers", "transformers", "torch", "numpy", "rank-bm25", "PyYAML")
    versions = {}
    for package in packages:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return versions


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", required=True, help="local committed baseline revision")
    ap.add_argument("--candidate", required=True, help="local committed candidate revision")
    ap.add_argument("--model", default="intfloat/multilingual-e5-small",
                    help="cached model ID or absolute local model snapshot path (offline only)")
    ap.add_argument("--cache", type=Path, default=Path.home() / ".cache/huggingface/hub",
                    help="existing Hugging Face hub cache; no network access")
    ap.add_argument("--output", type=Path, required=True, help="new JSON report path")
    args = ap.parse_args()
    output = args.output.resolve()
    if output.exists():
        ap.error("--output already exists (report is never silently replaced)")
    base = resolve_revision(ROOT, args.base)
    candidate = resolve_revision(ROOT, args.candidate)
    cache = args.cache.expanduser().resolve()
    model_path = Path(args.model).expanduser()
    model = str(model_path.resolve()) if model_path.exists() else args.model
    with tempfile.TemporaryDirectory(prefix="sqlrecall-paired-") as tmp:
        root = Path(tmp).resolve()
        frozen = root / "frozen/sqlrecall"
        moving = root / "moving/sqlrecall"
        snapshot(ROOT, base, frozen)
        snapshot(ROOT, candidate, moving)
        dataset = frozen / "eval/dataset-public.jsonl"
        dataset_digest = hashlib.sha256(dataset.read_bytes()).hexdigest()

        results = {}
        for label, sha, corpus in (
            ("base_fixed", base, frozen),
            ("candidate_fixed", candidate, frozen),
            ("candidate_moving", candidate, moving),
        ):
            print(f"\n=== {label} ===", flush=True)
            job = root / label
            engine = job / "engine"
            snapshot(ROOT, sha, engine)
            results[label] = run_case(job, engine, corpus, frozen / "eval", dataset, model, cache)
        report = {
            "base_sha": base, "candidate_sha": candidate, "fixed_corpus_sha": base,
            "dataset_sha256": dataset_digest, "git_history_indexed": False,
            "model": Path(model).name if Path(model).is_absolute() else model,
            "python": sys.version.split()[0], "dependencies": dependency_versions(),
            "results": results,
            "engine_delta": compare(results["base_fixed"], results["candidate_fixed"]),
            "corpus_delta": compare(results["candidate_fixed"], results["candidate_moving"]),
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2)
        out.write("\n")
    for name in ("engine_delta", "corpus_delta"):
        print(f"{name}: {report[name]['delta']}; changed cases: {len(report[name]['changed_cases'])}")
    print(f"Diagnostic report written to {output}; run eval/check.sh separately for the standing gate.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
