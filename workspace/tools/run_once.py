#!/usr/bin/env python3
"""
Create one immutable workspace run from workspace/current.

The runner snapshots candidate code and input data, then executes the snapshot's
evaluation.py so every prediction file can be traced back to the exact code used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def resolve_repo_path(repo_root: Path, value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return repo_root / path


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_directory(path: Path) -> str:
    digest = hashlib.sha256()
    for file_path in sorted(p for p in path.rglob("*") if p.is_file()):
        relative = file_path.relative_to(path).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(hash_file(file_path).encode("ascii"))
        digest.update(b"\0")
    return digest.hexdigest()


def load_dataset(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected dataset list in {path}")
    return data


def snapshot_dataset(source: Path, destination: Path, limit: int | None) -> int:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if limit is None:
        shutil.copy2(source, destination)
        return len(load_dataset(destination))

    data = load_dataset(source)
    subset = data[:limit]
    with destination.open("w", encoding="utf-8") as f:
        json.dump(subset, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return len(subset)


def next_run_id(state: dict) -> tuple[int, str]:
    number = int(state.get("next_run_number") or 1)
    return number, f"run_{number:06d}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create and optionally execute one workspace run.")
    parser.add_argument("--config", default="workspace/config.json", help="Workspace config JSON path.")
    parser.add_argument("--state", default="workspace/state.json", help="Workspace state JSON path.")
    parser.add_argument("--dataset-path", default=None, help="Override dataset path from config.")
    parser.add_argument("--model", default=None, help="Override model from config.")
    parser.add_argument("--k", type=int, default=None, help="Override pass@k from config.")
    parser.add_argument("--limit", type=int, default=None, help="Use only the first N dataset records for this run.")
    parser.add_argument("--eval", action="store_true", help="Run official evaluation after successful inference.")
    parser.add_argument("--dry-run", action="store_true", help="Validate paths and print the planned run without creating it.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[2]
    config_path = resolve_repo_path(repo_root, args.config)
    state_path = resolve_repo_path(repo_root, args.state)

    config = load_json(config_path)
    state = load_json(state_path)

    candidate_dir = resolve_repo_path(repo_root, config["candidate_dir"])
    runs_dir = resolve_repo_path(repo_root, config["runs_dir"])
    dataset_path = resolve_repo_path(repo_root, args.dataset_path or config["dataset_path"])
    api_key_file = resolve_repo_path(repo_root, config["api_key_file"])

    if not candidate_dir.exists():
        raise FileNotFoundError(f"Candidate directory not found: {candidate_dir}")
    if not (candidate_dir / "evaluation.py").exists():
        raise FileNotFoundError(f"Candidate evaluation.py not found: {candidate_dir / 'evaluation.py'}")
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")
    if not api_key_file.exists():
        raise FileNotFoundError(f"API key file not found: {api_key_file}")

    run_number, run_id = next_run_id(state)
    run_dir = runs_dir / run_id
    model = args.model or config.get("model", "gpt5.5")
    k = args.k if args.k is not None else int(config.get("k", 1))

    plan = {
        "run_id": run_id,
        "run_dir": str(run_dir.relative_to(repo_root)),
        "candidate_dir": str(candidate_dir.relative_to(repo_root)),
        "dataset_path": str(dataset_path.relative_to(repo_root)),
        "model": model,
        "k": k,
        "limit": args.limit,
    }
    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0

    if run_dir.exists():
        raise FileExistsError(f"Run directory already exists: {run_dir}")

    code_snapshot = run_dir / "code_snapshot"
    inputs_dir = run_dir / "inputs"
    outputs_dir = run_dir / "outputs"
    traces_dir = run_dir / "traces"
    logs_dir = run_dir / "logs"
    eval_dir = run_dir / "eval"

    for directory in [inputs_dir, outputs_dir, traces_dir, logs_dir, eval_dir]:
        directory.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        candidate_dir,
        code_snapshot,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )

    dataset_snapshot = inputs_dir / "dataset.json"
    dataset_count = snapshot_dataset(dataset_path, dataset_snapshot, args.limit)

    predictions_path = outputs_dir / "predictions.jsonl"
    runner_log = logs_dir / "runner.log"
    evaluation_log = logs_dir / "evaluation.log"
    error_log = logs_dir / "errors.log"

    command = [
        sys.executable,
        str(code_snapshot / "evaluation.py"),
        "--model",
        model,
        "--api-key-file",
        str(api_key_file),
        "--k",
        str(k),
        "--temperature",
        str(config.get("temperature", 0.6)),
        "--top-p",
        str(config.get("top_p", 0.95)),
        "--max-tokens",
        str(config.get("max_tokens", 16384)),
        "--request-timeout",
        str(config.get("request_timeout", 600)),
        "--max-retries",
        str(config.get("max_retries", 3)),
        "--data-path",
        str(dataset_snapshot),
        "--predictions-path",
        str(predictions_path),
        "--traces-dir",
        str(traces_dir),
        "--run-id",
        run_id,
        "--log-file",
        str(evaluation_log),
    ]

    manifest = {
        "run_id": run_id,
        "iteration": run_number,
        "created_at": utc_now(),
        "started_at": None,
        "finished_at": None,
        "status": "prepared",
        "code_snapshot": str(code_snapshot.relative_to(repo_root)),
        "code_snapshot_hash": hash_directory(code_snapshot),
        "dataset": str(dataset_snapshot.relative_to(repo_root)),
        "dataset_hash": hash_file(dataset_snapshot),
        "dataset_count": dataset_count,
        "predictions": str(predictions_path.relative_to(repo_root)),
        "traces_dir": str(traces_dir.relative_to(repo_root)),
        "logs": {
            "runner": str(runner_log.relative_to(repo_root)),
            "evaluation": str(evaluation_log.relative_to(repo_root)),
            "errors": str(error_log.relative_to(repo_root)),
        },
        "eval_dir": str(eval_dir.relative_to(repo_root)),
        "parameters": {
            "model": model,
            "k": k,
            "temperature": config.get("temperature", 0.6),
            "top_p": config.get("top_p", 0.95),
            "max_tokens": config.get("max_tokens", 16384),
            "request_timeout": config.get("request_timeout", 600),
            "max_retries": config.get("max_retries", 3),
            "limit": args.limit,
        },
        "command": command,
        "return_code": None,
    }
    manifest_path = run_dir / "manifest.json"
    write_json(manifest_path, manifest)

    manifest["status"] = "running"
    manifest["started_at"] = utc_now()
    write_json(manifest_path, manifest)

    with runner_log.open("w", encoding="utf-8") as stdout, error_log.open("w", encoding="utf-8") as stderr:
        process = subprocess.run(command, cwd=repo_root, stdout=stdout, stderr=stderr, check=False)

    manifest["finished_at"] = utc_now()
    manifest["return_code"] = process.returncode
    manifest["status"] = "completed" if process.returncode == 0 else "failed"
    write_json(manifest_path, manifest)

    eval_return_code = 0
    if process.returncode == 0 and args.eval:
        eval_command = [
            sys.executable,
            str(repo_root / "workspace" / "tools" / "eval_once.py"),
            "--run-id",
            run_id,
        ]
        eval_return_code = subprocess.run(eval_command, cwd=repo_root, check=False).returncode

    state["current_iteration"] = run_number
    state["latest_run_id"] = run_id
    state["next_run_number"] = run_number + 1
    write_json(state_path, state)

    print(f"{run_id} {manifest['status']}: {run_dir.relative_to(repo_root)}")
    return process.returncode or eval_return_code


if __name__ == "__main__":
    raise SystemExit(main())
