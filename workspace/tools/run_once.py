#!/usr/bin/env python3
"""
Create one immutable workspace run from a candidate code directory.

The runner snapshots candidate code and input data, then executes the snapshot's
evaluation.py so every prediction file can be traced back to the exact code used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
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


def configured_best_dir(config: dict) -> str:
    value = config.get("best_dir") or config.get("candidate_dir")
    if not value:
        raise KeyError("Workspace config must define best_dir.")
    return value


def configured_evaluation_python(config: dict, repo_root: Path) -> Path:
    value = config.get("evaluation_python")
    if not value:
        return Path(sys.executable)
    path = resolve_repo_path(repo_root, value)
    if not path.exists():
        raise FileNotFoundError(f"Configured evaluation_python not found: {path}")
    return path


def display_path(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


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


def build_evaluation_env(
    config: dict,
    repo_root: Path,
    dense_workers: int | None = None,
    dense_torch_threads: int | None = None,
) -> dict[str, str]:
    env = os.environ.copy()

    api_key_env = str(config.get("api_key_env") or "").strip()
    if api_key_env and env.get(api_key_env):
        env["OPENAI_API_KEY"] = env[api_key_env]
    base_url = str(config.get("base_url") or config.get("api_base_url") or "").strip()
    if base_url:
        env["OPENAI_BASE_URL"] = base_url

    rag_index_dir = resolve_repo_path(repo_root, config.get("rag_index_dir", "rag/index_17books"))
    bge_m3_dir = resolve_repo_path(repo_root, config.get("bge_m3_dir", "bge-m3"))
    rag_env_system_python = repo_root / ".rag_env_system" / "bin" / "python3"
    rag_env_python = repo_root / ".rag_env" / "bin" / "python3"
    if rag_index_dir.exists():
        env.setdefault("SCI_OPTIMIZER_RAG_INDEX_DIR", str(rag_index_dir))
    if bge_m3_dir.exists():
        env.setdefault("SCI_OPTIMIZER_BGE_M3_DIR", str(bge_m3_dir))
    if rag_env_system_python.exists():
        env.setdefault("SCI_OPTIMIZER_RAG_ENV_SYSTEM_PYTHON", str(rag_env_system_python))
    if rag_env_python.exists():
        env.setdefault("SCI_OPTIMIZER_RAG_ENV_PYTHON", str(rag_env_python))
    if dense_workers is not None:
        env.setdefault("SCI_OPTIMIZER_DENSE_WORKERS", str(dense_workers))
    if dense_torch_threads is not None:
        env.setdefault("SCI_OPTIMIZER_DENSE_TORCH_THREADS", str(dense_torch_threads))
        for env_name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env.setdefault(env_name, str(dense_torch_threads))
    return env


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


def has_nonempty_answer(record: dict) -> bool:
    answers = record.get("llm_answer")
    return isinstance(answers, list) and any(str(answer).strip() for answer in answers)


def nonempty_answer_count(record: dict) -> int:
    answers = record.get("llm_answer")
    if not isinstance(answers, list):
        return 0
    return sum(1 for answer in answers if str(answer).strip())


def dataset_indices(dataset_path: Path) -> list:
    indices = []
    for row_number, item in enumerate(load_dataset(dataset_path), start=1):
        indices.append(item.get("id", row_number))
    return indices


def read_prediction_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def prediction_quality(path: Path, expected_count: int, k: int, expected_indices: list | None = None) -> dict:
    expected_set = set(expected_indices) if expected_indices is not None else None
    quality = {
        "path": str(path),
        "status": "missing",
        "expected_rows": expected_count,
        "prediction_rows": 0,
        "unique_index_count": 0,
        "duplicate_index_count": 0,
        "missing_row_count": expected_count,
        "unexpected_row_count": 0,
        "empty_answer_count": None,
        "short_answer_count": None,
        "incomplete_count": None,
        "missing_indices": [],
        "unexpected_indices": [],
        "empty_answer_indices": [],
        "short_answer_indices": [],
        "duplicate_indices": [],
        "complete": False,
    }
    if not path.exists():
        return quality

    rows = []
    try:
        rows = read_prediction_rows(path)
    except (OSError, json.JSONDecodeError) as exc:
        quality["status"] = "unreadable"
        quality["error"] = str(exc)
        return quality

    seen = set()
    seen_expected = set()
    duplicates = []
    unexpected_indices = []
    empty_indices = []
    short_indices = []
    for row_number, row in enumerate(rows, start=1):
        index = row.get("index", row_number)
        if index in seen:
            duplicates.append(index)
        seen.add(index)
        if expected_set is not None and index not in expected_set:
            unexpected_indices.append(index)
        else:
            seen_expected.add(index)
        answer_count = nonempty_answer_count(row)
        if answer_count == 0:
            empty_indices.append(index)
        elif answer_count < k:
            short_indices.append(index)

    if expected_set is None:
        missing_indices = []
        missing_count = max(0, expected_count - len(rows))
    else:
        missing_indices = [index for index in expected_indices if index not in seen_expected]
        missing_count = len(missing_indices)
    incomplete_count = (
        missing_count
        + len(empty_indices)
        + len(short_indices)
        + len(duplicates)
        + len(unexpected_indices)
    )
    quality.update(
        {
            "status": "completed",
            "prediction_rows": len(rows),
            "unique_index_count": len(seen),
            "duplicate_index_count": len(duplicates),
            "missing_row_count": missing_count,
            "unexpected_row_count": len(unexpected_indices),
            "empty_answer_count": len(empty_indices),
            "short_answer_count": len(short_indices),
            "incomplete_count": incomplete_count,
            "missing_indices": missing_indices[:100],
            "unexpected_indices": unexpected_indices[:100],
            "empty_answer_indices": empty_indices[:100],
            "short_answer_indices": short_indices[:100],
            "duplicate_indices": duplicates[:100],
            "complete": incomplete_count == 0
            and len(rows) == expected_count
            and (expected_set is None or seen_expected == expected_set),
        }
    )
    return quality


def rewrite_valid_predictions(path: Path, expected_indices: list, k: int) -> dict:
    expected_order = {index: order for order, index in enumerate(expected_indices)}
    expected_set = set(expected_indices)
    rows = read_prediction_rows(path)
    retained = {}
    removed = []

    for row_number, row in enumerate(rows, start=1):
        index = row.get("index", row_number)
        answer_count = nonempty_answer_count(row)
        reason = None
        if index not in expected_set:
            reason = "unexpected_index"
        elif answer_count == 0:
            reason = "empty_answer"
        elif answer_count < k:
            reason = "short_answer"
        elif index in retained:
            reason = "duplicate_index"

        if reason:
            removed.append({"row_number": row_number, "index": index, "reason": reason})
            continue
        retained[index] = row

    if removed:
        with path.open("w", encoding="utf-8") as f:
            for index, row in sorted(retained.items(), key=lambda item: expected_order[item[0]]):
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    missing_after_cleanup = [index for index in expected_indices if index not in retained]
    return {
        "retained_rows": len(retained),
        "removed_rows": len(removed),
        "removed": removed[:100],
        "missing_after_cleanup_count": len(missing_after_cleanup),
        "missing_after_cleanup_indices": missing_after_cleanup[:100],
    }


def command_with_workers(command: list[str], workers: int) -> list[str]:
    updated = list(command)
    try:
        workers_index = updated.index("--workers") + 1
    except ValueError as exc:
        raise ValueError("Evaluation command is missing --workers") from exc
    updated[workers_index] = str(workers)
    return updated


def run_evaluation_command(
    *,
    command: list[str],
    repo_root: Path,
    env: dict[str, str],
    runner_log: Path,
    error_log: Path,
    mode: str,
    attempt_label: str | None = None,
) -> subprocess.CompletedProcess:
    with runner_log.open(mode, encoding="utf-8") as stdout, error_log.open(mode, encoding="utf-8") as stderr:
        if attempt_label:
            header = f"\n\n--- {attempt_label} ---\n"
            stdout.write(header)
            stdout.flush()
            stderr.write(header)
            stderr.flush()
        return subprocess.run(command, cwd=repo_root, env=env, stdout=stdout, stderr=stderr, check=False)


def next_run_id(state: dict, runs_dir: Path) -> tuple[int, str]:
    number = int(state.get("next_run_number") or 1)
    while True:
        run_id = f"run_{number:06d}"
        if not (runs_dir / run_id).exists():
            return number, run_id
        number += 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create and optionally execute one workspace run.")
    parser.add_argument("--config", default="workspace/config.json", help="Workspace config JSON path.")
    parser.add_argument("--state", default="workspace/state.json", help="Workspace state JSON path.")
    parser.add_argument("--candidate-dir", default=None, help="Override candidate code directory; defaults to config best_dir.")
    parser.add_argument("--dataset-path", default=None, help="Override dataset path from config.")
    parser.add_argument("--model", default=None, help="Override model from config.")
    parser.add_argument("--k", type=int, default=None, help="Override pass@k from config.")
    parser.add_argument("--workers", type=int, default=None, help="Override concurrent API worker count from config.")
    parser.add_argument("--dense-workers", type=int, default=None, help="Override concurrent local BGE-M3 rerank worker count from config.")
    parser.add_argument("--dense-torch-threads", type=int, default=None, help="Override torch intra-op threads for local BGE-M3 rerank from config.")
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

    candidate_dir = resolve_repo_path(repo_root, args.candidate_dir or configured_best_dir(config))
    runs_dir = resolve_repo_path(repo_root, config["runs_dir"])
    dataset_path = resolve_repo_path(repo_root, args.dataset_path or config["dataset_path"])
    api_key_file = resolve_repo_path(repo_root, config["api_key_file"])

    if not candidate_dir.exists():
        raise FileNotFoundError(f"Candidate directory not found: {candidate_dir}")
    if not (candidate_dir / "evaluation.py").exists():
        raise FileNotFoundError(f"Candidate evaluation.py not found: {candidate_dir / 'evaluation.py'}")
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")
    if not api_key_file.exists() and not os.environ.get(str(config.get("api_key_env") or "")):
        raise FileNotFoundError(f"API key file not found: {api_key_file}")

    evaluation_python = configured_evaluation_python(config, repo_root)
    model = args.model or config.get("model", "gpt5.5")
    k = args.k if args.k is not None else int(config.get("k", 1))
    workers = args.workers if args.workers is not None else int(config.get("workers", 8))
    dense_workers = args.dense_workers if args.dense_workers is not None else int(config.get("dense_workers", 4))
    dense_torch_threads = (
        args.dense_torch_threads
        if args.dense_torch_threads is not None
        else int(config.get("dense_torch_threads", 8))
    )
    if workers < 1:
        raise ValueError("--workers must be >= 1")
    if dense_workers < 1:
        raise ValueError("--dense-workers must be >= 1")
    if dense_torch_threads < 1:
        raise ValueError("--dense-torch-threads must be >= 1")
    run_number, run_id = next_run_id(state, runs_dir)
    run_dir = runs_dir / run_id

    plan = {
        "run_id": run_id,
        "run_dir": display_path(run_dir, repo_root),
        "candidate_dir": display_path(candidate_dir, repo_root),
        "dataset_path": display_path(dataset_path, repo_root),
        "evaluation_python": display_path(evaluation_python, repo_root),
        "model": model,
        "k": k,
        "workers": workers,
        "dense_workers": dense_workers,
        "dense_torch_threads": dense_torch_threads,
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
    expected_indices = dataset_indices(dataset_snapshot)

    predictions_path = outputs_dir / "predictions.jsonl"
    runner_log = logs_dir / "runner.log"
    evaluation_log = logs_dir / "evaluation.log"
    error_log = logs_dir / "errors.log"

    command = [
        str(evaluation_python),
        str(code_snapshot / "evaluation.py"),
        "--model",
        model,
        "--api-key-file",
        str(api_key_file),
        "--k",
        str(k),
        "--temperature",
        str(config.get("temperature", 0.0)),
        "--top-p",
        str(config.get("top_p", 0.95)),
        "--max-tokens",
        str(config.get("max_tokens", 16384)),
        "--request-timeout",
        str(config.get("request_timeout", 600)),
        "--max-retries",
        str(config.get("max_retries", 3)),
        "--workers",
        str(workers),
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
        "code_snapshot": display_path(code_snapshot, repo_root),
        "candidate_dir": display_path(candidate_dir, repo_root),
        "code_snapshot_hash": hash_directory(code_snapshot),
        "dataset": display_path(dataset_snapshot, repo_root),
        "dataset_hash": hash_file(dataset_snapshot),
        "dataset_count": dataset_count,
        "predictions": display_path(predictions_path, repo_root),
        "traces_dir": display_path(traces_dir, repo_root),
        "logs": {
            "runner": display_path(runner_log, repo_root),
            "evaluation": display_path(evaluation_log, repo_root),
            "errors": display_path(error_log, repo_root),
        },
        "eval_dir": display_path(eval_dir, repo_root),
        "parameters": {
            "model": model,
            "k": k,
            "temperature": config.get("temperature", 0.0),
            "top_p": config.get("top_p", 0.95),
            "max_tokens": config.get("max_tokens", 16384),
            "request_timeout": config.get("request_timeout", 600),
            "max_retries": config.get("max_retries", 3),
            "workers": workers,
            "dense_workers": dense_workers,
            "dense_torch_threads": dense_torch_threads,
            "limit": args.limit,
            "evaluation_python": display_path(evaluation_python, repo_root),
        },
        "command": command,
        "return_code": None,
    }
    manifest_path = run_dir / "manifest.json"
    write_json(manifest_path, manifest)

    manifest["status"] = "running"
    manifest["started_at"] = utc_now()
    write_json(manifest_path, manifest)

    evaluation_env = build_evaluation_env(config, repo_root, dense_workers, dense_torch_threads)
    evaluation_attempts = []
    process = run_evaluation_command(
        command=command,
        repo_root=repo_root,
        env=evaluation_env,
        runner_log=runner_log,
        error_log=error_log,
        mode="w",
    )
    evaluation_attempts.append(
        {
            "attempt": 1,
            "kind": "initial",
            "started_at": manifest["started_at"],
            "finished_at": utc_now(),
            "workers": workers,
            "return_code": process.returncode,
            "command": command,
        }
    )

    run_return_code = process.returncode
    evaluation_return_code = process.returncode
    quality = None
    fail_on_incomplete_predictions = bool(config.get("fail_on_incomplete_predictions", True))
    repair_enabled = bool(config.get("repair_incomplete_predictions", True))
    repair_max_rounds = int(config.get("prediction_repair_max_rounds", 20))
    if repair_max_rounds < 0:
        raise ValueError("prediction_repair_max_rounds must be >= 0")
    repair_history = []
    if process.returncode == 0:
        quality = prediction_quality(predictions_path, dataset_count, k, expected_indices)
        manifest["prediction_quality"] = quality
        manifest["evaluation_attempts"] = evaluation_attempts
        write_json(manifest_path, manifest)

        repair_round = 0
        repair_workers = workers
        while repair_enabled and not quality["complete"] and repair_round < repair_max_rounds:
            repair_round += 1
            cleanup = rewrite_valid_predictions(predictions_path, expected_indices, k)
            repair_workers = max(1, repair_workers // 2) if repair_workers > 1 else 1
            repair_command = command_with_workers(command, repair_workers)
            repair_record = {
                "round": repair_round,
                "started_at": utc_now(),
                "finished_at": None,
                "workers": repair_workers,
                "quality_before": quality,
                "cleanup": cleanup,
                "command": repair_command,
                "return_code": None,
                "quality_after": None,
            }
            repair_history.append(repair_record)
            manifest["prediction_repair"] = {
                "enabled": True,
                "max_rounds": repair_max_rounds,
                "rounds": repair_history,
                "status": "running",
            }
            write_json(manifest_path, manifest)

            process = run_evaluation_command(
                command=repair_command,
                repo_root=repo_root,
                env=evaluation_env,
                runner_log=runner_log,
                error_log=error_log,
                mode="a",
                attempt_label=f"prediction repair round {repair_round} workers={repair_workers}",
            )
            evaluation_return_code = process.returncode
            evaluation_attempts.append(
                {
                    "attempt": len(evaluation_attempts) + 1,
                    "kind": "prediction_repair",
                    "repair_round": repair_round,
                    "started_at": repair_record["started_at"],
                    "finished_at": utc_now(),
                    "workers": repair_workers,
                    "return_code": process.returncode,
                    "command": repair_command,
                }
            )
            repair_record["finished_at"] = evaluation_attempts[-1]["finished_at"]
            repair_record["return_code"] = process.returncode
            if process.returncode != 0:
                run_return_code = process.returncode
                repair_record["quality_after"] = None
                manifest["prediction_repair"]["status"] = "failed_subprocess"
                break

            quality = prediction_quality(predictions_path, dataset_count, k, expected_indices)
            repair_record["quality_after"] = quality
            manifest["prediction_quality"] = quality
            manifest["evaluation_attempts"] = evaluation_attempts
            manifest["prediction_repair"]["status"] = "completed" if quality["complete"] else "running"
            write_json(manifest_path, manifest)

        if repair_enabled and repair_history:
            manifest.setdefault("prediction_repair", {})["status"] = (
                "completed" if quality and quality["complete"] else manifest["prediction_repair"].get("status", "exhausted")
            )
            if quality and not quality["complete"] and manifest["prediction_repair"]["status"] == "running":
                manifest["prediction_repair"]["status"] = "exhausted"

        if fail_on_incomplete_predictions and run_return_code == 0 and not quality["complete"]:
            run_return_code = 3
            manifest["failure_reason"] = "incomplete_predictions"
            message = (
                "Incomplete predictions remain after repair attempts. "
                f"rows={quality['prediction_rows']}/{quality['expected_rows']} "
                f"empty={quality['empty_answer_count']} "
                f"short={quality['short_answer_count']} "
                f"duplicates={quality['duplicate_index_count']}"
            )
            print(message, file=sys.stderr)
    else:
        manifest["prediction_quality"] = None
        manifest["evaluation_attempts"] = evaluation_attempts

    manifest["finished_at"] = utc_now()
    manifest["return_code"] = run_return_code
    manifest["evaluation_return_code"] = evaluation_return_code
    manifest["status"] = "completed" if run_return_code == 0 else "failed"
    write_json(manifest_path, manifest)

    eval_return_code = 0
    if run_return_code == 0 and args.eval:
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

    print(f"{run_id} {manifest['status']}: {display_path(run_dir, repo_root)}")
    return run_return_code or eval_return_code


if __name__ == "__main__":
    raise SystemExit(main())
