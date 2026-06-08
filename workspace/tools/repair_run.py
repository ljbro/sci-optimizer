#!/usr/bin/env python3
"""Repair incomplete predictions for an existing workspace run."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from run_once import (
    build_evaluation_env,
    command_with_workers,
    dataset_indices,
    display_path,
    load_json,
    prediction_quality,
    resolve_repo_path,
    rewrite_valid_predictions,
    run_evaluation_command,
    utc_now,
    write_json,
)


def command_with_log_file(command: list[str], log_file: Path) -> list[str]:
    updated = list(command)
    try:
        log_index = updated.index("--log-file") + 1
    except ValueError:
        updated.extend(["--log-file", str(log_file)])
    else:
        updated[log_index] = str(log_file)
    return updated


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Repair one existing workspace run in place.")
    parser.add_argument("--run-id", required=True, help="Run id under workspace/runs.")
    parser.add_argument("--config", default="workspace/config.json", help="Workspace config JSON path.")
    parser.add_argument("--state", default="workspace/state.json", help="Workspace state JSON path.")
    parser.add_argument("--workers", type=int, default=None, help="Override repair API workers.")
    parser.add_argument("--eval", action="store_true", help="Run official eval after predictions are complete.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.workers is not None and args.workers < 1:
        raise ValueError("--workers must be >= 1")

    repo_root = Path(__file__).resolve().parents[2]
    config_path = resolve_repo_path(repo_root, args.config)
    state_path = resolve_repo_path(repo_root, args.state)
    config = load_json(config_path)
    state = load_json(state_path)

    runs_dir = resolve_repo_path(repo_root, config["runs_dir"])
    run_dir = runs_dir / args.run_id
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Run manifest not found: {manifest_path}")

    manifest = load_json(manifest_path)
    dataset_path = resolve_repo_path(repo_root, manifest["dataset"])
    predictions_path = resolve_repo_path(repo_root, manifest["predictions"])
    runner_log = run_dir / "logs" / "runner.log"
    error_log = run_dir / "logs" / "errors.log"
    repair_log = run_dir / "logs" / f"evaluation_repair_{utc_now().replace(':', '').replace('+', '_')}.log"

    k = int((manifest.get("parameters") or {}).get("k", config.get("k", 1)))
    expected_indices = dataset_indices(dataset_path)
    dataset_count = int(manifest.get("dataset_count") or len(expected_indices))
    dense_workers = int((manifest.get("parameters") or {}).get("dense_workers", config.get("dense_workers", 4)))
    dense_torch_threads = int(
        (manifest.get("parameters") or {}).get("dense_torch_threads", config.get("dense_torch_threads", 8))
    )

    quality_before = prediction_quality(predictions_path, dataset_count, k, expected_indices)
    manifest["prediction_quality"] = quality_before
    if quality_before["complete"]:
        manifest["status"] = "completed"
        manifest["finished_at"] = manifest.get("finished_at") or utc_now()
        manifest["return_code"] = 0
        write_json(manifest_path, manifest)
    else:
        cleanup = rewrite_valid_predictions(predictions_path, expected_indices, k)
        quality_after_cleanup = prediction_quality(predictions_path, dataset_count, k, expected_indices)

        repair_block = manifest.setdefault(
            "prediction_repair",
            {
                "enabled": True,
                "max_rounds": config.get("prediction_repair_max_rounds", 20),
                "rounds": [],
                "status": "running",
            },
        )
        rounds = repair_block.setdefault("rounds", [])
        for record in rounds:
            if record.get("return_code") is None:
                record["return_code"] = -15
                record["finished_at"] = record.get("finished_at") or utc_now()
                record["status"] = "interrupted"

        workers = args.workers or max(1, min(int(config.get("workers", 8)), 4))
        command = command_with_workers(manifest["command"], workers)
        command = command_with_log_file(command, repair_log)
        repair_record = {
            "round": len(rounds) + 1,
            "started_at": utc_now(),
            "finished_at": None,
            "workers": workers,
            "quality_before": quality_before,
            "cleanup": cleanup,
            "quality_after_cleanup": quality_after_cleanup,
            "command": command,
            "return_code": None,
            "quality_after": None,
        }
        rounds.append(repair_record)
        repair_block["status"] = "running"
        manifest["status"] = "running"
        manifest.setdefault("evaluation_attempts", []).append(
            {
                "attempt": len(manifest.get("evaluation_attempts") or []) + 1,
                "kind": "prediction_repair_resume",
                "started_at": repair_record["started_at"],
                "finished_at": None,
                "workers": workers,
                "return_code": None,
                "command": command,
            }
        )
        write_json(manifest_path, manifest)

        env = build_evaluation_env(config, repo_root, dense_workers, dense_torch_threads)
        process = run_evaluation_command(
            command=command,
            repo_root=repo_root,
            env=env,
            runner_log=runner_log,
            error_log=error_log,
            mode="a",
            attempt_label=f"prediction repair resume workers={workers}",
        )
        finished_at = utc_now()
        quality_after = prediction_quality(predictions_path, dataset_count, k, expected_indices)
        repair_record["finished_at"] = finished_at
        repair_record["return_code"] = process.returncode
        repair_record["quality_after"] = quality_after
        manifest["prediction_quality"] = quality_after
        if manifest.get("evaluation_attempts"):
            manifest["evaluation_attempts"][-1]["finished_at"] = finished_at
            manifest["evaluation_attempts"][-1]["return_code"] = process.returncode

        if process.returncode == 0 and quality_after["complete"]:
            manifest["status"] = "completed"
            manifest["return_code"] = 0
            manifest["evaluation_return_code"] = 0
            repair_block["status"] = "completed"
        else:
            manifest["status"] = "failed"
            manifest["return_code"] = process.returncode or 3
            manifest["evaluation_return_code"] = process.returncode
            repair_block["status"] = "failed" if process.returncode else "incomplete"
            if not quality_after["complete"]:
                manifest["failure_reason"] = "incomplete_predictions"

        manifest["finished_at"] = finished_at
        write_json(manifest_path, manifest)

    if manifest.get("status") == "completed":
        state["current_iteration"] = int(str(args.run_id).rsplit("_", 1)[-1])
        state["latest_run_id"] = args.run_id
        state["next_run_number"] = max(int(state.get("next_run_number") or 1), state["current_iteration"] + 1)
        write_json(state_path, state)

    if manifest.get("status") == "completed" and args.eval:
        eval_command = [
            sys.executable,
            str(repo_root / "workspace" / "tools" / "eval_once.py"),
            "--run-id",
            args.run_id,
        ]
        eval_return_code = subprocess.run(eval_command, cwd=repo_root, check=False).returncode
        if eval_return_code != 0:
            return eval_return_code

    quality = manifest.get("prediction_quality") or {}
    print(
        f"{args.run_id} repair {manifest.get('status')}: "
        f"rows={quality.get('prediction_rows')}/{quality.get('expected_rows')} "
        f"empty={quality.get('empty_answer_count')} incomplete={quality.get('incomplete_count')} "
        f"path={display_path(run_dir, repo_root)}"
    )
    return int(manifest.get("return_code") or 0)


if __name__ == "__main__":
    raise SystemExit(main())
