#!/usr/bin/env python3
"""
Run one or more optimization rounds:

    evaluate current code -> wake Codex to edit workspace/current -> evaluate edited code

Each loop has its own manifest under workspace/loops, while immutable inference
runs remain under workspace/runs and Codex wake logs remain under
workspace/codex_sessions.
"""

from __future__ import annotations

import argparse
import json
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


def display_path(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def next_loop_id(state: dict) -> tuple[int, str]:
    number = int(state.get("next_loop_number") or 1)
    return number, f"loop_{number:06d}"


def official_metrics_from_manifest(manifest: dict) -> dict:
    official_eval = manifest.get("official_eval") or {}
    metrics = official_eval.get("metrics") or {}
    return {
        "seed": metrics.get("seed"),
        "acc": metrics.get("acc"),
        "status": official_eval.get("status"),
        "metrics_path": official_eval.get("metrics_path"),
    }


def run_summary(repo_root: Path, runs_dir: Path, run_id: str | None) -> dict | None:
    if not run_id:
        return None
    manifest_path = runs_dir / run_id / "manifest.json"
    if not manifest_path.exists():
        return {
            "run_id": run_id,
            "manifest": display_path(manifest_path, repo_root),
            "status": "missing",
            "seed": None,
            "acc": None,
        }
    manifest = load_json(manifest_path)
    metrics = official_metrics_from_manifest(manifest)
    return {
        "run_id": run_id,
        "manifest": display_path(manifest_path, repo_root),
        "status": manifest.get("status"),
        "dataset_count": manifest.get("dataset_count"),
        "predictions": manifest.get("predictions"),
        "traces_dir": manifest.get("traces_dir"),
        "eval_status": metrics["status"],
        "seed": metrics["seed"],
        "acc": metrics["acc"],
        "metrics_path": metrics["metrics_path"],
    }


def numeric_score(summary: dict | None) -> tuple[float, float] | None:
    if not summary:
        return None
    seed = summary.get("seed")
    acc = summary.get("acc")
    if seed is None or acc is None:
        return None
    try:
        return float(seed), float(acc)
    except (TypeError, ValueError):
        return None


def is_better(candidate: dict | None, current: dict | None) -> bool:
    candidate_score = numeric_score(candidate)
    if candidate_score is None:
        return False
    current_score = numeric_score(current)
    if current_score is None:
        return True
    return candidate_score > current_score


def refresh_best_run(repo_root: Path, state_path: Path, runs_dir: Path, run_id: str | None) -> dict:
    state = load_json(state_path)
    candidate = run_summary(repo_root, runs_dir, run_id)
    current_best = run_summary(repo_root, runs_dir, state.get("best_run_id"))
    if is_better(candidate, current_best):
        state["best_run_id"] = candidate["run_id"]
        state["best_score"] = {
            "seed": candidate["seed"],
            "acc": candidate["acc"],
            "updated_at": utc_now(),
        }
        write_json(state_path, state)
        return {"updated": True, "best_run": candidate}
    return {"updated": False, "best_run": current_best}


def append_option(command: list[str], flag: str, value: object | None) -> None:
    if value is not None:
        command.extend([flag, str(value)])


def build_run_once_command(repo_root: Path, args: argparse.Namespace, config_path: str, state_path: str) -> list[str]:
    command = [
        sys.executable,
        str(repo_root / "workspace" / "tools" / "run_once.py"),
        "--config",
        config_path,
        "--state",
        state_path,
    ]
    append_option(command, "--dataset-path", args.dataset_path)
    append_option(command, "--model", args.model)
    append_option(command, "--k", args.k)
    append_option(command, "--limit", args.limit)
    return command


def build_eval_once_command(repo_root: Path, args: argparse.Namespace, state_path: str, run_id: str) -> list[str]:
    command = [
        sys.executable,
        str(repo_root / "workspace" / "tools" / "eval_once.py"),
        "--state",
        state_path,
        "--run-id",
        run_id,
        "--official-eval",
        args.official_eval,
        "--user-id",
        str(args.user_id),
    ]
    if args.add_to_leaderboard:
        command.append("--add-to-leaderboard")
    return command


def build_wake_codex_command(repo_root: Path, args: argparse.Namespace, config_path: str, state_path: str, focus_run_id: str) -> list[str]:
    command = [
        sys.executable,
        str(repo_root / "workspace" / "tools" / "wake_codex.py"),
        "--config",
        config_path,
        "--state",
        state_path,
        "--focus-run-id",
        focus_run_id,
    ]
    append_option(command, "--prompt-file", args.prompt_file)
    append_option(command, "--model", args.codex_model)
    append_option(command, "--sandbox", args.codex_sandbox)
    return command


def run_step(
    *,
    repo_root: Path,
    command: list[str],
    stdout_path: Path,
    stderr_path: Path,
) -> dict:
    started_at = utc_now()
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    stderr_path.parent.mkdir(parents=True, exist_ok=True)
    with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open("w", encoding="utf-8") as stderr:
        process = subprocess.run(command, cwd=repo_root, stdout=stdout, stderr=stderr, check=False)
    return {
        "command": command,
        "started_at": started_at,
        "finished_at": utc_now(),
        "return_code": process.returncode,
        "logs": {
            "stdout": display_path(stdout_path, repo_root),
            "stderr": display_path(stderr_path, repo_root),
        },
    }


def evaluate_current(
    *,
    repo_root: Path,
    args: argparse.Namespace,
    state_path_arg: str,
    state_path: Path,
    runs_dir: Path,
    loop_logs: Path,
    label: str,
) -> tuple[dict, dict | None]:
    run_command = build_run_once_command(repo_root, args, args.config, state_path_arg)
    run_step_result = run_step(
        repo_root=repo_root,
        command=run_command,
        stdout_path=loop_logs / f"{label}_run_once.stdout.log",
        stderr_path=loop_logs / f"{label}_run_once.stderr.log",
    )
    state_after_run = load_json(state_path)
    run_id = state_after_run.get("latest_run_id")
    result = {
        "run_once": run_step_result,
        "run_id": run_id,
        "eval_once": None,
        "summary": run_summary(repo_root, runs_dir, run_id),
        "best": None,
    }
    if run_step_result["return_code"] != 0:
        return result, result["summary"]

    eval_command = build_eval_once_command(repo_root, args, state_path_arg, run_id)
    eval_step_result = run_step(
        repo_root=repo_root,
        command=eval_command,
        stdout_path=loop_logs / f"{label}_eval_once.stdout.log",
        stderr_path=loop_logs / f"{label}_eval_once.stderr.log",
    )
    result["eval_once"] = eval_step_result
    result["summary"] = run_summary(repo_root, runs_dir, run_id)
    if eval_step_result["return_code"] == 0:
        result["best"] = refresh_best_run(repo_root, state_path, runs_dir, run_id)
    return result, result["summary"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate, wake Codex, and evaluate again.")
    parser.add_argument("--config", default="workspace/config.json", help="Workspace config JSON path.")
    parser.add_argument("--state", default="workspace/state.json", help="Workspace state JSON path.")
    parser.add_argument("--rounds", type=int, default=1, help="Number of Codex optimization rounds to run.")
    parser.add_argument("--dataset-path", default=None, help="Override dataset path for all evaluation runs.")
    parser.add_argument("--model", default=None, help="Override inference model for evaluation runs.")
    parser.add_argument("--k", type=int, default=None, help="Override pass@k for evaluation runs.")
    parser.add_argument("--limit", type=int, default=None, help="Limit each evaluation run to the first N records.")
    parser.add_argument("--prompt-file", default=None, help="Override Codex optimization prompt txt.")
    parser.add_argument("--codex-model", default=None, help="Override model for the awakened Codex agent.")
    parser.add_argument(
        "--codex-sandbox",
        default=None,
        choices=["read-only", "workspace-write", "danger-full-access"],
        help="Override sandbox for the awakened Codex agent.",
    )
    parser.add_argument("--official-eval", default="official_eval.py", help="Path to official_eval.py.")
    parser.add_argument("--user-id", type=int, default=0, help="Official evaluator user id.")
    parser.add_argument("--add-to-leaderboard", action="store_true", help="Submit official eval result to leaderboard.")
    parser.add_argument(
        "--continue-on-failure",
        action="store_true",
        help="Continue to the next round after a failed step when possible.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print planned commands without creating a loop.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.rounds < 1:
        raise ValueError("--rounds must be >= 1")

    repo_root = Path(__file__).resolve().parents[2]
    config_path = resolve_repo_path(repo_root, args.config)
    state_path = resolve_repo_path(repo_root, args.state)
    config = load_json(config_path)
    state = load_json(state_path)
    runs_dir = resolve_repo_path(repo_root, config["runs_dir"])
    loops_dir = resolve_repo_path(repo_root, config.get("loops_dir", "workspace/loops"))

    loop_number, loop_id = next_loop_id(state)
    loop_dir = loops_dir / loop_id
    loop_logs = loop_dir / "logs"
    manifest_path = loop_dir / "manifest.json"

    dry_run_plan = {
        "loop_id": loop_id,
        "loop_dir": display_path(loop_dir, repo_root),
        "rounds": args.rounds,
        "before_eval_command": build_run_once_command(repo_root, args, args.config, args.state),
        "wake_codex_command_template": build_wake_codex_command(repo_root, args, args.config, args.state, "<before_run_id>"),
        "after_eval_command": build_run_once_command(repo_root, args, args.config, args.state),
        "eval_once_command_template": build_eval_once_command(repo_root, args, args.state, "<run_id>"),
    }
    if args.dry_run:
        print(json.dumps(dry_run_plan, ensure_ascii=False, indent=2))
        return 0

    if loop_dir.exists():
        raise FileExistsError(f"Loop directory already exists: {loop_dir}")
    loop_logs.mkdir(parents=True, exist_ok=False)

    manifest = {
        "loop_id": loop_id,
        "loop_number": loop_number,
        "created_at": utc_now(),
        "started_at": utc_now(),
        "finished_at": None,
        "status": "running",
        "parameters": {
            "rounds": args.rounds,
            "dataset_path": args.dataset_path or config["dataset_path"],
            "model": args.model or config.get("model"),
            "k": args.k if args.k is not None else config.get("k"),
            "limit": args.limit,
            "prompt_file": args.prompt_file or config.get("codex_prompt_file"),
            "codex_model": args.codex_model or config.get("codex_model"),
            "codex_sandbox": args.codex_sandbox or config.get("codex_sandbox"),
            "official_eval": args.official_eval,
            "user_id": args.user_id,
            "add_to_leaderboard": args.add_to_leaderboard,
        },
        "rounds": [],
        "return_code": None,
    }
    write_json(manifest_path, manifest)

    final_return_code = 0
    stop_requested = False

    for round_index in range(1, args.rounds + 1):
        round_record = {
            "round": round_index,
            "started_at": utc_now(),
            "finished_at": None,
            "status": "running",
            "before": None,
            "codex": None,
            "after": None,
        }
        manifest["rounds"].append(round_record)
        write_json(manifest_path, manifest)

        before, before_summary = evaluate_current(
            repo_root=repo_root,
            args=args,
            state_path_arg=args.state,
            state_path=state_path,
            runs_dir=runs_dir,
            loop_logs=loop_logs,
            label=f"round_{round_index:03d}_before",
        )
        round_record["before"] = before
        write_json(manifest_path, manifest)

        before_failed = before["run_once"]["return_code"] != 0 or (
            before["eval_once"] is not None and before["eval_once"]["return_code"] != 0
        )
        if before_failed:
            final_return_code = before["run_once"]["return_code"] or before["eval_once"]["return_code"]
            round_record["status"] = "failed_before_eval"
            if not args.continue_on_failure:
                stop_requested = True
                round_record["finished_at"] = utc_now()
                write_json(manifest_path, manifest)
                break

        focus_run_id = before_summary["run_id"] if before_summary else before.get("run_id")
        if not focus_run_id:
            final_return_code = final_return_code or 1
            round_record["status"] = "failed_missing_focus_run"
            if not args.continue_on_failure:
                stop_requested = True
                round_record["finished_at"] = utc_now()
                write_json(manifest_path, manifest)
                break

        codex_command = build_wake_codex_command(repo_root, args, args.config, args.state, focus_run_id)
        codex_step = run_step(
            repo_root=repo_root,
            command=codex_command,
            stdout_path=loop_logs / f"round_{round_index:03d}_wake_codex.stdout.log",
            stderr_path=loop_logs / f"round_{round_index:03d}_wake_codex.stderr.log",
        )
        state_after_codex = load_json(state_path)
        codex_session_id = state_after_codex.get("latest_codex_session_id")
        codex_session_dir = state_after_codex.get("latest_codex_session_dir")
        codex_manifest = None
        if codex_session_dir:
            codex_manifest_path = resolve_repo_path(repo_root, codex_session_dir) / "manifest.json"
            if codex_manifest_path.exists():
                session_manifest = load_json(codex_manifest_path)
                codex_manifest = {
                    "manifest": display_path(codex_manifest_path, repo_root),
                    "status": session_manifest.get("status"),
                    "return_code": session_manifest.get("return_code"),
                    "pre_current_hash": session_manifest.get("pre_current_hash"),
                    "post_current_hash": session_manifest.get("post_current_hash"),
                    "changed_current": session_manifest.get("pre_current_hash")
                    != session_manifest.get("post_current_hash"),
                    "last_message": (session_manifest.get("logs") or {}).get("last_message"),
                }
        round_record["codex"] = {
            **codex_step,
            "session_id": codex_session_id,
            "session_dir": codex_session_dir,
            "session_manifest": codex_manifest,
        }
        write_json(manifest_path, manifest)

        if codex_step["return_code"] != 0:
            final_return_code = codex_step["return_code"]
            round_record["status"] = "failed_codex"
            if not args.continue_on_failure:
                stop_requested = True
                round_record["finished_at"] = utc_now()
                write_json(manifest_path, manifest)
                break

        after, _after_summary = evaluate_current(
            repo_root=repo_root,
            args=args,
            state_path_arg=args.state,
            state_path=state_path,
            runs_dir=runs_dir,
            loop_logs=loop_logs,
            label=f"round_{round_index:03d}_after",
        )
        round_record["after"] = after
        after_failed = after["run_once"]["return_code"] != 0 or (
            after["eval_once"] is not None and after["eval_once"]["return_code"] != 0
        )
        if after_failed:
            final_return_code = after["run_once"]["return_code"] or after["eval_once"]["return_code"]
            round_record["status"] = "failed_after_eval"
            if not args.continue_on_failure:
                stop_requested = True
        else:
            round_record["status"] = "completed"
        round_record["finished_at"] = utc_now()
        write_json(manifest_path, manifest)

        if stop_requested:
            break

    state = load_json(state_path)
    state["latest_loop_id"] = loop_id
    state["latest_loop_dir"] = display_path(loop_dir, repo_root)
    state["next_loop_number"] = loop_number + 1
    write_json(state_path, state)

    manifest["finished_at"] = utc_now()
    manifest["return_code"] = final_return_code
    manifest["status"] = "failed" if final_return_code else "completed"
    if stop_requested and final_return_code == 0:
        manifest["status"] = "stopped"
    write_json(manifest_path, manifest)

    print(f"{loop_id} {manifest['status']}: {display_path(loop_dir, repo_root)}")
    return final_return_code


if __name__ == "__main__":
    raise SystemExit(main())
