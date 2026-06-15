#!/usr/bin/env python3
"""Start the evolution loop as a detached background process."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def safe_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def repo_root_from_script() -> Path:
    return Path(__file__).resolve().parents[2]


def proc_cmdline(pid: int) -> str:
    try:
        data = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return ""
    return data.replace(b"\0", b" ").decode("utf-8", errors="replace").strip()


def find_running_iterate(repo_root: Path) -> list[dict[str, object]]:
    marker = str((repo_root / "workspace/tools/iterate.py").resolve())
    relative_marker = "workspace/tools/iterate.py"
    current_pid = os.getpid()
    matches: list[dict[str, object]] = []
    for proc_dir in Path("/proc").iterdir():
        if not proc_dir.name.isdigit():
            continue
        pid = int(proc_dir.name)
        if pid == current_pid:
            continue
        cmdline = proc_cmdline(pid)
        if not cmdline:
            continue
        if marker in cmdline or relative_marker in cmdline:
            matches.append({"pid": pid, "cmdline": cmdline})
    return sorted(matches, key=lambda item: int(item["pid"]))


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def update_job_record(path: Path, **updates: object) -> dict:
    record = load_json(path)
    record.update(updates)
    write_json(path, record)
    return record


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch workspace/tools/iterate.py in the background.")
    parser.add_argument("--supervise-job", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--rounds", type=int, default=5, help="Number of evolution rounds to run.")
    parser.add_argument("--config", default="workspace/config.json", help="Config path passed to iterate.py.")
    parser.add_argument("--state", default="workspace/state.json", help="State path passed to iterate.py.")
    parser.add_argument("--official-eval", default="official_eval.py", help="official_eval.py path passed to iterate.py.")
    parser.add_argument("--job-name", default=None, help="Optional background job directory suffix.")
    parser.add_argument(
        "--allow-existing",
        action="store_true",
        help="Allow launch even when another iterate.py process is already running.",
    )
    parser.add_argument(
        "--no-verifier",
        action="store_true",
        help="Do not pass --use-verifier to iterate.py.",
    )
    parser.add_argument(
        "--stop-on-failure",
        action="store_true",
        help="Do not pass --continue-on-failure to iterate.py.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print the launch record without starting.")
    parser.add_argument("extra_args", nargs=argparse.REMAINDER, help="Extra args after -- are passed to iterate.py.")
    return parser.parse_args()


def run_supervised_job(record_path: Path) -> int:
    record = update_job_record(
        record_path,
        status="starting_child",
        supervisor_pid=os.getpid(),
        supervisor_started_at=utc_now(),
    )
    repo_root = Path(str(record["repo_root"]))
    command = list(record["command"])
    stdout_path = repo_root / str(record["stdout"])
    stderr_path = repo_root / str(record["stderr"])
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    stderr_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        with stdout_path.open("ab") as stdout, stderr_path.open("ab") as stderr:
            process = subprocess.Popen(
                command,
                cwd=repo_root,
                stdin=subprocess.DEVNULL,
                stdout=stdout,
                stderr=stderr,
                close_fds=True,
            )
            update_job_record(
                record_path,
                status="running",
                child_pid=process.pid,
                child_started_at=utc_now(),
            )
            return_code = process.wait()
    except Exception as exc:
        update_job_record(
            record_path,
            status="failed_to_start",
            error=str(exc),
            finished_at=utc_now(),
        )
        return 1

    update_job_record(
        record_path,
        status="completed" if return_code == 0 else "failed",
        return_code=return_code,
        finished_at=utc_now(),
    )
    return return_code


def main() -> int:
    args = parse_args()
    if args.supervise_job:
        return run_supervised_job(Path(args.supervise_job))

    repo_root = repo_root_from_script()
    existing = find_running_iterate(repo_root)
    if existing and not args.allow_existing:
        print("Refusing to start: iterate.py is already running.", file=sys.stderr)
        for item in existing:
            print(f"- pid={item['pid']} cmd={item['cmdline']}", file=sys.stderr)
        print("Use --allow-existing only if you intentionally want parallel evolution jobs.", file=sys.stderr)
        return 2

    job_root = repo_root / "private_workspace/background_jobs"
    suffix = args.job_name or f"evolution_{safe_timestamp()}"
    job_dir = job_root / suffix
    counter = 2
    while job_dir.exists():
        job_dir = job_root / f"{suffix}_{counter}"
        counter += 1
    job_dir.mkdir(parents=True, exist_ok=False)

    command = [
        sys.executable,
        str(repo_root / "workspace/tools/iterate.py"),
        "--config",
        args.config,
        "--state",
        args.state,
        "--rounds",
        str(args.rounds),
        "--official-eval",
        args.official_eval,
    ]
    if not args.no_verifier:
        command.append("--use-verifier")
    if not args.stop_on_failure:
        command.append("--continue-on-failure")
    extra_args = list(args.extra_args or [])
    if extra_args and extra_args[0] == "--":
        extra_args = extra_args[1:]
    command.extend(extra_args)

    stdout_path = job_dir / "stdout.log"
    stderr_path = job_dir / "stderr.log"
    record_path = job_dir / "job.json"
    record = {
        "schema_version": "background_iterate_job.v1",
        "created_at": utc_now(),
        "status": "dry_run" if args.dry_run else "starting",
        "repo_root": str(repo_root),
        "command": command,
        "pid": None,
        "supervisor_pid": None,
        "child_pid": None,
        "stdout": str(stdout_path.relative_to(repo_root)),
        "stderr": str(stderr_path.relative_to(repo_root)),
        "existing_iterate_processes": existing,
    }
    write_json(record_path, record)

    if args.dry_run:
        print(json.dumps(record, ensure_ascii=False, indent=2))
        return 0

    supervisor_log_path = job_dir / "supervisor.log"
    supervisor_command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--supervise-job",
        str(record_path),
    ]
    supervisor_log = supervisor_log_path.open("ab")
    try:
        process = subprocess.Popen(
            supervisor_command,
            cwd=repo_root,
            stdin=subprocess.DEVNULL,
            stdout=supervisor_log,
            stderr=supervisor_log,
            start_new_session=True,
            close_fds=True,
        )
    finally:
        supervisor_log.close()

    record["pid"] = process.pid
    record["supervisor_pid"] = process.pid
    record["status"] = "supervisor_running"
    record["started_at"] = utc_now()
    record["supervisor_log"] = str(supervisor_log_path.relative_to(repo_root))
    write_json(record_path, record)

    time.sleep(1.0)
    return_code = process.poll()
    record = load_json(record_path)
    if return_code is not None:
        record["status"] = record.get("status") or "supervisor_exited_immediately"
        record["supervisor_return_code"] = return_code
        record.setdefault("finished_at", utc_now())
        write_json(record_path, record)
        print(f"Background job exited immediately with code {return_code}: {record_path}", file=sys.stderr)
        return return_code or 1

    child_pid = record.get("child_pid")
    if child_pid:
        print(f"Started background evolution supervisor_pid={process.pid} child_pid={child_pid}")
    else:
        print(f"Started background evolution supervisor_pid={process.pid}")
    print(f"Job: {record_path.relative_to(repo_root)}")
    print(f"Stdout: {stdout_path.relative_to(repo_root)}")
    print(f"Stderr: {stderr_path.relative_to(repo_root)}")
    print(f"Supervisor log: {supervisor_log_path.relative_to(repo_root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
