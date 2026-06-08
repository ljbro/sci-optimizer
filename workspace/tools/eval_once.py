#!/usr/bin/env python3
"""Evaluate one workspace run using the root official_eval.py script."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


NUMBER_PATTERN = r"-?\d+(?:\.\d+)?(?:e[+-]?\d+)?%?"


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


def line_count(path: Path) -> int:
    with path.open(encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def parse_metric_value(value: object) -> tuple[float, str, bool] | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value), str(value), False
    if not isinstance(value, str):
        return None
    text = value.strip()
    percent = text.endswith("%")
    numeric_text = text[:-1].strip() if percent else text
    try:
        number = float(numeric_text)
    except ValueError:
        return None
    return number, text, percent


def metric_source_priority(source: Path) -> int:
    name = source.name.lower()
    if name in {"official_eval.log", "results.log"} or name.endswith(".log"):
        return 0
    if source.suffix.lower() == ".json":
        return 1
    return 2


def add_metric_candidate(
    candidates: dict[str, list[dict]],
    metric: str,
    value: object,
    source: Path,
    root: Path,
    depth: int = 0,
) -> None:
    parsed = parse_metric_value(value)
    if parsed is None:
        return
    number, raw_value, is_percent = parsed
    order = len(candidates[metric])
    candidates[metric].append(
        {
            "value": number,
            "raw_value": raw_value,
            "is_percent": is_percent,
            "source": display_path(source, root),
            "source_priority": metric_source_priority(source),
            "depth": depth,
            "order": order,
        }
    )


def scan_json_metrics(data: object, candidates: dict[str, list[dict]], source: Path, root: Path, depth: int = 0) -> None:
    if isinstance(data, dict):
        metric_name = data.get("metric") or data.get("name")
        metric_value = data.get("value", data.get("score"))
        if isinstance(metric_name, str):
            normalized_metric_name = re.sub(r"[\s_-]+", "_", metric_name.strip().lower())
            if normalized_metric_name in {"seed", "seed_score"}:
                add_metric_candidate(candidates, "seed", metric_value, source, root, depth)
            elif normalized_metric_name in {"acc", "accuracy"}:
                add_metric_candidate(candidates, "acc", metric_value, source, root, depth)

        for key, value in data.items():
            normalized = re.sub(r"[\s_-]+", "_", str(key).strip().lower())
            if normalized in {"seed", "seed_score"}:
                add_metric_candidate(candidates, "seed", value, source, root, depth)
            elif normalized in {"acc", "accuracy"}:
                add_metric_candidate(candidates, "acc", value, source, root, depth)
            scan_json_metrics(value, candidates, source, root, depth + 1)
    elif isinstance(data, list):
        for item in data:
            scan_json_metrics(item, candidates, source, root, depth + 1)


def scan_official_table_metrics(text: str, candidates: dict[str, list[dict]], source: Path, root: Path) -> None:
    for line in text.splitlines():
        if "|" not in line:
            continue
        cells = [cell.strip() for cell in line.split("|")]
        if len(cells) < 4 or cells[0].lower() != "overall":
            continue
        add_metric_candidate(candidates, "seed", cells[2], source, root)
        add_metric_candidate(candidates, "acc", cells[3], source, root)


def scan_text_metrics(text: str, candidates: dict[str, list[dict]], source: Path, root: Path) -> None:
    scan_official_table_metrics(text, candidates, source, root)
    patterns = {
        "seed": re.compile(rf"(?im)(?:^|[^\w])seed(?:\s+score)?\s*(?:[:=|,]|\s+is)\s*({NUMBER_PATTERN})"),
        "acc": re.compile(rf"(?im)(?:^|[^\w])(?:acc|accuracy)\s*(?:[:=|,]|\s+is)\s*({NUMBER_PATTERN})"),
    }
    for metric, pattern in patterns.items():
        for match in pattern.finditer(text):
            add_metric_candidate(candidates, metric, match.group(1), source, root)


def candidate_metric_files(eval_dir: Path, stdout_log: Path, stderr_log: Path) -> list[Path]:
    files = [stdout_log, stderr_log]
    if eval_dir.exists():
        files.extend(path for path in sorted(eval_dir.rglob("*")) if path.is_file())
    seen: set[Path] = set()
    unique_files = []
    for path in files:
        if path in seen or not path.exists():
            continue
        seen.add(path)
        unique_files.append(path)
    return unique_files


def extract_official_metrics(eval_dir: Path, stdout_log: Path, stderr_log: Path, repo_root: Path) -> dict:
    candidates: dict[str, list[dict]] = {"seed": [], "acc": []}
    scanned_files: list[str] = []

    for path in candidate_metric_files(eval_dir, stdout_log, stderr_log):
        suffix = path.suffix.lower()
        if suffix in {".zip", ".png", ".jpg", ".jpeg", ".pdf"}:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        scanned_files.append(display_path(path, repo_root))

        if suffix == ".json":
            try:
                scan_json_metrics(json.loads(text), candidates, path, repo_root)
            except json.JSONDecodeError:
                scan_text_metrics(text, candidates, path, repo_root)
        else:
            scan_text_metrics(text, candidates, path, repo_root)

    selected = {
        metric: min(
            items,
            key=lambda item: (item["source_priority"], item["depth"], item["order"]),
        )
        if items
        else None
        for metric, items in candidates.items()
    }
    seed = selected["seed"]["value"] if selected["seed"] else None
    acc = selected["acc"]["value"] if selected["acc"] else None
    return {
        "seed": seed,
        "acc": acc,
        "parse_status": "completed" if seed is not None and acc is not None else "partial",
        "selected": selected,
        "candidates": candidates,
        "scanned_files": scanned_files,
        "generated_at": utc_now(),
    }


def display_path(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def latest_run_id(state_path: Path) -> str:
    state = load_json(state_path)
    run_id = state.get("latest_run_id")
    if not run_id:
        raise ValueError(f"No latest_run_id found in {state_path}")
    return run_id


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate one workspace run with official_eval.py.")
    parser.add_argument("--run-id", default=None, help="Run id to evaluate. Defaults to workspace/state.json latest_run_id.")
    parser.add_argument("--state", default="workspace/state.json", help="Workspace state JSON path.")
    parser.add_argument("--runs-dir", default="workspace/runs", help="Workspace runs directory.")
    parser.add_argument("--official-eval", default="official_eval.py", help="Path to root official_eval.py.")
    parser.add_argument("--user-id", type=int, default=0, help="Official evaluator user id.")
    parser.add_argument("--add-to-leaderboard", action="store_true", help="Submit to public leaderboard.")
    parser.add_argument(
        "--official-eval-attempts",
        type=int,
        default=3,
        help="Number of official_eval.py submission attempts before failing.",
    )
    parser.add_argument(
        "--official-eval-retry-delay",
        type=float,
        default=10.0,
        help="Seconds to wait between official_eval.py submission attempts.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print planned command without submitting.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[2]
    state_path = resolve_repo_path(repo_root, args.state)
    runs_dir = resolve_repo_path(repo_root, args.runs_dir)
    official_eval = resolve_repo_path(repo_root, args.official_eval)

    run_id = args.run_id or latest_run_id(state_path)
    run_dir = runs_dir / run_id
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Run manifest not found: {manifest_path}")
    if not official_eval.exists():
        raise FileNotFoundError(f"official_eval.py not found: {official_eval}")

    manifest = load_json(manifest_path)
    predictions = resolve_repo_path(repo_root, manifest["predictions"])
    eval_dir = resolve_repo_path(repo_root, manifest.get("eval_dir", str(run_dir / "eval")))
    logs_dir = run_dir / "logs"
    eval_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    if not predictions.exists():
        raise FileNotFoundError(f"Predictions file not found: {predictions}")
    prediction_rows = line_count(predictions)
    if prediction_rows == 0:
        raise ValueError(f"Predictions file is empty: {predictions}")
    if args.official_eval_attempts < 1:
        raise ValueError("--official-eval-attempts must be >= 1")
    if args.official_eval_retry_delay < 0:
        raise ValueError("--official-eval-retry-delay must be >= 0")

    stdout_log = logs_dir / "official_eval.log"
    stderr_log = logs_dir / "official_eval_errors.log"
    metrics_path = eval_dir / "metrics.json"
    command = [
        sys.executable,
        str(official_eval),
        "--jsonl",
        str(predictions),
        "--output-dir",
        str(eval_dir),
        "--user-id",
        str(args.user_id),
    ]
    if args.add_to_leaderboard:
        command.append("--add-to-leaderboard")

    plan = {
        "run_id": run_id,
        "predictions": display_path(predictions, repo_root),
        "prediction_rows": prediction_rows,
        "eval_dir": display_path(eval_dir, repo_root),
        "official_eval": display_path(official_eval, repo_root),
        "command": command,
    }
    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0

    manifest["official_eval"] = {
        "status": "running",
        "started_at": utc_now(),
        "finished_at": None,
        "prediction_rows": prediction_rows,
        "command": command,
        "attempts_requested": args.official_eval_attempts,
        "retry_delay_seconds": args.official_eval_retry_delay,
        "return_code": None,
        "logs": {
            "stdout": display_path(stdout_log, repo_root),
            "stderr": display_path(stderr_log, repo_root),
        },
        "attempts": [],
    }
    write_json(manifest_path, manifest)

    process_return_code = 1
    for attempt in range(1, args.official_eval_attempts + 1):
        attempt_started_at = utc_now()
        mode = "w" if attempt == 1 else "a"
        with stdout_log.open(mode, encoding="utf-8") as stdout, stderr_log.open(mode, encoding="utf-8") as stderr:
            if attempt > 1:
                stdout.write(f"\n\n--- official_eval attempt {attempt}/{args.official_eval_attempts} ---\n")
                stdout.flush()
                stderr.write(f"\n\n--- official_eval attempt {attempt}/{args.official_eval_attempts} ---\n")
                stderr.flush()
            process = subprocess.run(command, cwd=repo_root, stdout=stdout, stderr=stderr, check=False)

        process_return_code = process.returncode
        manifest["official_eval"]["attempts"].append(
            {
                "attempt": attempt,
                "started_at": attempt_started_at,
                "finished_at": utc_now(),
                "return_code": process.returncode,
            }
        )
        write_json(manifest_path, manifest)
        if process.returncode == 0:
            break
        if attempt < args.official_eval_attempts:
            time.sleep(args.official_eval_retry_delay)

    manifest["official_eval"]["finished_at"] = utc_now()
    manifest["official_eval"]["return_code"] = process_return_code
    manifest["official_eval"]["status"] = "completed" if process_return_code == 0 else "failed"
    manifest["official_eval"]["artifacts"] = [
        display_path(path, repo_root)
        for path in sorted(eval_dir.rglob("*"))
        if path.is_file()
    ]
    metrics = extract_official_metrics(eval_dir, stdout_log, stderr_log, repo_root)
    write_json(metrics_path, metrics)
    if display_path(metrics_path, repo_root) not in manifest["official_eval"]["artifacts"]:
        manifest["official_eval"]["artifacts"].append(display_path(metrics_path, repo_root))
    manifest["official_eval"]["metrics_path"] = display_path(metrics_path, repo_root)
    manifest["official_eval"]["metrics_parse_status"] = metrics["parse_status"]
    manifest["official_eval"]["metrics"] = {
        "seed": metrics["seed"],
        "acc": metrics["acc"],
    }
    write_json(manifest_path, manifest)

    print(
        f"{run_id} official_eval {manifest['official_eval']['status']}: "
        f"seed={metrics['seed']} acc={metrics['acc']} metrics={display_path(metrics_path, repo_root)}"
    )
    return process_return_code


if __name__ == "__main__":
    raise SystemExit(main())
