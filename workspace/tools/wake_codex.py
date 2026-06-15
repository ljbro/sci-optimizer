#!/usr/bin/env python3
"""
Wake a non-interactive Codex agent to improve a candidate code directory.

The prompt text is read from txt templates. This script fills template
variables, records the exact prompt sent to Codex, captures Codex logs, and
snapshots the candidate directory before the agent edits it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def safe_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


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
    if not path.exists():
        return ""
    for file_path in sorted(p for p in path.rglob("*") if p.is_file()):
        if "__pycache__" in file_path.parts or file_path.suffix == ".pyc":
            continue
        relative = file_path.relative_to(path).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(hash_file(file_path).encode("ascii"))
        digest.update(b"\0")
    return digest.hexdigest()


def validation_summary_display_path(repo_root: Path, config: dict) -> str:
    gate = config.get("generalization_gate") or {}
    private_eval_dir = gate.get("private_eval_dir") or config.get("private_eval_dir") or "private_workspace/private_eval"
    summary_path = resolve_repo_path(repo_root, private_eval_dir) / "validation_summary.json"
    return display_path(summary_path, repo_root)


def load_validation_summary_index(repo_root: Path, config: dict) -> dict:
    gate = config.get("generalization_gate") or {}
    private_eval_dir = gate.get("private_eval_dir") or config.get("private_eval_dir") or "private_workspace/private_eval"
    summary_path = resolve_repo_path(repo_root, private_eval_dir) / "validation_summary.json"
    if not summary_path.exists():
        return {}
    try:
        return load_json(summary_path)
    except (OSError, json.JSONDecodeError):
        return {"status": "unreadable", "path": display_path(summary_path, repo_root)}


def redacted_validation_marker() -> dict:
    return {
        "redacted": True,
        "reason": "verifier_only_validation_signal",
    }


def redact_state_for_prompt(state: dict) -> dict:
    redacted = json.loads(json.dumps(state))
    generalization_best = redacted.get("generalization_best")
    if isinstance(generalization_best, dict):
        keep = {
            "run_id",
            "code_hash",
            "train_summary",
            "updated_at",
        }
        redacted_generalization_best = {
            key: value
            for key, value in generalization_best.items()
            if key in keep
        }
        redacted_generalization_best["validation_gate"] = redacted_validation_marker()
        redacted["generalization_best"] = redacted_generalization_best
    return redacted


def unique_session_dir(sessions_dir: Path) -> tuple[str, Path]:
    base = f"codex_{safe_timestamp()}"
    session_id = base
    session_dir = sessions_dir / session_id
    suffix = 1
    while session_dir.exists():
        session_id = f"{base}_{suffix:02d}"
        session_dir = sessions_dir / session_id
        suffix += 1
    return session_id, session_dir


def list_run_manifests(runs_dir: Path, repo_root: Path) -> list[dict]:
    manifests: list[dict] = []
    if not runs_dir.exists():
        return manifests
    for manifest_path in sorted(runs_dir.glob("run_*/manifest.json")):
        try:
            manifest = load_json(manifest_path)
        except (OSError, json.JSONDecodeError):
            continue
        official_eval = manifest.get("official_eval") or {}
        composite_metrics = manifest.get("composite_metrics") or {}
        metrics = composite_metrics if composite_metrics else (official_eval.get("metrics") or {})
        metrics_path = (
            ((manifest.get("targeted_train") or {}).get("composite_summary_path"))
            if composite_metrics
            else official_eval.get("metrics_path")
        )
        manifests.append(
            {
                "run_id": manifest.get("run_id", manifest_path.parent.name),
                "status": manifest.get("status"),
                "dataset_count": manifest.get("dataset_count"),
                "actual_evaluated_count": manifest.get("actual_evaluated_count"),
                "evaluation_mode": manifest.get("evaluation_mode"),
                "predictions": manifest.get("predictions"),
                "traces_dir": manifest.get("traces_dir"),
                "eval_dir": manifest.get("eval_dir"),
                "official_eval_status": official_eval.get("status"),
                "seed": metrics.get("seed"),
                "acc": metrics.get("acc"),
                "metrics_path": metrics_path,
                "manifest": display_path(manifest_path, repo_root),
            }
        )
    return manifests


def to_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def run_id_number(run_id: str | None) -> int:
    if not run_id:
        return -1
    match = re.search(r"(\d+)$", str(run_id))
    return int(match.group(1)) if match else -1


def compact_run_manifest_index(state: dict, run_manifests: list[dict], recent_limit: int = 8, top_limit: int = 5) -> dict:
    def metric_value(manifest: dict, key: str) -> float:
        value = to_float(manifest.get(key))
        return value if value is not None else float("-inf")

    def summarize(manifest: dict) -> dict:
        return {
            "run_id": manifest.get("run_id"),
            "status": manifest.get("status"),
            "dataset_count": manifest.get("dataset_count"),
            "actual_evaluated_count": manifest.get("actual_evaluated_count"),
            "evaluation_mode": manifest.get("evaluation_mode"),
            "official_eval_status": manifest.get("official_eval_status"),
            "seed": manifest.get("seed"),
            "acc": manifest.get("acc"),
            "manifest": manifest.get("manifest"),
            "predictions": manifest.get("predictions"),
            "traces_dir": manifest.get("traces_dir"),
            "metrics_path": manifest.get("metrics_path"),
        }

    recent_limit = max(1, int(recent_limit))
    top_limit = max(1, int(top_limit))
    run_by_id = {
        manifest.get("run_id"): manifest
        for manifest in run_manifests
        if manifest.get("run_id")
    }
    recent_runs = sorted(
        run_manifests,
        key=lambda manifest: run_id_number(manifest.get("run_id")),
        reverse=True,
    )[:recent_limit]
    scored_runs = [
        manifest
        for manifest in run_manifests
        if to_float(manifest.get("seed")) is not None and to_float(manifest.get("acc")) is not None
    ]
    top_seed_runs = sorted(
        scored_runs,
        key=lambda manifest: (
            metric_value(manifest, "seed"),
            metric_value(manifest, "acc"),
            run_id_number(manifest.get("run_id")),
        ),
        reverse=True,
    )[:top_limit]
    top_acc_runs = sorted(
        scored_runs,
        key=lambda manifest: (
            metric_value(manifest, "acc"),
            metric_value(manifest, "seed"),
            run_id_number(manifest.get("run_id")),
        ),
        reverse=True,
    )[:top_limit]
    return {
        "schema_version": "run_manifest_index.compact.v1",
        "generated_at": utc_now(),
        "total_run_count": len(run_manifests),
        "selection_policy": {
            "important_runs": "accepted_best_run_id, best_run_id, latest_run_id",
            "recent_runs": f"last {recent_limit} by run number",
            "top_seed_runs": f"top {top_limit} by training seed then acc",
            "top_acc_runs": f"top {top_limit} by training acc then seed",
        },
        "important_runs": {
            key: summarize(run_by_id[run_id])
            for key, run_id in (
                ("accepted_best", state.get("accepted_best_run_id")),
                ("best", state.get("best_run_id")),
                ("latest", state.get("latest_run_id")),
            )
            if run_id in run_by_id
        },
        "recent_runs": [summarize(manifest) for manifest in recent_runs],
        "top_seed_runs": [summarize(manifest) for manifest in top_seed_runs],
        "top_acc_runs": [summarize(manifest) for manifest in top_acc_runs],
    }


def replace_template_values(template: str, values: dict[str, object]) -> str:
    text = template
    for key, value in values.items():
        text = text.replace("{" + key + "}", str(value))
    return text


def codex_prompt_values(
    *,
    repo_root: Path,
    config_path: Path,
    state_path: Path,
    prompt_file: Path,
    user_prompt: str,
    config: dict,
    state: dict,
    run_manifests: list[dict],
    candidate_dir: Path | None = None,
    context_dir: Path | None = None,
) -> dict[str, object]:
    accepted_best_dir = resolve_repo_path(repo_root, configured_best_dir(config))
    candidate_dir = candidate_dir or accepted_best_dir
    runs_dir = resolve_repo_path(repo_root, config["runs_dir"])
    versions_dir = resolve_repo_path(repo_root, config.get("versions_dir", "workspace/versions"))
    dataset_path = resolve_repo_path(repo_root, config["dataset_path"])
    prompt_state = redact_state_for_prompt(state)
    run_manifest_index = compact_run_manifest_index(
        state,
        run_manifests,
        recent_limit=int(config.get("run_manifest_recent_limit", 8)),
        top_limit=int(config.get("run_manifest_top_limit", 5)),
    )
    run_manifest_index_path = ""
    if context_dir is not None:
        run_manifest_index_path = display_path(context_dir / "run_manifest_index.json", repo_root)
    return {
        "repo_root": str(repo_root),
        "accepted_best_dir": display_path(accepted_best_dir, repo_root),
        "candidate_dir": display_path(candidate_dir, repo_root),
        "candidate_entry": display_path(candidate_dir / "evaluation.py", repo_root),
        "config_path": display_path(config_path, repo_root),
        "state_path": display_path(state_path, repo_root),
        "dataset_path": display_path(dataset_path, repo_root),
        "runs_dir": display_path(runs_dir, repo_root),
        "versions_dir": display_path(versions_dir, repo_root),
        "prompt_file": display_path(prompt_file, repo_root),
        "accepted_best_run_id": state.get("accepted_best_run_id") or state.get("best_run_id") or "",
        "latest_run_id": state.get("latest_run_id") or "",
        "best_run_id": state.get("best_run_id") or "",
        "run_manifest_index_path": run_manifest_index_path,
        "_run_manifest_index": run_manifest_index,
        "state_json": json.dumps(prompt_state, ensure_ascii=False, indent=2),
        "config_json": json.dumps(config, ensure_ascii=False, indent=2),
        "run_manifests_json": json.dumps(run_manifest_index, ensure_ascii=False, indent=2),
        "validation_summary_path": validation_summary_display_path(repo_root, config),
        "validation_summary_json": json.dumps(redacted_validation_marker(), ensure_ascii=False, indent=2),
        "user_prompt": user_prompt.rstrip(),
    }


def build_codex_prompt(context_template: str, phase_template: str, values: dict[str, object]) -> str:
    rendered_values = {
        **values,
        "user_prompt": replace_template_values(str(values.get("user_prompt", "")), values).rstrip(),
    }
    context = replace_template_values(context_template, rendered_values)
    return replace_template_values(
        phase_template,
        {
            **rendered_values,
            "context": context.rstrip(),
            "phase_prompt": rendered_values.get("phase_prompt", ""),
        },
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Wake Codex to improve a candidate code directory.")
    parser.add_argument("--config", default="workspace/config.json", help="Workspace config JSON path.")
    parser.add_argument("--state", default="workspace/state.json", help="Workspace state JSON path.")
    parser.add_argument("--candidate-dir", default=None, help="Override candidate code directory; defaults to config best_dir.")
    parser.add_argument("--prompt-file", default=None, help="Txt file containing the human optimization prompt.")
    parser.add_argument("--context-prompt-file", default=None, help="Prompt template for shared Codex context.")
    parser.add_argument("--phase-prompt-file", default=None, help="Prompt template used to combine context and task prompt.")
    parser.add_argument("--sessions-dir", default=None, help="Directory for Codex wake session artifacts.")
    parser.add_argument("--model", default=None, help="Codex model override. Defaults to config codex_model or CLI default.")
    parser.add_argument("--sandbox", default=None, choices=["read-only", "workspace-write", "danger-full-access"], help="Codex sandbox mode.")
    parser.add_argument("--no-json", action="store_true", help="Do not request Codex JSONL event output.")
    parser.add_argument("--dry-run", action="store_true", help="Print the planned command and prompt without invoking Codex.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[2]
    config_path = resolve_repo_path(repo_root, args.config)
    state_path = resolve_repo_path(repo_root, args.state)

    config = load_json(config_path)
    state = load_json(state_path)

    prompt_file = resolve_repo_path(
        repo_root,
        args.prompt_file or config.get("codex_prompt_file", "workspace/prompts/optimize_current.txt"),
    )
    context_prompt_file = resolve_repo_path(
        repo_root,
        args.context_prompt_file or config.get("codex_context_file", "workspace/prompts/codex_context.txt"),
    )
    phase_prompt_file = resolve_repo_path(
        repo_root,
        args.phase_prompt_file or config.get("codex_phase_prompt_file", "workspace/prompts/codex_phase.txt"),
    )
    sessions_dir = resolve_repo_path(
        repo_root,
        args.sessions_dir or config.get("codex_sessions_dir", "private_workspace/codex_sessions"),
    )
    accepted_best_dir = resolve_repo_path(repo_root, configured_best_dir(config))
    if not args.candidate_dir:
        raise ValueError("wake_codex.py requires --candidate-dir. Use iterate.py to create an isolated candidate from best.")
    candidate_dir = resolve_repo_path(repo_root, args.candidate_dir)
    runs_dir = resolve_repo_path(repo_root, config["runs_dir"])

    if not prompt_file.exists():
        raise FileNotFoundError(f"Prompt file not found: {prompt_file}")
    if not context_prompt_file.exists():
        raise FileNotFoundError(f"Context prompt file not found: {context_prompt_file}")
    if not phase_prompt_file.exists():
        raise FileNotFoundError(f"Phase prompt file not found: {phase_prompt_file}")
    if not candidate_dir.exists():
        raise FileNotFoundError(f"Candidate directory not found: {candidate_dir}")
    if not (candidate_dir / "evaluation.py").exists():
        raise FileNotFoundError(f"Candidate evaluation.py not found: {candidate_dir / 'evaluation.py'}")
    if candidate_dir.resolve() == accepted_best_dir.resolve():
        raise ValueError("Candidate directory must be isolated from config best_dir; do not edit workspace/best directly.")

    user_prompt = prompt_file.read_text(encoding="utf-8")
    run_manifests = list_run_manifests(runs_dir, repo_root)
    session_id, session_dir = unique_session_dir(sessions_dir)
    context_dir = session_dir / "context"
    prompt_values = codex_prompt_values(
        repo_root=repo_root,
        config_path=config_path,
        state_path=state_path,
        prompt_file=prompt_file,
        user_prompt=user_prompt,
        config=config,
        state=state,
        run_manifests=run_manifests,
        candidate_dir=candidate_dir,
        context_dir=context_dir,
    )
    final_prompt = build_codex_prompt(
        context_template=context_prompt_file.read_text(encoding="utf-8"),
        phase_template=phase_prompt_file.read_text(encoding="utf-8"),
        values=prompt_values,
    )

    model = args.model if args.model is not None else config.get("codex_model")
    sandbox = args.sandbox or config.get("codex_sandbox", "workspace-write")

    stdout_log = session_dir / "stdout.jsonl"
    stderr_log = session_dir / "stderr.log"
    last_message = session_dir / "last_message.txt"
    prompt_out = session_dir / "prompt.txt"
    prompt_source = session_dir / "prompt_source.txt"
    pre_snapshot = session_dir / "pre_candidate_snapshot"
    manifest_path = session_dir / "manifest.json"

    command = [
        "codex",
        "exec",
        "--cd",
        str(repo_root),
        "--skip-git-repo-check",
        "--sandbox",
        sandbox,
        "--color",
        "never",
        "--output-last-message",
        str(last_message),
    ]
    if model:
        command.extend(["--model", str(model)])
    if not args.no_json:
        command.append("--json")
    command.append("-")

    plan = {
        "session_id": session_id,
        "session_dir": display_path(session_dir, repo_root),
        "candidate_dir": display_path(candidate_dir, repo_root),
        "accepted_best_dir": display_path(accepted_best_dir, repo_root),
        "prompt_file": display_path(prompt_file, repo_root),
        "context_prompt_file": display_path(context_prompt_file, repo_root),
        "phase_prompt_file": display_path(phase_prompt_file, repo_root),
        "context_dir": display_path(context_dir, repo_root),
        "run_manifest_index_path": prompt_values["run_manifest_index_path"],
        "command": command,
        "prompt": final_prompt,
    }
    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0

    session_dir.mkdir(parents=True, exist_ok=False)
    write_json(context_dir / "run_manifest_index.json", prompt_values["_run_manifest_index"])
    shutil.copytree(
        candidate_dir,
        pre_snapshot,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    prompt_out.write_text(final_prompt, encoding="utf-8")
    prompt_source.write_text(user_prompt, encoding="utf-8")

    manifest = {
        "session_id": session_id,
        "created_at": utc_now(),
        "started_at": None,
        "finished_at": None,
        "status": "prepared",
        "prompt_file": display_path(prompt_file, repo_root),
        "context_prompt_file": display_path(context_prompt_file, repo_root),
        "phase_prompt_file": display_path(phase_prompt_file, repo_root),
        "context_dir": display_path(context_dir, repo_root),
        "run_manifest_index": prompt_values["run_manifest_index_path"],
        "prompt": display_path(prompt_out, repo_root),
        "prompt_source": display_path(prompt_source, repo_root),
        "candidate_dir": display_path(candidate_dir, repo_root),
        "accepted_best_dir": display_path(accepted_best_dir, repo_root),
        "pre_candidate_snapshot": display_path(pre_snapshot, repo_root),
        "pre_candidate_hash": hash_directory(pre_snapshot),
        "post_candidate_hash": None,
        "logs": {
            "stdout": display_path(stdout_log, repo_root),
            "stderr": display_path(stderr_log, repo_root),
            "last_message": display_path(last_message, repo_root),
        },
        "command": command,
        "return_code": None,
    }
    write_json(manifest_path, manifest)

    manifest["status"] = "running"
    manifest["started_at"] = utc_now()
    write_json(manifest_path, manifest)

    try:
        with stdout_log.open("w", encoding="utf-8") as stdout, stderr_log.open("w", encoding="utf-8") as stderr:
            process = subprocess.run(
                command,
                cwd=repo_root,
                input=final_prompt,
                text=True,
                stdout=stdout,
                stderr=stderr,
                check=False,
            )
        return_code = process.returncode
    except FileNotFoundError:
        stderr_log.write_text("codex executable not found on PATH\n", encoding="utf-8")
        return_code = 127

    manifest["finished_at"] = utc_now()
    manifest["return_code"] = return_code
    manifest["status"] = "completed" if return_code == 0 else "failed"
    manifest["post_candidate_hash"] = hash_directory(candidate_dir)
    write_json(manifest_path, manifest)

    state["latest_codex_session_id"] = session_id
    state["latest_codex_session_dir"] = display_path(session_dir, repo_root)
    write_json(state_path, state)

    print(f"{session_id} {manifest['status']}: {display_path(session_dir, repo_root)}")
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
