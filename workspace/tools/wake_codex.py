#!/usr/bin/env python3
"""
Wake a non-interactive Codex agent to improve workspace/current.

The human-editable optimization instruction is read from a txt file. This
script wraps that instruction with stable workspace context, records the exact
prompt sent to Codex, captures Codex logs, and snapshots workspace/current
before the agent edits it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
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
        metrics = official_eval.get("metrics") or {}
        manifests.append(
            {
                "run_id": manifest.get("run_id", manifest_path.parent.name),
                "status": manifest.get("status"),
                "dataset_count": manifest.get("dataset_count"),
                "predictions": manifest.get("predictions"),
                "traces_dir": manifest.get("traces_dir"),
                "eval_dir": manifest.get("eval_dir"),
                "official_eval_status": official_eval.get("status"),
                "seed": metrics.get("seed"),
                "acc": metrics.get("acc"),
                "metrics_path": official_eval.get("metrics_path"),
                "manifest": display_path(manifest_path, repo_root),
            }
        )
    return manifests


def build_codex_prompt(
    *,
    repo_root: Path,
    config_path: Path,
    state_path: Path,
    prompt_file: Path,
    user_prompt: str,
    config: dict,
    state: dict,
    focus_run_id: str | None,
    focus_run_exists: bool,
    run_manifests: list[dict],
) -> str:
    candidate_dir = resolve_repo_path(repo_root, config["candidate_dir"])
    runs_dir = resolve_repo_path(repo_root, config["runs_dir"])
    versions_dir = resolve_repo_path(repo_root, config.get("versions_dir", "workspace/versions"))
    dataset_path = resolve_repo_path(repo_root, config["dataset_path"])

    run_lines = []
    for run in run_manifests:
        run_lines.append(
            "- {run_id}: status={status}, official_eval={official_eval_status}, "
            "seed={seed}, acc={acc}, dataset_count={dataset_count}, "
            "manifest={manifest}, metrics={metrics_path}, traces={traces_dir}, eval={eval_dir}".format(
                **run
            )
        )
    runs_text = "\n".join(run_lines) if run_lines else "- No previous runs found yet."
    focus_note = "found" if focus_run_exists else "missing"
    if not focus_run_id:
        focus_note = "not set"

    return f"""你是这个项目中的自动代码优化代理。你的任务是阅读历史运行材料和当前候选代码，实施一轮针对 `workspace/current` 的代码改进。

工作目录：
- 仓库根目录：`{repo_root}`
- 当前候选代码：`{display_path(candidate_dir, repo_root)}`
- 候选入口：`{display_path(candidate_dir / "evaluation.py", repo_root)}`
- workspace 配置：`{display_path(config_path, repo_root)}`
- workspace 状态：`{display_path(state_path, repo_root)}`
- 默认训练数据：`{display_path(dataset_path, repo_root)}`
- 历史运行目录：`{display_path(runs_dir, repo_root)}`
- 版本/备注目录：`{display_path(versions_dir, repo_root)}`
- 本轮用户 prompt 来源：`{display_path(prompt_file, repo_root)}`

当前状态：
```json
{json.dumps(state, ensure_ascii=False, indent=2)}
```

重点运行：
- focus_run_id: `{focus_run_id or ""}` ({focus_note})
- latest_run_id: `{state.get("latest_run_id") or ""}`
- best_run_id: `{state.get("best_run_id") or ""}`

可读取材料：
- `workspace/runs/*/code_snapshot/`：过去每轮实际执行的代码快照。
- `workspace/runs/*/traces/`：每条数据的完整交互上下文、请求、原始响应、预测和错误。
- `workspace/runs/*/outputs/predictions.jsonl`：提交给 official_eval 的预测。
- `workspace/runs/*/logs/`：运行和评测日志。
- `workspace/runs/*/eval/metrics.json`：结构化分数，顶层字段固定为 `seed` 和 `acc`。
- `workspace/runs/*/eval/`：official_eval 原始产物和分数文件。
- `workspace/datasets/`：训练/验证/测试划分。训练子集的信息可以自由读取。

已有 run 索引：
{runs_text}

修改边界：
- 主要修改 `workspace/current/` 下的候选实现。
- 不要修改 `workspace/runs/` 下的历史快照、trace、预测和评测产物。
- 不要修改 `api_key.json`，不要打印或复制其中的密钥内容。
- 不要修改 `official_eval.py`，除非用户明确要求。
- 不要把训练 trace、预测或分数汇总搬进代码里做硬编码查表；可以基于它们分析失败模式并改进策略。

建议流程：
1. 先阅读 `workspace/current/evaluation.py` 和必要的历史 run manifest、trace、logs、eval 文件。
2. 找到最可能提升训练/验证表现的一个或少数几个实现改动。
3. 修改 `workspace/current/`。
4. 至少运行低成本检查，例如 `python -m py_compile workspace/current/evaluation.py`。
5. 最终回复要说明阅读了哪些材料、做了哪些修改、跑了哪些检查、还有哪些风险。

下面是本轮用户优化指令，原文来自 txt 文件。

--- USER PROMPT BEGIN ---
{user_prompt.rstrip()}
--- USER PROMPT END ---
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Wake Codex to improve workspace/current.")
    parser.add_argument("--config", default="workspace/config.json", help="Workspace config JSON path.")
    parser.add_argument("--state", default="workspace/state.json", help="Workspace state JSON path.")
    parser.add_argument("--prompt-file", default=None, help="Txt file containing the human optimization prompt.")
    parser.add_argument("--sessions-dir", default=None, help="Directory for Codex wake session artifacts.")
    parser.add_argument("--focus-run-id", default=None, help="Run id Codex should inspect first. Defaults to latest_run_id.")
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
    sessions_dir = resolve_repo_path(
        repo_root,
        args.sessions_dir or config.get("codex_sessions_dir", "workspace/codex_sessions"),
    )
    candidate_dir = resolve_repo_path(repo_root, config["candidate_dir"])
    runs_dir = resolve_repo_path(repo_root, config["runs_dir"])

    if not prompt_file.exists():
        raise FileNotFoundError(f"Prompt file not found: {prompt_file}")
    if not candidate_dir.exists():
        raise FileNotFoundError(f"Candidate directory not found: {candidate_dir}")
    if not (candidate_dir / "evaluation.py").exists():
        raise FileNotFoundError(f"Candidate evaluation.py not found: {candidate_dir / 'evaluation.py'}")

    user_prompt = prompt_file.read_text(encoding="utf-8")
    focus_run_id = args.focus_run_id or state.get("latest_run_id")
    run_manifests = list_run_manifests(runs_dir, repo_root)
    known_run_ids = {str(run["run_id"]) for run in run_manifests}
    focus_run_exists = bool(focus_run_id and focus_run_id in known_run_ids)
    final_prompt = build_codex_prompt(
        repo_root=repo_root,
        config_path=config_path,
        state_path=state_path,
        prompt_file=prompt_file,
        user_prompt=user_prompt,
        config=config,
        state=state,
        focus_run_id=focus_run_id,
        focus_run_exists=focus_run_exists,
        run_manifests=run_manifests,
    )

    model = args.model if args.model is not None else config.get("codex_model")
    sandbox = args.sandbox or config.get("codex_sandbox", "workspace-write")

    session_id, session_dir = unique_session_dir(sessions_dir)
    stdout_log = session_dir / "stdout.jsonl"
    stderr_log = session_dir / "stderr.log"
    last_message = session_dir / "last_message.txt"
    prompt_out = session_dir / "prompt.txt"
    prompt_source = session_dir / "prompt_source.txt"
    pre_snapshot = session_dir / "pre_current_snapshot"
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
        "prompt_file": display_path(prompt_file, repo_root),
        "focus_run_id": focus_run_id,
        "command": command,
        "prompt": final_prompt,
    }
    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0

    session_dir.mkdir(parents=True, exist_ok=False)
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
        "prompt": display_path(prompt_out, repo_root),
        "prompt_source": display_path(prompt_source, repo_root),
        "focus_run_id": focus_run_id,
        "pre_current_snapshot": display_path(pre_snapshot, repo_root),
        "pre_current_hash": hash_directory(pre_snapshot),
        "post_current_hash": None,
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
    manifest["post_current_hash"] = hash_directory(candidate_dir)
    write_json(manifest_path, manifest)

    state["latest_codex_session_id"] = session_id
    state["latest_codex_session_dir"] = display_path(session_dir, repo_root)
    write_json(state_path, state)

    print(f"{session_id} {manifest['status']}: {display_path(session_dir, repo_root)}")
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
