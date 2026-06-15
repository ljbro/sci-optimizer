#!/usr/bin/env python3
"""Continue a pilot run by evaluating only the train-set complement.

The resulting complement run gets a logical 150-row train view by reusing the
pilot run's scored rows plus the newly scored complement rows.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workspace.tools import iterate as it  # noqa: E402


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def safe_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def display_path(path: Path, repo_root: Path = REPO_ROOT) -> str:
    return it.display_path(path, repo_root)


def resolve_path(repo_root: Path, value: str) -> Path:
    return it.resolve_repo_path(repo_root, value)


def append_option(command: list[str], option: str, value: object | None) -> None:
    if value is not None:
        command.extend([option, str(value)])


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                if isinstance(row, dict):
                    rows.append(row)
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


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


def next_run_id(state: dict, runs_dir: Path) -> str:
    number = int(state.get("next_run_number") or 1)
    while True:
        run_id = f"run_{number:06d}"
        if not (runs_dir / run_id).exists():
            return run_id
        number += 1


def pilot_gate_path(runs_dir: Path, pilot_run_id: str) -> Path:
    return runs_dir / pilot_run_id / "analysis" / "pilot_gate" / "pilot_gate.json"


def selected_pilot_indices(runs_dir: Path, pilot_run_id: str) -> list[object]:
    gate = load_json(pilot_gate_path(runs_dir, pilot_run_id))
    selection = gate.get("selection") or {}
    indices = selection.get("selected_indices")
    if not isinstance(indices, list) or not indices:
        raise ValueError(f"No pilot selected_indices found for {pilot_run_id}")
    return indices


def derive_loop_dir(candidate_dir: Path) -> Path | None:
    if candidate_dir.parent.name == "candidates":
        return candidate_dir.parent.parent
    return None


def complement_dataset_path(
    *,
    repo_root: Path,
    runs_dir: Path,
    pilot_run_id: str,
    candidate_dir: Path,
) -> Path:
    pilot_manifest = load_json(runs_dir / pilot_run_id / "manifest.json")
    targeted = pilot_manifest.get("targeted_train") or {}
    target_path = targeted.get("target_dataset_path")
    if target_path:
        pilot_dataset_path = resolve_path(repo_root, target_path)
        name = pilot_dataset_path.name
        if name.endswith("_pilot_train.json"):
            return pilot_dataset_path.with_name(name.replace("_pilot_train.json", "_pilot_complement_train.json"))
    loop_dir = derive_loop_dir(candidate_dir)
    if loop_dir is not None:
        return loop_dir / "datasets" / f"{candidate_dir.name}_{pilot_run_id}_pilot_complement_train.json"
    return repo_root / "private_workspace" / "pilot_complements" / pilot_run_id / "complement_train.json"


def build_complement_dataset(
    *,
    train_records: list[dict],
    pilot_indices: list[object],
    output_path: Path,
) -> dict:
    pilot_keys = {it.index_key(index) for index in pilot_indices}
    complement_records = []
    matched_pilot_keys = set()
    for row_number, record in enumerate(train_records, start=1):
        idx = it.dataset_index(record, row_number)
        key = it.index_key(idx)
        if key in pilot_keys:
            matched_pilot_keys.add(key)
        else:
            complement_records.append(record)

    missing_pilot = sorted(pilot_keys - matched_pilot_keys, key=it.run_id_number)
    if missing_pilot:
        raise ValueError(f"Pilot indices not present in train dataset: {missing_pilot[:20]}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(complement_records, f, ensure_ascii=False, indent=2)
        f.write("\n")

    return {
        "schema_version": "pilot_complement_dataset.v1",
        "path": display_path(output_path),
        "train_count": len(train_records),
        "pilot_count": len(pilot_indices),
        "complement_count": len(complement_records),
        "pilot_indices": pilot_indices,
        "complement_indices": [
            it.dataset_index(record, row_number)
            for row_number, record in enumerate(complement_records, start=1)
        ],
    }


def build_run_command(
    *,
    repo_root: Path,
    args: argparse.Namespace,
    candidate_dir: Path,
    dataset_path: Path,
) -> list[str]:
    command = [
        sys.executable,
        str(repo_root / "workspace" / "tools" / "run_once.py"),
        "--config",
        args.config,
        "--state",
        args.state,
        "--candidate-dir",
        display_path(candidate_dir, repo_root),
        "--dataset-path",
        display_path(dataset_path, repo_root),
    ]
    append_option(command, "--model", args.model)
    append_option(command, "--k", args.k)
    append_option(command, "--workers", args.workers)
    append_option(command, "--dense-workers", args.dense_workers)
    append_option(command, "--dense-torch-threads", args.dense_torch_threads)
    return command


def build_eval_command(*, repo_root: Path, args: argparse.Namespace, run_id: str) -> list[str]:
    command = [
        sys.executable,
        str(repo_root / "workspace" / "tools" / "eval_once.py"),
        "--state",
        args.state,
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


def run_complement_eval(
    *,
    repo_root: Path,
    args: argparse.Namespace,
    state_path: Path,
    runs_dir: Path,
    candidate_dir: Path,
    complement_path: Path,
    logs_dir: Path,
) -> tuple[str, dict]:
    state_before = load_json(state_path)
    expected_run_id = next_run_id(state_before, runs_dir)
    run_command = build_run_command(
        repo_root=repo_root,
        args=args,
        candidate_dir=candidate_dir,
        dataset_path=complement_path,
    )
    run_result = run_step(
        repo_root=repo_root,
        command=run_command,
        stdout_path=logs_dir / "complement_run_once.stdout.log",
        stderr_path=logs_dir / "complement_run_once.stderr.log",
    )
    state_after_run = load_json(state_path)
    run_id = state_after_run.get("latest_run_id") or expected_run_id
    result = {
        "expected_run_id": expected_run_id,
        "run_id": run_id,
        "run_once": run_result,
        "eval_once": None,
    }
    if run_result["return_code"] != 0:
        return str(run_id), result

    eval_result = run_step(
        repo_root=repo_root,
        command=build_eval_command(repo_root=repo_root, args=args, run_id=str(run_id)),
        stdout_path=logs_dir / "complement_eval_once.stdout.log",
        stderr_path=logs_dir / "complement_eval_once.stderr.log",
    )
    result["eval_once"] = eval_result
    return str(run_id), result


def prediction_rows_by_key(path: Path) -> dict[str, dict]:
    rows = {}
    duplicates = []
    for row_number, row in enumerate(read_jsonl(path), start=1):
        key = it.index_key(it.result_index(row, row_number))
        if key in rows:
            duplicates.append(key)
        rows[key] = row
    if duplicates:
        raise ValueError(f"Duplicate prediction indices in {path}: {duplicates[:20]}")
    return rows


def build_composite_predictions(
    *,
    repo_root: Path,
    runs_dir: Path,
    train_records: list[dict],
    pilot_run_id: str,
    complement_run_id: str,
    output_path: Path,
) -> dict:
    pilot_manifest = load_json(runs_dir / pilot_run_id / "manifest.json")
    complement_manifest = load_json(runs_dir / complement_run_id / "manifest.json")
    pilot_predictions = prediction_rows_by_key(resolve_path(repo_root, pilot_manifest["predictions"]))
    complement_predictions = prediction_rows_by_key(resolve_path(repo_root, complement_manifest["predictions"]))
    combined = {}
    source_counts = Counter()
    for key, row in pilot_predictions.items():
        combined[key] = row
        source_counts["pilot"] += 1
    overlap = sorted(set(combined) & set(complement_predictions), key=it.run_id_number)
    if overlap:
        raise ValueError(f"Pilot/complement prediction overlap: {overlap[:20]}")
    for key, row in complement_predictions.items():
        combined[key] = row
        source_counts["complement"] += 1

    ordered_rows = []
    missing = []
    for row_number, record in enumerate(train_records, start=1):
        idx = it.dataset_index(record, row_number)
        key = it.index_key(idx)
        row = combined.get(key)
        if row is None:
            missing.append(idx)
            continue
        ordered_rows.append(row)
    if missing:
        raise ValueError(f"Missing composite prediction rows: {missing[:20]}")

    write_jsonl(output_path, ordered_rows)
    empty_count = sum(1 for row in ordered_rows if not it.has_nonempty_answer(row))
    return {
        "path": display_path(output_path, repo_root),
        "status": "completed",
        "expected_rows": len(train_records),
        "prediction_rows": len(ordered_rows),
        "unique_index_count": len({it.index_key(it.result_index(row, n)) for n, row in enumerate(ordered_rows, start=1)}),
        "duplicate_index_count": 0,
        "missing_row_count": 0,
        "unexpected_row_count": 0,
        "empty_answer_count": empty_count,
        "short_answer_count": 0,
        "incomplete_count": empty_count,
        "missing_indices": [],
        "unexpected_indices": [],
        "empty_answer_indices": [
            it.result_index(row, n)
            for n, row in enumerate(ordered_rows, start=1)
            if not it.has_nonempty_answer(row)
        ][:100],
        "short_answer_indices": [],
        "duplicate_indices": [],
        "complete": empty_count == 0 and len(ordered_rows) == len(train_records),
        "source_counts": dict(source_counts),
    }


def result_rows_by_key(rows: list[dict]) -> dict[str, dict]:
    by_key = {}
    duplicates = []
    for row_number, row in enumerate(rows, start=1):
        key = it.index_key(it.result_index(row, row_number))
        if key in by_key:
            duplicates.append(key)
        by_key[key] = row
    if duplicates:
        raise ValueError(f"Duplicate result indices: {duplicates[:20]}")
    return by_key


def materialize_staged_composite(
    *,
    repo_root: Path,
    args: argparse.Namespace,
    config: dict,
    state_path: Path,
    runs_dir: Path,
    train_records: list[dict],
    train_dataset_path: Path,
    pilot_run_id: str,
    complement_run_id: str,
    complement_dataset: dict,
) -> dict:
    pilot_rows = it.load_run_final_results(repo_root, runs_dir, pilot_run_id)
    complement_rows = it.load_run_final_results(repo_root, runs_dir, complement_run_id)
    pilot_by_key = result_rows_by_key(pilot_rows)
    complement_by_key = result_rows_by_key(complement_rows)
    overlap = sorted(set(pilot_by_key) & set(complement_by_key), key=it.run_id_number)
    if overlap:
        raise ValueError(f"Pilot/complement result overlap: {overlap[:20]}")
    candidate_rows = list(pilot_rows) + list(complement_rows)

    baseline_cache = it.ensure_best_train_cache(
        repo_root=repo_root,
        config=config,
        state_path=state_path,
        runs_dir=runs_dir,
        dataset_path=train_dataset_path,
        dataset_records=train_records,
    )
    baseline_rows = it.load_best_cache_rows(repo_root, baseline_cache)
    composite_rows, diagnostics = it.build_index_composite_train_result(
        train_records=train_records,
        baseline_rows=baseline_rows,
        candidate_rows=candidate_rows,
    )
    diagnostics["staged_segments"] = [
        {
            "role": "pilot",
            "run_id": pilot_run_id,
            "count": len(pilot_rows),
            "indices": sorted(pilot_by_key, key=it.run_id_number),
        },
        {
            "role": "complement",
            "run_id": complement_run_id,
            "count": len(complement_rows),
            "indices": sorted(complement_by_key, key=it.run_id_number),
        },
    ]
    diagnostics["complement_dataset"] = complement_dataset
    if diagnostics.get("source_counts", {}).get("candidate") != len(train_records):
        raise ValueError(f"Composite is not fully covered by candidate rows: {diagnostics}")

    scope = {
        "schema_version": "pilot_staged_scope.v1",
        "affected_topics": ["ALL"],
        "pilot_run_id": pilot_run_id,
        "complement_run_id": complement_run_id,
        "pilot_count": len(pilot_rows),
        "complement_count": len(complement_rows),
        "train_count": len(train_records),
        "reuse": "pilot_rows_reused_with_complement_rows",
    }
    target_dataset_manifest = {
        "schema_version": "pilot_staged_target_dataset.v1",
        "path": display_path(train_dataset_path, repo_root),
        "count": len(train_records),
        "dataset_hash": it.dataset_hash_for_records(train_records),
        "segments": diagnostics["staged_segments"],
    }

    summary = it.materialize_composite_train_result(
        repo_root=repo_root,
        runs_dir=runs_dir,
        run_id=complement_run_id,
        train_records=train_records,
        target_dataset_manifest=target_dataset_manifest,
        scope=scope,
        baseline_cache=baseline_cache,
        candidate_rows=candidate_rows,
        composite_rows=composite_rows,
        diagnostics=diagnostics,
        evaluation_mode="pilot_staged_composite",
    )

    analysis_dir = runs_dir / complement_run_id / "analysis" / "targeted_train"
    prediction_quality = build_composite_predictions(
        repo_root=repo_root,
        runs_dir=runs_dir,
        train_records=train_records,
        pilot_run_id=pilot_run_id,
        complement_run_id=complement_run_id,
        output_path=analysis_dir / "composite_predictions.jsonl",
    )
    manifest_path = runs_dir / complement_run_id / "manifest.json"
    manifest = load_json(manifest_path)
    manifest["predictions"] = prediction_quality["path"]
    manifest["prediction_quality"] = prediction_quality
    manifest.setdefault("targeted_train", {})["composite_predictions_path"] = prediction_quality["path"]
    manifest.setdefault("targeted_train", {})["staged_segments"] = diagnostics["staged_segments"]
    write_json(manifest_path, manifest)
    summary["composite_predictions"] = prediction_quality
    summary_path = analysis_dir / "composite_summary.json"
    write_json(summary_path, summary)
    return summary


def gate_args_from(args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        config=args.config,
        state=args.state,
        dataset_path=None,
        model=args.model,
        k=args.k,
        workers=args.workers,
        dense_workers=args.dense_workers,
        dense_torch_threads=args.dense_torch_threads,
        limit=None,
        official_eval=args.official_eval,
        user_id=args.user_id,
        add_to_leaderboard=args.add_to_leaderboard,
    )


def run_gate(
    *,
    repo_root: Path,
    args: argparse.Namespace,
    config: dict,
    state_path: Path,
    runs_dir: Path,
    candidate_dir: Path,
    complement_run_id: str,
    train_summary: dict,
    logs_dir: Path,
) -> dict:
    policy = it.validation_gate_policy(config)
    gate = it.run_generalization_gate(
        repo_root=repo_root,
        args=gate_args_from(args),
        config=config,
        state_path=state_path,
        runs_dir=runs_dir,
        loop_logs=logs_dir,
        candidate_dir=candidate_dir,
        candidate_train_summary=train_summary,
        policy=policy,
        label=f"{complement_run_id}_pilot_staged",
    )
    try:
        change_eval = it.write_candidate_change_evaluation(
            repo_root=repo_root,
            config=config,
            runs_dir=runs_dir,
            candidate_run_id=complement_run_id,
            candidate_dir=candidate_dir,
            gate=gate,
            proposal_gate=None,
        )
    except Exception as exc:
        change_eval = {"status": "failed", "error": str(exc)}
    gate["change_evaluation"] = change_eval
    return gate


def continuation_record_paths(repo_root: Path, pilot_run_id: str, complement_run_id: str | None) -> dict[str, Path]:
    private_dir = repo_root / "private_workspace" / "pilot_complements" / pilot_run_id
    public_dir = repo_root / "workspace" / "runs" / (complement_run_id or pilot_run_id) / "analysis" / "pilot_complement"
    return {
        "private_dir": private_dir,
        "public_dir": public_dir,
        "private_record": private_dir / "continuation.json",
        "public_record": public_dir / "continuation_public.json",
        "private_gate": private_dir / "generalization_gate.json",
        "public_gate": public_dir / "generalization_gate_public.json",
    }


def public_continuation(record: dict) -> dict:
    public = json.loads(json.dumps(record))
    if "generalization_gate" in public:
        public["generalization_gate"] = it.public_generalization_gate(public.get("generalization_gate"))
    return public


def execute(args: argparse.Namespace, job_record_path: Path | None = None) -> int:
    repo_root = REPO_ROOT
    config_path = resolve_path(repo_root, args.config)
    state_path = resolve_path(repo_root, args.state)
    config = load_json(config_path)
    runs_dir = resolve_path(repo_root, config["runs_dir"])
    train_dataset_path = resolve_path(repo_root, args.dataset_path or config["dataset_path"])
    train_records = it.load_dataset_records(train_dataset_path)

    pilot_manifest = load_json(runs_dir / args.pilot_run_id / "manifest.json")
    candidate_dir = resolve_path(repo_root, args.candidate_dir or pilot_manifest["candidate_dir"])
    pilot_indices = selected_pilot_indices(runs_dir, args.pilot_run_id)
    complement_path = resolve_path(
        repo_root,
        args.complement_dataset_path,
    ) if args.complement_dataset_path else complement_dataset_path(
        repo_root=repo_root,
        runs_dir=runs_dir,
        pilot_run_id=args.pilot_run_id,
        candidate_dir=candidate_dir,
    )
    complement_dataset = build_complement_dataset(
        train_records=train_records,
        pilot_indices=pilot_indices,
        output_path=complement_path,
    )

    logs_dir = resolve_path(repo_root, args.logs_dir) if args.logs_dir else (
        repo_root / "private_workspace" / "pilot_complements" / args.pilot_run_id / "logs"
    )
    if job_record_path is not None:
        logs_dir = job_record_path.parent / "logs"

    plan = {
        "schema_version": "pilot_complement_continuation.v1",
        "status": "planned" if args.dry_run else "running",
        "started_at": utc_now(),
        "pilot_run_id": args.pilot_run_id,
        "candidate_dir": display_path(candidate_dir, repo_root),
        "train_dataset": display_path(train_dataset_path, repo_root),
        "complement_dataset": complement_dataset,
        "logs_dir": display_path(logs_dir, repo_root),
        "reuse": {
            "pilot_rows_reused": len(pilot_indices),
            "new_rows_to_evaluate": complement_dataset["complement_count"],
            "logical_train_rows": len(train_records),
        },
        "complement_run": None,
        "composite_summary": None,
        "generalization_gate": None,
    }
    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0

    paths = continuation_record_paths(repo_root, args.pilot_run_id, args.complement_run_id)
    write_json(paths["private_record"], plan)
    write_json(paths["public_record"], public_continuation(plan))

    complement_run_id = args.complement_run_id
    if complement_run_id is None:
        complement_run_id, complement_run = run_complement_eval(
            repo_root=repo_root,
            args=args,
            state_path=state_path,
            runs_dir=runs_dir,
            candidate_dir=candidate_dir,
            complement_path=complement_path,
            logs_dir=logs_dir,
        )
        plan["complement_run"] = complement_run
        paths = continuation_record_paths(repo_root, args.pilot_run_id, complement_run_id)
        write_json(paths["private_record"], plan)
        write_json(paths["public_record"], public_continuation(plan))
        if (complement_run.get("run_once") or {}).get("return_code") != 0:
            plan["status"] = "failed"
            plan["reason"] = "complement_run_once_failed"
            write_json(paths["private_record"], plan)
            write_json(paths["public_record"], public_continuation(plan))
            return int((complement_run.get("run_once") or {}).get("return_code") or 1)
        if (complement_run.get("eval_once") or {}).get("return_code") != 0:
            plan["status"] = "failed"
            plan["reason"] = "complement_eval_once_failed"
            write_json(paths["private_record"], plan)
            write_json(paths["public_record"], public_continuation(plan))
            return int((complement_run.get("eval_once") or {}).get("return_code") or 1)
    else:
        plan["complement_run"] = {
            "run_id": complement_run_id,
            "reused": True,
        }

    composite_summary = materialize_staged_composite(
        repo_root=repo_root,
        args=args,
        config=config,
        state_path=state_path,
        runs_dir=runs_dir,
        train_records=train_records,
        train_dataset_path=train_dataset_path,
        pilot_run_id=args.pilot_run_id,
        complement_run_id=complement_run_id,
        complement_dataset=complement_dataset,
    )
    train_summary = it.run_summary(repo_root, runs_dir, complement_run_id)
    plan["composite_summary"] = {
        "run_id": complement_run_id,
        "seed": (train_summary or {}).get("seed"),
        "acc": (train_summary or {}).get("acc"),
        "dataset_count": (train_summary or {}).get("dataset_count"),
        "actual_evaluated_count": (train_summary or {}).get("actual_evaluated_count"),
        "evaluation_mode": (train_summary or {}).get("evaluation_mode"),
        "summary_path": display_path(
            runs_dir / complement_run_id / "analysis" / "targeted_train" / "composite_summary.json",
            repo_root,
        ),
        "prediction_quality": composite_summary.get("composite_predictions"),
    }

    if not args.no_gate:
        gate = run_gate(
            repo_root=repo_root,
            args=args,
            config=config,
            state_path=state_path,
            runs_dir=runs_dir,
            candidate_dir=candidate_dir,
            complement_run_id=complement_run_id,
            train_summary=train_summary or {},
            logs_dir=logs_dir,
        )
        plan["generalization_gate"] = gate
        write_json(paths["private_gate"], gate)
        write_json(paths["public_gate"], it.public_generalization_gate(gate))

    plan["status"] = "completed"
    plan["finished_at"] = utc_now()
    write_json(paths["private_record"], plan)
    write_json(paths["public_record"], public_continuation(plan))
    if job_record_path is not None:
        record = load_json(job_record_path)
        record["result"] = {
            "pilot_run_id": args.pilot_run_id,
            "complement_run_id": complement_run_id,
            "continuation": display_path(paths["private_record"], repo_root),
            "public_continuation": display_path(paths["public_record"], repo_root),
        }
        write_json(job_record_path, record)
    print(json.dumps(public_continuation(plan), ensure_ascii=False, indent=2))
    return 0


def proc_cmdline(pid: int) -> str:
    try:
        data = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return ""
    return data.replace(b"\0", b" ").decode("utf-8", errors="replace").strip()


def find_running_target_processes(repo_root: Path) -> list[dict[str, object]]:
    markers = [
        str((repo_root / "workspace/tools/run_once.py").resolve()),
        str((repo_root / "workspace/tools/eval_once.py").resolve()),
        str((repo_root / "workspace/tools/iterate.py").resolve()),
        str((repo_root / "workspace/tools/continue_pilot_complement.py").resolve()),
        "workspace/tools/run_once.py",
        "workspace/tools/eval_once.py",
        "workspace/tools/iterate.py",
        "workspace/tools/continue_pilot_complement.py",
    ]
    current_pid = os.getpid()
    matches = []
    for proc_dir in Path("/proc").iterdir():
        if not proc_dir.name.isdigit():
            continue
        pid = int(proc_dir.name)
        if pid == current_pid:
            continue
        cmdline = proc_cmdline(pid)
        if not cmdline:
            continue
        if "workspace/tools/continue_pilot_complement.py" in cmdline and (
            "--background" in cmdline or "--dry-run" in cmdline
        ):
            continue
        if any(marker in cmdline for marker in markers):
            matches.append({"pid": pid, "cmdline": cmdline})
    return sorted(matches, key=lambda item: int(item["pid"]))


def update_job_record(path: Path, **updates: object) -> dict:
    record = load_json(path)
    record.update(updates)
    write_json(path, record)
    return record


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


def background_command_from_args(args: argparse.Namespace, record_path: Path) -> list[str]:
    command = [
        sys.executable,
        str(REPO_ROOT / "workspace" / "tools" / "continue_pilot_complement.py"),
        "--pilot-run-id",
        args.pilot_run_id,
        "--config",
        args.config,
        "--state",
        args.state,
        "--official-eval",
        args.official_eval,
        "--user-id",
        str(args.user_id),
        "--job-record",
        str(record_path),
    ]
    append_option(command, "--candidate-dir", args.candidate_dir)
    append_option(command, "--dataset-path", args.dataset_path)
    append_option(command, "--complement-dataset-path", args.complement_dataset_path)
    append_option(command, "--complement-run-id", args.complement_run_id)
    append_option(command, "--model", args.model)
    append_option(command, "--k", args.k)
    append_option(command, "--workers", args.workers)
    append_option(command, "--dense-workers", args.dense_workers)
    append_option(command, "--dense-torch-threads", args.dense_torch_threads)
    if args.add_to_leaderboard:
        command.append("--add-to-leaderboard")
    if args.no_gate:
        command.append("--no-gate")
    return command


def start_background(args: argparse.Namespace) -> int:
    repo_root = REPO_ROOT
    existing = find_running_target_processes(repo_root)
    if existing and not args.allow_existing:
        print("Refusing to start: a target evaluation process is already running.", file=sys.stderr)
        for item in existing:
            print(f"- pid={item['pid']} cmd={item['cmdline']}", file=sys.stderr)
        print("Use --allow-existing only if this parallel run is intentional.", file=sys.stderr)
        return 2

    job_root = repo_root / "private_workspace" / "background_jobs"
    suffix = args.job_name or f"pilot_complement_{args.pilot_run_id}_{safe_timestamp()}"
    job_dir = job_root / suffix
    counter = 2
    while job_dir.exists():
        job_dir = job_root / f"{suffix}_{counter}"
        counter += 1
    job_dir.mkdir(parents=True, exist_ok=False)

    stdout_path = job_dir / "stdout.log"
    stderr_path = job_dir / "stderr.log"
    supervisor_log_path = job_dir / "supervisor.log"
    record_path = job_dir / "job.json"
    command = background_command_from_args(args, record_path)
    record = {
        "schema_version": "pilot_complement_background_job.v1",
        "created_at": utc_now(),
        "status": "starting",
        "repo_root": str(repo_root),
        "command": command,
        "pid": None,
        "supervisor_pid": None,
        "child_pid": None,
        "stdout": display_path(stdout_path, repo_root),
        "stderr": display_path(stderr_path, repo_root),
        "supervisor_log": display_path(supervisor_log_path, repo_root),
        "existing_target_processes": existing,
    }
    write_json(record_path, record)

    supervisor_command = [
        sys.executable,
        str(REPO_ROOT / "workspace" / "tools" / "continue_pilot_complement.py"),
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
    write_json(record_path, record)
    time.sleep(1.0)
    return_code = process.poll()
    record = load_json(record_path)
    if return_code is not None:
        record["supervisor_return_code"] = return_code
        record.setdefault("finished_at", utc_now())
        write_json(record_path, record)
        print(f"Background job exited immediately with code {return_code}: {record_path}", file=sys.stderr)
        return return_code or 1

    child_pid = record.get("child_pid")
    if child_pid:
        print(f"Started pilot complement supervisor_pid={process.pid} child_pid={child_pid}")
    else:
        print(f"Started pilot complement supervisor_pid={process.pid}")
    print(f"Job: {display_path(record_path, repo_root)}")
    print(f"Stdout: {display_path(stdout_path, repo_root)}")
    print(f"Stderr: {display_path(stderr_path, repo_root)}")
    print(f"Supervisor log: {display_path(supervisor_log_path, repo_root)}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Continue a pilot run by evaluating its train complement.")
    parser.add_argument("--supervise-job", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--job-record", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--pilot-run-id", default=None, help="Pilot run id whose scored rows should be reused.")
    parser.add_argument("--candidate-dir", default=None, help="Candidate dir; defaults to the pilot run manifest.")
    parser.add_argument("--config", default="workspace/config.json", help="Workspace config JSON path.")
    parser.add_argument("--state", default="workspace/state.json", help="Workspace state JSON path.")
    parser.add_argument("--official-eval", default="official_eval.py", help="official_eval.py path.")
    parser.add_argument("--dataset-path", default=None, help="Full train dataset path; defaults to config dataset_path.")
    parser.add_argument("--complement-dataset-path", default=None, help="Where to write/read the complement dataset.")
    parser.add_argument("--complement-run-id", default=None, help="Reuse an existing complement run instead of evaluating.")
    parser.add_argument("--logs-dir", default=None, help="Foreground log directory.")
    parser.add_argument("--model", default=None, help="Override inference model.")
    parser.add_argument("--k", type=int, default=None, help="Override pass@k.")
    parser.add_argument("--workers", type=int, default=None, help="Override concurrent API workers.")
    parser.add_argument("--dense-workers", type=int, default=None, help="Override dense rerank workers.")
    parser.add_argument("--dense-torch-threads", type=int, default=None, help="Override torch threads.")
    parser.add_argument("--user-id", type=int, default=0, help="official_eval user id.")
    parser.add_argument("--add-to-leaderboard", action="store_true", help="Forward to eval_once.py.")
    parser.add_argument("--no-gate", action="store_true", help="Materialize composite but skip generalization gate.")
    parser.add_argument("--background", action="store_true", help="Run as a detached background job.")
    parser.add_argument("--job-name", default=None, help="Background job directory suffix.")
    parser.add_argument("--allow-existing", action="store_true", help="Allow launch beside an active target process.")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan and write the complement dataset only.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.supervise_job:
        return run_supervised_job(Path(args.supervise_job))
    if not args.pilot_run_id:
        raise SystemExit("--pilot-run-id is required")
    if args.background:
        return start_background(args)
    job_record_path = Path(args.job_record) if args.job_record else None
    return execute(args, job_record_path=job_record_path)


if __name__ == "__main__":
    raise SystemExit(main())
