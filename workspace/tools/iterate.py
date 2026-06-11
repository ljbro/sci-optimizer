#!/usr/bin/env python3
"""
Run one or more optimization rounds:

    reuse or evaluate the accepted best as the training baseline
    -> copy accepted best code to an isolated candidate
    -> wake Codex to edit that candidate -> evaluate candidate
    -> promote candidate to workspace/best only when the configured gate accepts it

Each loop has its own manifest under private_workspace/loops, while immutable
training inference runs remain under workspace/runs/run_* and Codex wake logs
remain under private_workspace/codex_sessions.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


SINGLE_VERIFIED_PORTFOLIO_SIZE = 1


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


def hash_dataset_for_run(path: Path, limit: int | None) -> tuple[str, int]:
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected dataset list in {path}")
    if limit is None:
        return hash_file(path), len(data)
    subset = data[:limit]
    encoded = (json.dumps(subset, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    return hashlib.sha256(encoded).hexdigest(), len(subset)


def next_loop_id(state: dict, loop_root_dir: Path) -> tuple[int, str]:
    number = int(state.get("next_loop_number") or 1)
    while True:
        loop_id = f"loop_{number:06d}"
        if (loop_root_dir / loop_id).exists():
            number += 1
            continue
        break
    return number, loop_id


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


def has_nonempty_answer(record: dict) -> bool:
    answers = record.get("llm_answer")
    return isinstance(answers, list) and any(str(answer).strip() for answer in answers)


def prediction_quality_summary(repo_root: Path, runs_dir: Path, run_id: str | None) -> dict:
    result = {
        "run_id": run_id,
        "status": "missing",
        "prediction_rows": None,
        "expected_rows": None,
        "empty_answer_count": None,
        "incomplete_count": None,
        "complete": False,
    }
    if not run_id:
        return result
    manifest_path = runs_dir / run_id / "manifest.json"
    if not manifest_path.exists():
        return result
    manifest = load_json(manifest_path)
    result["expected_rows"] = manifest.get("dataset_count")
    predictions_value = manifest.get("predictions")
    if not predictions_value:
        result["status"] = "missing_predictions_path"
        return result
    predictions_path = resolve_repo_path(repo_root, predictions_value)
    if not predictions_path.exists():
        result["status"] = "missing_predictions_file"
        return result
    rows = []
    try:
        with predictions_path.open(encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
    except (OSError, json.JSONDecodeError):
        result["status"] = "unreadable_predictions"
        return result
    empty_count = sum(1 for row in rows if not has_nonempty_answer(row))
    expected_rows = result["expected_rows"]
    missing_count = 0
    if isinstance(expected_rows, int):
        missing_count = max(0, expected_rows - len(rows))
    incomplete_count = empty_count + missing_count
    result.update(
        {
            "status": "completed",
            "prediction_rows": len(rows),
            "empty_answer_count": empty_count,
            "incomplete_count": incomplete_count,
            "complete": incomplete_count == 0
            and (not isinstance(expected_rows, int) or len(rows) == expected_rows),
        }
    )
    return result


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


def effective_verified_portfolio_size(_args: argparse.Namespace | None = None) -> int:
    return SINGLE_VERIFIED_PORTFOLIO_SIZE


def to_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def official_table_rows_from_text(text: str) -> dict[str, dict]:
    rows = {}
    for line in text.splitlines():
        if "|" not in line:
            continue
        cells = [cell.strip() for cell in line.split("|")]
        if len(cells) < 4:
            continue
        topic = cells[0]
        if not topic or topic in {"Topic", "---"}:
            continue
        try:
            count = int(cells[1])
            seed = float(cells[2])
            acc = float(cells[3].rstrip("%"))
        except ValueError:
            continue
        rows[topic] = {
            "count": count,
            "seed": seed,
            "acc": acc,
        }
    return rows


def official_table_rows_from_eval(eval_dir: Path, logs_dir: Path) -> dict[str, dict]:
    candidates = [
        logs_dir / "official_eval.log",
        eval_dir / "predictions_official_eval" / "results.log",
    ]
    for candidate in candidates:
        if not candidate.exists():
            continue
        rows = official_table_rows_from_text(candidate.read_text(encoding="utf-8", errors="replace"))
        if rows.get("Overall"):
            return rows
    return {}


def run_id_number(run_id: str | None) -> int:
    if not run_id:
        return -1
    match = re.search(r"(\d+)$", str(run_id))
    return int(match.group(1)) if match else -1


def rounded_delta(candidate_value: object, baseline_value: object) -> float | None:
    candidate = to_float(candidate_value)
    baseline = to_float(baseline_value)
    if candidate is None or baseline is None:
        return None
    return round(candidate - baseline, 6)


def summary_overall_metrics(summary: dict | None) -> dict:
    if not isinstance(summary, dict):
        return {"run_id": None, "count": None, "seed": None, "acc": None}
    overall = summary.get("overall") if isinstance(summary.get("overall"), dict) else summary
    return {
        "run_id": summary.get("run_id"),
        "count": overall.get("count") or summary.get("dataset_count"),
        "seed": to_float(overall.get("seed")),
        "acc": to_float(overall.get("acc")),
    }


def overall_metric_delta(baseline: dict | None, candidate: dict | None) -> dict:
    baseline_metrics = summary_overall_metrics(baseline)
    candidate_metrics = summary_overall_metrics(candidate)
    return {
        "baseline": baseline_metrics,
        "candidate": candidate_metrics,
        "delta": {
            "seed": rounded_delta(candidate_metrics.get("seed"), baseline_metrics.get("seed")),
            "acc": rounded_delta(candidate_metrics.get("acc"), baseline_metrics.get("acc")),
        },
    }


def train_topic_rows_for_run(repo_root: Path, runs_dir: Path, run_id: str | None) -> dict[str, dict]:
    if not run_id:
        return {}
    run_dir = runs_dir / run_id
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        return {}
    try:
        manifest = load_json(manifest_path)
    except (OSError, json.JSONDecodeError):
        return {}
    eval_dir = resolve_repo_path(repo_root, manifest.get("eval_dir", str(run_dir / "eval")))
    rows = official_table_rows_from_eval(eval_dir, run_dir / "logs")
    return {topic: row for topic, row in rows.items() if topic != "Overall"}


def validation_topic_rows(summary: dict | None) -> dict[str, dict]:
    if not isinstance(summary, dict):
        return {}
    topics = summary.get("topics") or {}
    return topics if isinstance(topics, dict) else {}


def topic_metric_deltas(baseline_topics: dict, candidate_topics: dict) -> list[dict]:
    rows = []
    for topic in sorted(set(baseline_topics) | set(candidate_topics)):
        baseline = baseline_topics.get(topic) or {}
        candidate = candidate_topics.get(topic) or {}
        rows.append(
            {
                "topic": topic,
                "count": candidate.get("count") or baseline.get("count"),
                "baseline_seed": to_float(baseline.get("seed")),
                "candidate_seed": to_float(candidate.get("seed")),
                "delta_seed": rounded_delta(candidate.get("seed"), baseline.get("seed")),
                "baseline_acc": to_float(baseline.get("acc")),
                "candidate_acc": to_float(candidate.get("acc")),
                "delta_acc": rounded_delta(candidate.get("acc"), baseline.get("acc")),
            }
        )
    return rows


def strongest_topic_changes(
    rows: list[dict],
    *,
    split: str,
    metric: str,
    direction: str,
    limit: int = 5,
) -> list[dict]:
    delta_key = f"delta_{metric}"
    baseline_key = f"baseline_{metric}"
    candidate_key = f"candidate_{metric}"
    numeric_rows = [row for row in rows if to_float(row.get(delta_key)) is not None]
    reverse = direction == "improvement"
    if reverse:
        filtered = [row for row in numeric_rows if to_float(row.get(delta_key)) > 0]
    else:
        filtered = [row for row in numeric_rows if to_float(row.get(delta_key)) < 0]
    filtered.sort(key=lambda row: to_float(row.get(delta_key)) or 0.0, reverse=reverse)
    return [
        {
            "split": split,
            "topic": row.get("topic"),
            "metric": metric,
            "count": row.get("count"),
            "baseline": row.get(baseline_key),
            "candidate": row.get(candidate_key),
            "delta": row.get(delta_key),
        }
        for row in filtered[:limit]
    ]


def proposal_gate_summary_for_analysis(proposal_gate: dict | None) -> dict:
    if not isinstance(proposal_gate, dict):
        return {}
    decision_summary_value = proposal_gate.get("decision_summary") or {}
    return {
        "gate_id": proposal_gate.get("gate_id"),
        "proposal_gate_dir": proposal_gate.get("proposal_gate_dir"),
        "decision": proposal_gate.get("decision_status") or decision_summary_value.get("decision"),
        "selected_proposal_id": proposal_gate.get("selected_proposal_id")
        or decision_summary_value.get("selected_proposal_id"),
        "selected_title": decision_summary_value.get("selected_title"),
        "implementation_instruction": decision_summary_value.get("implementation_instruction"),
        "reject_reason": decision_summary_value.get("reject_reason"),
    }


def prediction_quality_for_analysis(
    repo_root: Path,
    runs_dir: Path,
    policy: dict,
    gate: dict,
    candidate_run_id: str | None,
) -> dict:
    private_runs_dir = resolve_repo_path(repo_root, policy["private_eval_dir"]) / "validation_runs"
    candidate_quality = ((gate.get("candidate") or {}).get("prediction_quality") or {})
    return {
        "train": candidate_quality.get("train")
        or prediction_quality_summary(repo_root, runs_dir, candidate_run_id),
        "validation": candidate_quality.get("validation")
        or prediction_quality_summary(
            repo_root,
            private_runs_dir,
            (((gate.get("candidate") or {}).get("validation_summary") or {}).get("run_id")),
        ),
    }


def copy_candidate_change_manifest(
    *,
    repo_root: Path,
    candidate_dir: Path | None,
    analysis_dir: Path,
) -> dict | None:
    if candidate_dir is None:
        return None
    source = candidate_dir / "change_manifest.json"
    if not source.exists():
        return None
    destination = analysis_dir / "change_manifest.json"
    record = {
        "source": display_path(source, repo_root),
        "path": display_path(destination, repo_root),
        "status": "copied",
        "json_valid": False,
    }
    try:
        data = load_json(source)
        record["json_valid"] = isinstance(data, dict)
        write_json(destination, data if isinstance(data, dict) else {"raw": data})
    except Exception as exc:
        record["status"] = "copied_raw"
        record["error"] = str(exc)
        destination.write_text(source.read_text(encoding="utf-8", errors="replace"), encoding="utf-8")
    return record


def public_change_evaluation(change_eval: dict) -> dict:
    train_topics = (change_eval.get("group_deltas") or {}).get("train_topics") or []
    return {
        "schema_version": "change_evaluation_public.v1",
        "generated_at": change_eval.get("generated_at"),
        "candidate_run_id": change_eval.get("candidate_run_id"),
        "baseline_run_id": change_eval.get("baseline_run_id"),
        "status": change_eval.get("status"),
        "accepted": change_eval.get("accepted"),
        "gate_reason": change_eval.get("gate_reason"),
        "failed_checks": change_eval.get("failed_checks") or [],
        "missing_checks": change_eval.get("missing_checks") or [],
        "selected_proposal": change_eval.get("selected_proposal") or {},
        "overall_delta": {
            "train": (change_eval.get("overall_delta") or {}).get("train"),
            "validation": {
                "redacted": True,
                "reason": "private_validation_metrics_are_verifier_only",
                "outcome": {
                    "status": change_eval.get("status"),
                    "accepted": change_eval.get("accepted"),
                    "gate_reason": change_eval.get("gate_reason"),
                    "failed_checks": change_eval.get("failed_checks") or [],
                },
            },
        },
        "group_deltas": {
            "train_topics": train_topics,
            "validation_topics": redacted_validation_marker(),
        },
        "strong_improvements": [
            item for item in change_eval.get("strong_improvements") or [] if item.get("split") == "train"
        ],
        "strong_regressions": [
            item for item in change_eval.get("strong_regressions") or [] if item.get("split") == "train"
        ],
        "prediction_quality": {
            "train": ((change_eval.get("prediction_quality") or {}).get("train") or {}),
            "validation": {
                "redacted": True,
                "complete": (((change_eval.get("prediction_quality") or {}).get("validation") or {}).get("complete")),
                "status": (((change_eval.get("prediction_quality") or {}).get("validation") or {}).get("status")),
            },
        },
        "change_manifest": change_eval.get("change_manifest"),
    }


def metric_delta_text(delta: dict | None) -> str:
    if not isinstance(delta, dict):
        return "n/a"
    seed = ((delta.get("delta") or {}).get("seed"))
    acc = ((delta.get("delta") or {}).get("acc"))
    return f"seed {seed if seed is not None else 'n/a'}, acc {acc if acc is not None else 'n/a'}"


def write_score_delta_markdown(path: Path, change_eval: dict, *, public: bool) -> None:
    overall = change_eval.get("overall_delta") or {}
    train = overall.get("train") or {}
    validation = overall.get("validation") or {}
    lines = [
        "# Candidate Change Evaluation",
        "",
        f"- Candidate run: `{change_eval.get('candidate_run_id')}`",
        f"- Baseline run: `{change_eval.get('baseline_run_id')}`",
        f"- Status: `{change_eval.get('status')}`",
        f"- Accepted: `{change_eval.get('accepted')}`",
        f"- Gate reason: `{change_eval.get('gate_reason')}`",
        f"- Selected proposal: `{((change_eval.get('selected_proposal') or {}).get('selected_proposal_id') or '')}`",
        "",
        "## Overall Delta",
        "",
        "| Split | Baseline seed | Candidate seed | Delta seed | Baseline acc | Candidate acc | Delta acc |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    train_baseline = train.get("baseline") or {}
    train_candidate = train.get("candidate") or {}
    train_delta = train.get("delta") or {}
    lines.append(
        "| train | "
        f"{train_baseline.get('seed')} | {train_candidate.get('seed')} | {train_delta.get('seed')} | "
        f"{train_baseline.get('acc')} | {train_candidate.get('acc')} | {train_delta.get('acc')} |"
    )
    if public:
        lines.append("| validation | redacted | redacted | redacted | redacted | redacted | redacted |")
    else:
        validation_baseline = validation.get("baseline") or {}
        validation_candidate = validation.get("candidate") or {}
        validation_delta = validation.get("delta") or {}
        lines.append(
            "| validation | "
            f"{validation_baseline.get('seed')} | {validation_candidate.get('seed')} | {validation_delta.get('seed')} | "
            f"{validation_baseline.get('acc')} | {validation_candidate.get('acc')} | {validation_delta.get('acc')} |"
        )

    failed = change_eval.get("failed_checks") or []
    missing = change_eval.get("missing_checks") or []
    lines.extend(
        [
            "",
            "## Failed Checks",
            "",
            markdown_bullets(failed + [f"missing:{item}" for item in missing]),
            "",
            "## Strong Train Improvements",
            "",
            markdown_bullets(
                [
                    f"{item.get('topic')} {item.get('metric')} delta={item.get('delta')}"
                    for item in change_eval.get("strong_improvements") or []
                    if item.get("split") == "train"
                ]
            ),
            "",
            "## Strong Train Regressions",
            "",
            markdown_bullets(
                [
                    f"{item.get('topic')} {item.get('metric')} delta={item.get('delta')}"
                    for item in change_eval.get("strong_regressions") or []
                    if item.get("split") == "train"
                ]
            ),
        ]
    )
    if not public:
        lines.extend(
            [
                "",
                "## Strong Validation Improvements",
                "",
                markdown_bullets(
                    [
                        f"{item.get('topic')} {item.get('metric')} delta={item.get('delta')}"
                        for item in change_eval.get("strong_improvements") or []
                        if item.get("split") == "validation"
                    ]
                ),
                "",
                "## Strong Validation Regressions",
                "",
                markdown_bullets(
                    [
                        f"{item.get('topic')} {item.get('metric')} delta={item.get('delta')}"
                        for item in change_eval.get("strong_regressions") or []
                        if item.get("split") == "validation"
                    ]
                ),
            ]
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def write_candidate_change_evaluation(
    *,
    repo_root: Path,
    config: dict,
    runs_dir: Path,
    candidate_run_id: str,
    candidate_dir: Path | None,
    gate: dict,
    proposal_gate: dict | None = None,
) -> dict:
    run_dir = runs_dir / candidate_run_id
    public_analysis_dir = run_dir / "analysis"
    private_analysis_dir = resolve_repo_path(
        repo_root,
        config.get("private_analysis_dir", "private_workspace/run_analysis"),
    ) / candidate_run_id
    public_analysis_dir.mkdir(parents=True, exist_ok=True)
    private_analysis_dir.mkdir(parents=True, exist_ok=True)
    baseline_train_summary = ((gate.get("baseline") or {}).get("train_summary") or {})
    candidate_train_summary = ((gate.get("candidate") or {}).get("train_summary") or {})
    baseline_run_id = baseline_train_summary.get("run_id")
    candidate_validation_summary = (gate.get("candidate") or {}).get("validation_summary")
    baseline_validation_summary = (gate.get("baseline") or {}).get("validation_summary")
    policy = gate.get("policy") or validation_gate_policy(config)
    train_topic_deltas = topic_metric_deltas(
        train_topic_rows_for_run(repo_root, runs_dir, baseline_run_id),
        train_topic_rows_for_run(repo_root, runs_dir, candidate_run_id),
    )
    validation_topic_deltas = topic_metric_deltas(
        validation_topic_rows(baseline_validation_summary),
        validation_topic_rows(candidate_validation_summary),
    )
    acceptance_decision = gate.get("acceptance_decision") or {}
    change_eval = {
        "schema_version": "change_evaluation.v1",
        "generated_at": utc_now(),
        "candidate_run_id": candidate_run_id,
        "baseline_run_id": baseline_run_id,
        "status": gate.get("status"),
        "accepted": bool(gate.get("accepted")),
        "gate_reason": gate.get("reason"),
        "selected_proposal": proposal_gate_summary_for_analysis(proposal_gate),
        "overall_delta": {
            "train": overall_metric_delta(baseline_train_summary, candidate_train_summary),
            "validation": overall_metric_delta(baseline_validation_summary, candidate_validation_summary),
        },
        "group_deltas": {
            "train_topics": train_topic_deltas,
            "validation_topics": validation_topic_deltas,
        },
        "strong_improvements": (
            strongest_topic_changes(train_topic_deltas, split="train", metric="seed", direction="improvement")
            + strongest_topic_changes(validation_topic_deltas, split="validation", metric="seed", direction="improvement")
        ),
        "strong_regressions": (
            strongest_topic_changes(train_topic_deltas, split="train", metric="seed", direction="regression")
            + strongest_topic_changes(validation_topic_deltas, split="validation", metric="seed", direction="regression")
        ),
        "failed_checks": acceptance_decision.get("failed_checks") or [],
        "missing_checks": acceptance_decision.get("missing_checks") or [],
        "prediction_quality": prediction_quality_for_analysis(
            repo_root,
            runs_dir,
            policy,
            gate,
            candidate_run_id,
        ),
        "change_manifest": None,
    }
    change_eval["change_manifest"] = copy_candidate_change_manifest(
        repo_root=repo_root,
        candidate_dir=candidate_dir,
        analysis_dir=public_analysis_dir,
    )
    full_path = private_analysis_dir / "change_evaluation.json"
    public_path = public_analysis_dir / "change_evaluation_public.json"
    full_markdown_path = private_analysis_dir / "score_delta.md"
    public_markdown_path = public_analysis_dir / "score_delta_public.md"
    write_json(full_path, change_eval)
    public_eval = public_change_evaluation(change_eval)
    write_json(public_path, public_eval)
    write_score_delta_markdown(full_markdown_path, change_eval, public=False)
    write_score_delta_markdown(public_markdown_path, public_eval, public=True)
    return {
        "analysis_dir": display_path(public_analysis_dir, repo_root),
        "private_analysis_dir": display_path(private_analysis_dir, repo_root),
        "change_evaluation": display_path(full_path, repo_root),
        "change_evaluation_public": display_path(public_path, repo_root),
        "score_delta": display_path(full_markdown_path, repo_root),
        "score_delta_public": display_path(public_markdown_path, repo_root),
        "change_manifest": change_eval["change_manifest"],
    }


def compact_attribution_record(report: dict) -> dict:
    return {
        "candidate_run_id": report.get("candidate_run_id"),
        "baseline_run_id": report.get("baseline_run_id"),
        "generated_at": report.get("generated_at"),
        "status": report.get("status"),
        "selected_proposal": report.get("selected_proposal") or {},
        "score_summary": report.get("score_summary") or {},
        "causal_assessment": report.get("causal_assessment") or {},
        "positive_slices": (report.get("positive_slices") or [])[:5],
        "negative_slices": (report.get("negative_slices") or [])[:5],
        "salvage_recommendation": report.get("salvage_recommendation") or {},
        "do_not_repeat": (report.get("do_not_repeat") or [])[:6],
        "report_path": report.get("report_path"),
        "markdown_path": report.get("markdown_path"),
    }


def attribution_history_for_prompt(*, repo_root: Path, config: dict, state: dict) -> dict:
    runs_dir = resolve_repo_path(repo_root, config["runs_dir"])
    limit = int(config.get("attribution_history_limit") or config.get("change_history_limit", 8))
    current_baseline_run_id = state.get("accepted_best_run_id") or state.get("best_run_id")
    reports = []
    skipped_other_baseline = 0
    for path in sorted(runs_dir.glob("run_*/analysis/attribution_public.json")):
        try:
            report = load_json(path)
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(report, dict):
            continue
        if current_baseline_run_id and report.get("baseline_run_id") != current_baseline_run_id:
            skipped_other_baseline += 1
            continue
        report = dict(report)
        report.setdefault("report_path", display_path(path, repo_root))
        markdown_path = path.with_suffix(".md")
        if markdown_path.exists():
            report.setdefault("markdown_path", display_path(markdown_path, repo_root))
        reports.append(report)
    reports.sort(key=lambda item: run_id_number(item.get("candidate_run_id")), reverse=True)
    selected = reports[:limit]
    return {
        "schema_version": "attribution_history.v1",
        "generated_at": utc_now(),
        "visibility": "public_train_only_validation_redacted",
        "selection": "most_recent_rejected_candidate_attributions_against_current_accepted_best",
        "current_baseline_run_id": current_baseline_run_id,
        "skipped_other_baseline_count": skipped_other_baseline,
        "record_count": len(selected),
        "records": [compact_attribution_record(report) for report in selected],
    }


def attribution_history_markdown(history: dict) -> str:
    lines = [
        "# Rejected-Run Attribution History",
        "",
        f"- Current baseline: `{history.get('current_baseline_run_id') or ''}`",
        f"- Records: `{history.get('record_count', 0)}`",
        f"- Hidden old-baseline records: `{history.get('skipped_other_baseline_count', 0)}`",
        "",
    ]
    records = history.get("records") or []
    if not records:
        lines.append("No rejected-run attribution reports are available yet.")
        return "\n".join(lines).rstrip()
    for record in records:
        score = record.get("score_summary") or {}
        causal = record.get("causal_assessment") or {}
        salvage = record.get("salvage_recommendation") or {}
        selected = record.get("selected_proposal") or {}
        lines.extend(
            [
                f"## {record.get('candidate_run_id')} vs {record.get('baseline_run_id')}",
                "",
                f"- Selected proposal: `{selected.get('selected_proposal_id') or selected.get('id') or ''}` {selected.get('selected_title') or selected.get('title') or ''}",
                f"- Train delta: `{((score.get('train') or {}).get('delta') or {})}`",
                f"- Primary cause: {causal.get('primary_cause') or 'n/a'}",
                f"- Causal confidence: `{causal.get('confidence') or 'unknown'}`",
                f"- Salvage decision: `{salvage.get('decision') or 'unknown'}`",
                f"- Report: `{record.get('report_path') or ''}`",
                "",
            ]
        )
        positives = record.get("positive_slices") or []
        negatives = record.get("negative_slices") or []
        if positives:
            lines.extend(
                [
                    "Positive slices:",
                    "",
                    markdown_bullets(
                        [
                            f"{item.get('slice') or item.get('name')}: {item.get('evidence') or item.get('summary') or ''}"
                            for item in positives
                        ]
                    ),
                    "",
                ]
            )
        if negatives:
            lines.extend(
                [
                    "Negative slices:",
                    "",
                    markdown_bullets(
                        [
                            f"{item.get('slice') or item.get('name')}: {item.get('evidence') or item.get('summary') or ''}"
                            for item in negatives
                        ]
                    ),
                    "",
                ]
            )
    return "\n".join(lines).rstrip()


def attribution_enabled(args: argparse.Namespace, config: dict) -> bool:
    return (not getattr(args, "skip_attribution", False)) and bool(
        config.get("codex_attribution_enabled", True)
    )


def attribution_markdown_from_report(report: dict) -> str:
    selected = report.get("selected_proposal") or {}
    score = report.get("score_summary") or {}
    causal = report.get("causal_assessment") or {}
    salvage = report.get("salvage_recommendation") or {}
    lines = [
        "# Rejected Candidate Attribution",
        "",
        f"- Candidate run: `{report.get('candidate_run_id')}`",
        f"- Baseline run: `{report.get('baseline_run_id')}`",
        f"- Selected proposal: `{selected.get('selected_proposal_id') or selected.get('id') or ''}` {selected.get('selected_title') or selected.get('title') or ''}",
        f"- Status: `{report.get('status')}`",
        "",
        "## Score Summary",
        "",
        "```json",
        json.dumps(score, ensure_ascii=False, indent=2),
        "```",
        "",
        "## Causal Assessment",
        "",
        f"- Primary cause: {causal.get('primary_cause') or 'n/a'}",
        f"- Confidence: `{causal.get('confidence') or 'unknown'}`",
        f"- New logic used: `{causal.get('new_logic_used')}`",
        f"- Noise likelihood: `{causal.get('noise_likelihood') or 'unknown'}`",
        "",
        "## Positive Slices",
        "",
        markdown_bullets(
            [
                f"{item.get('slice') or item.get('name')}: {item.get('evidence') or item.get('summary') or ''}"
                for item in report.get("positive_slices") or []
            ]
        ),
        "",
        "## Negative Slices",
        "",
        markdown_bullets(
            [
                f"{item.get('slice') or item.get('name')}: {item.get('evidence') or item.get('summary') or ''}"
                for item in report.get("negative_slices") or []
            ]
        ),
        "",
        "## Salvage Recommendation",
        "",
        f"- Decision: `{salvage.get('decision') or 'unknown'}`",
        f"- Rationale: {salvage.get('rationale') or 'n/a'}",
        f"- Next experiment: {salvage.get('candidate_next_experiment') or 'n/a'}",
        "",
        "## Do Not Repeat",
        "",
        markdown_bullets([str(item) for item in report.get("do_not_repeat") or []]),
    ]
    return "\n".join(lines).rstrip() + "\n"


def materialize_attribution_from_last_message(
    *,
    repo_root: Path,
    stage: dict,
    report_path: Path,
    markdown_path: Path,
) -> bool:
    if report_path.exists():
        return False
    last_message_value = (stage.get("logs") or {}).get("last_message")
    if not last_message_value:
        return False
    last_message_path = resolve_repo_path(repo_root, last_message_value)
    if not last_message_path.exists():
        return False
    try:
        report = parse_json_object_text(last_message_path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return False
    write_json(report_path, report)
    if not markdown_path.exists():
        markdown_path.write_text(attribution_markdown_from_report(report), encoding="utf-8")
    return True


def validate_attribution_report(report_path: Path, markdown_path: Path) -> dict:
    result = {
        "json_valid": False,
        "markdown_exists": markdown_path.exists(),
        "schema_version": None,
        "required_fields_present": False,
        "error": None,
    }
    if not report_path.exists():
        result["error"] = "missing_report"
        return result
    try:
        report = load_json(report_path)
    except Exception as exc:
        result["error"] = f"unreadable_report:{exc}"
        return result
    if not isinstance(report, dict):
        result["error"] = "report_not_object"
        return result
    result["json_valid"] = True
    result["schema_version"] = report.get("schema_version")
    result["status"] = report.get("status")
    required_fields = [
        "schema_version",
        "generated_at",
        "status",
        "candidate_run_id",
        "baseline_run_id",
        "score_summary",
        "causal_assessment",
        "salvage_recommendation",
        "do_not_repeat",
        "next_proposer_guidance",
    ]
    missing = [field for field in required_fields if field not in report]
    result["required_fields_present"] = not missing
    if report.get("schema_version") != "rejection_attribution.v1":
        result["error"] = f"unexpected_schema:{report.get('schema_version')}"
    elif missing:
        result["error"] = f"missing_fields:{','.join(missing)}"
    elif not isinstance(report.get("causal_assessment"), dict):
        result["error"] = "causal_assessment_not_object"
    elif not isinstance(report.get("do_not_repeat"), list):
        result["error"] = "do_not_repeat_not_list"
    elif not isinstance(report.get("next_proposer_guidance"), list):
        result["error"] = "next_proposer_guidance_not_list"
    elif not markdown_path.exists():
        result["error"] = "missing_markdown"
    return result


def run_attribution_codex(
    *,
    repo_root: Path,
    args: argparse.Namespace,
    config: dict,
    state_path: Path,
    loop_dir: Path,
    round_index: int,
    candidate_dir: Path,
    candidate_run_id: str,
    proposal_gate: dict | None,
) -> dict:
    runs_dir = resolve_repo_path(repo_root, config["runs_dir"])
    candidate_run_dir = runs_dir / candidate_run_id
    analysis_dir = candidate_run_dir / "analysis"
    change_eval_path = analysis_dir / "change_evaluation_public.json"
    change_eval = load_json(change_eval_path) if change_eval_path.exists() else {}
    baseline_run_id = (
        change_eval.get("baseline_run_id")
        or (load_json(state_path).get("accepted_best_run_id"))
        or (load_json(state_path).get("best_run_id"))
    )
    baseline_run_dir = runs_dir / baseline_run_id if baseline_run_id else runs_dir
    attribution_dir = loop_dir / "attribution" / f"round_{round_index:03d}_{candidate_run_id}"
    attribution_dir.mkdir(parents=True, exist_ok=True)
    report_path = analysis_dir / "attribution_public.json"
    markdown_path = analysis_dir / "attribution_public.md"
    rendered_prompt_path = attribution_dir / "attribution_prompt.txt"
    record_path = attribution_dir / "record.json"
    sessions_dir = resolve_repo_path(repo_root, config.get("codex_sessions_dir", "private_workspace/codex_sessions"))
    template_file = config.get("codex_attribution_context_file", "workspace/prompts/attribution_context.txt")
    template = read_prompt_template(repo_root, template_file)
    proposal_gate = proposal_gate or {}
    proposal_gate_dir = resolve_repo_path(repo_root, proposal_gate.get("proposal_gate_dir", "")) if proposal_gate.get("proposal_gate_dir") else None
    proposal_set_path = proposal_gate_dir / "proposal_set.json" if proposal_gate_dir else None
    decision_path = proposal_gate_dir / "decision.json" if proposal_gate_dir else None
    values = {
        "repo_root": str(repo_root),
        "round_index": round_index,
        "loop_dir": display_path(loop_dir, repo_root),
        "attribution_dir": display_path(attribution_dir, repo_root),
        "report_path": display_path(report_path, repo_root),
        "markdown_path": display_path(markdown_path, repo_root),
        "candidate_run_id": candidate_run_id,
        "baseline_run_id": baseline_run_id or "",
        "candidate_run_dir": display_path(candidate_run_dir, repo_root),
        "baseline_run_dir": display_path(baseline_run_dir, repo_root) if baseline_run_id else "",
        "candidate_code_snapshot": display_path(candidate_run_dir / "code_snapshot", repo_root),
        "baseline_code_snapshot": display_path(baseline_run_dir / "code_snapshot", repo_root) if baseline_run_id else "",
        "candidate_predictions": display_path(candidate_run_dir / "outputs" / "predictions.jsonl", repo_root),
        "baseline_predictions": display_path(baseline_run_dir / "outputs" / "predictions.jsonl", repo_root) if baseline_run_id else "",
        "candidate_traces": display_path(candidate_run_dir / "traces", repo_root),
        "baseline_traces": display_path(baseline_run_dir / "traces", repo_root) if baseline_run_id else "",
        "candidate_metrics": display_path(candidate_run_dir / "eval" / "metrics.json", repo_root),
        "baseline_metrics": display_path(baseline_run_dir / "eval" / "metrics.json", repo_root) if baseline_run_id else "",
        "candidate_official_results": display_path(candidate_run_dir / "eval" / "predictions_official_eval" / "predictions_final_results.json", repo_root),
        "baseline_official_results": display_path(baseline_run_dir / "eval" / "predictions_official_eval" / "predictions_final_results.json", repo_root) if baseline_run_id else "",
        "change_evaluation_public": display_path(change_eval_path, repo_root),
        "score_delta_public": display_path(analysis_dir / "score_delta_public.md", repo_root),
        "change_manifest": display_path(analysis_dir / "change_manifest.json", repo_root),
        "proposal_set_path": display_path(proposal_set_path, repo_root) if proposal_set_path else "",
        "decision_path": display_path(decision_path, repo_root) if decision_path else "",
        "selected_proposal_id": proposal_gate.get("selected_proposal_id") or "",
        "selected_proposal_json": json.dumps(proposal_gate.get("decision_summary") or {}, ensure_ascii=False, indent=2),
    }
    prompt = render_context_prompt(template, values)
    rendered_prompt_path.write_text(prompt, encoding="utf-8")
    record = {
        "schema_version": "attribution_stage.v1",
        "created_at": utc_now(),
        "status": "running",
        "candidate_run_id": candidate_run_id,
        "baseline_run_id": baseline_run_id,
        "prompt_template": template_file,
        "rendered_prompt": display_path(rendered_prompt_path, repo_root),
        "report": display_path(report_path, repo_root),
        "markdown": display_path(markdown_path, repo_root),
        "session": None,
        "validation": None,
        "error": None,
    }
    write_json(record_path, record)
    stage = run_codex_prompt(
        repo_root=repo_root,
        sessions_dir=sessions_dir,
        role=f"attribution_{candidate_run_id}",
        prompt=prompt,
        candidate_dir=candidate_dir,
        model=codex_model_from_args(args, config),
        sandbox=args.codex_sandbox or config.get("codex_sandbox", "workspace-write"),
    )
    record["session"] = stage
    if stage.get("changed_candidate"):
        record["error"] = "attribution_codex_changed_candidate"
    materialize_attribution_from_last_message(
        repo_root=repo_root,
        stage=stage,
        report_path=report_path,
        markdown_path=markdown_path,
    )
    if report_path.exists() and not markdown_path.exists():
        try:
            markdown_path.write_text(attribution_markdown_from_report(load_json(report_path)), encoding="utf-8")
        except Exception:
            pass
    record["validation"] = validate_attribution_report(report_path, markdown_path)
    if stage.get("return_code") != 0 and not record["error"]:
        record["error"] = f"attribution_codex_failed:{stage.get('return_code')}"
    if record["validation"].get("error") and not record["error"]:
        record["error"] = record["validation"].get("error") or "invalid_attribution_report"
    record["status"] = "failed" if record["error"] else "completed"
    record["finished_at"] = utc_now()
    write_json(record_path, record)
    return {
        **record,
        "record": display_path(record_path, repo_root),
    }


def round_candidate_dir_for_attribution(repo_root: Path, round_record: dict, default: Path) -> Path:
    after_summary = ((round_record.get("after") or {}).get("summary") or {})
    candidate_run_id = after_summary.get("run_id") or (round_record.get("after") or {}).get("run_id")
    for item in round_record.get("portfolio_evaluations") or []:
        item_run_id = ((item.get("summary") or {}).get("run_id"))
        if candidate_run_id and item_run_id == candidate_run_id and item.get("candidate_dir"):
            return resolve_repo_path(repo_root, item["candidate_dir"])
    candidate_record = round_record.get("candidate") or {}
    if candidate_record.get("candidate_dir"):
        return resolve_repo_path(repo_root, candidate_record["candidate_dir"])
    return default


def maybe_run_rejection_attribution(
    *,
    repo_root: Path,
    args: argparse.Namespace,
    config: dict,
    state_path: Path,
    loop_dir: Path,
    round_index: int,
    round_record: dict,
    candidate_dir: Path,
) -> dict | None:
    if not attribution_enabled(args, config):
        return {
            "status": "skipped",
            "reason": "attribution_disabled",
        }
    if round_record.get("status") != "completed_candidate_rejected":
        return None
    after_summary = ((round_record.get("after") or {}).get("summary") or {})
    candidate_run_id = after_summary.get("run_id") or (round_record.get("after") or {}).get("run_id")
    if not candidate_run_id:
        return {
            "status": "skipped",
            "reason": "missing_candidate_run_id",
        }
    try:
        return run_attribution_codex(
            repo_root=repo_root,
            args=args,
            config=config,
            state_path=state_path,
            loop_dir=loop_dir,
            round_index=round_index,
            candidate_dir=round_candidate_dir_for_attribution(repo_root, round_record, candidate_dir),
            candidate_run_id=candidate_run_id,
            proposal_gate=round_record.get("proposal_gate"),
        )
    except Exception as exc:
        return {
            "schema_version": "attribution_stage.v1",
            "status": "failed",
            "candidate_run_id": candidate_run_id,
            "error": str(exc),
            "finished_at": utc_now(),
        }


def fallback_change_history_from_round(
    *,
    repo_root: Path,
    runs_dir: Path,
    loop_id: str,
    round_record: dict,
) -> dict | None:
    after_summary = ((round_record.get("after") or {}).get("summary") or {})
    candidate_run_id = after_summary.get("run_id") or (round_record.get("after") or {}).get("run_id")
    if not candidate_run_id:
        return None
    before_summary = ((round_record.get("before") or {}).get("summary") or {})
    baseline_run_id = before_summary.get("run_id")
    gate = round_record.get("generalization_gate") or {}
    acceptance_decision = gate.get("acceptance_decision") or {}
    train_topic_deltas = topic_metric_deltas(
        train_topic_rows_for_run(repo_root, runs_dir, baseline_run_id),
        train_topic_rows_for_run(repo_root, runs_dir, candidate_run_id),
    )
    status = gate.get("status") or round_record.get("status")
    accepted = bool(gate.get("accepted") or round_record.get("status") == "completed_candidate_promoted")
    return {
        "schema_version": "change_evaluation_public.v1",
        "generated_at": round_record.get("finished_at"),
        "candidate_run_id": candidate_run_id,
        "baseline_run_id": baseline_run_id,
        "status": status,
        "accepted": accepted,
        "gate_reason": gate.get("reason") or round_record.get("status"),
        "failed_checks": acceptance_decision.get("failed_checks") or [],
        "missing_checks": acceptance_decision.get("missing_checks") or [],
        "selected_proposal": proposal_gate_summary_for_analysis(round_record.get("proposal_gate")),
        "overall_delta": {
            "train": overall_metric_delta(before_summary, after_summary),
            "validation": {
                "redacted": True,
                "reason": "private_validation_metrics_are_verifier_only",
                "outcome": {
                    "status": status,
                    "accepted": accepted,
                    "gate_reason": gate.get("reason") or round_record.get("status"),
                    "failed_checks": acceptance_decision.get("failed_checks") or [],
                },
            },
        },
        "group_deltas": {
            "train_topics": train_topic_deltas,
            "validation_topics": redacted_validation_marker(),
        },
        "strong_improvements": strongest_topic_changes(
            train_topic_deltas,
            split="train",
            metric="seed",
            direction="improvement",
        ),
        "strong_regressions": strongest_topic_changes(
            train_topic_deltas,
            split="train",
            metric="seed",
            direction="regression",
        ),
        "prediction_quality": {
            "train": prediction_quality_summary(repo_root, runs_dir, candidate_run_id),
            "validation": redacted_validation_marker(),
        },
        "change_manifest": None,
        "source_loop_id": loop_id,
        "source_round": round_record.get("round"),
    }


def load_recent_change_evaluations(
    *,
    repo_root: Path,
    config: dict,
    verifier: bool = False,
    limit: int | None = None,
) -> list[dict]:
    runs_dir = resolve_repo_path(repo_root, config["runs_dir"])
    limit = int(limit or config.get("change_history_limit", 8))
    records_by_run: dict[str, dict] = {}
    private_analysis_root = resolve_repo_path(
        repo_root,
        config.get("private_analysis_dir", "private_workspace/run_analysis"),
    )
    for run_dir in sorted(runs_dir.glob("run_*")):
        if not run_dir.is_dir():
            continue
        private_path = private_analysis_root / run_dir.name / "change_evaluation.json"
        public_path = run_dir / "analysis" / "change_evaluation_public.json"
        path = private_path if verifier and private_path.exists() else public_path
        if not path.exists():
            continue
        try:
            record = load_json(path)
        except (OSError, json.JSONDecodeError):
            continue
        if not verifier:
            record = public_change_evaluation(record) if record.get("schema_version") == "change_evaluation.v1" else record
        candidate_run_id = record.get("candidate_run_id") or run_dir.name
        records_by_run[candidate_run_id] = record

    loop_root = resolve_repo_path(repo_root, config.get("loops_dir", "private_workspace/loops"))
    for manifest_path in sorted(loop_root.glob("loop_*/manifest.json")):
        try:
            loop_manifest = load_json(manifest_path)
        except (OSError, json.JSONDecodeError):
            continue
        loop_id = loop_manifest.get("loop_id") or manifest_path.parent.name
        for round_record in loop_manifest.get("rounds") or []:
            fallback = fallback_change_history_from_round(
                repo_root=repo_root,
                runs_dir=runs_dir,
                loop_id=loop_id,
                round_record=round_record,
            )
            if not fallback:
                continue
            candidate_run_id = fallback.get("candidate_run_id")
            records_by_run.setdefault(candidate_run_id, fallback)

    records = sorted(
        records_by_run.values(),
        key=lambda record: (
            run_id_number(record.get("candidate_run_id")),
            str(record.get("generated_at") or ""),
        ),
    )
    return records[-limit:]


def compact_change_history_record(record: dict, *, verifier: bool) -> dict:
    if verifier:
        return record
    public_record = public_change_evaluation(record) if record.get("schema_version") == "change_evaluation.v1" else record
    train_delta = ((public_record.get("overall_delta") or {}).get("train") or {})
    selected = public_record.get("selected_proposal") or {}
    return {
        "candidate_run_id": public_record.get("candidate_run_id"),
        "baseline_run_id": public_record.get("baseline_run_id"),
        "status": public_record.get("status"),
        "accepted": public_record.get("accepted"),
        "gate_reason": public_record.get("gate_reason"),
        "failed_checks": public_record.get("failed_checks") or [],
        "missing_checks": public_record.get("missing_checks") or [],
        "selected_proposal": {
            "id": selected.get("selected_proposal_id"),
            "title": selected.get("selected_title"),
            "decision": selected.get("decision"),
        },
        "train_delta": train_delta,
        "top_train_seed_improvements": [
            item for item in public_record.get("strong_improvements") or [] if item.get("split") == "train"
        ][:5],
        "top_train_seed_regressions": [
            item for item in public_record.get("strong_regressions") or [] if item.get("split") == "train"
        ][:5],
        "validation": {
            "redacted": True,
            "qualitative_gate_signal": public_record.get("gate_reason"),
        },
    }


def change_history_for_prompt(
    *,
    repo_root: Path,
    config: dict,
    verifier: bool = False,
) -> dict:
    records = load_recent_change_evaluations(
        repo_root=repo_root,
        config=config,
        verifier=verifier,
        limit=config.get("change_history_limit", 8),
    )
    return {
        "schema_version": "change_history.v1",
        "generated_at": utc_now(),
        "visibility": "verifier_full" if verifier else "public_train_only_validation_redacted",
        "selection": "most_recent_candidate_runs",
        "record_count": len(records),
        "records": [compact_change_history_record(record, verifier=verifier) for record in records],
    }


def change_history_markdown(history: dict) -> str:
    lines = [
        "# Recent Change History",
        "",
        f"- Visibility: `{history.get('visibility')}`",
        f"- Records: `{history.get('record_count')}`",
        "",
    ]
    for record in history.get("records") or []:
        selected = record.get("selected_proposal") or {}
        train_delta = record.get("train_delta") or ((record.get("overall_delta") or {}).get("train") or {})
        lines.extend(
            [
                f"## {record.get('candidate_run_id')}",
                "",
                f"- Baseline: `{record.get('baseline_run_id')}`",
                f"- Status: `{record.get('status')}`",
                f"- Accepted: `{record.get('accepted')}`",
                f"- Gate reason: `{record.get('gate_reason')}`",
                f"- Selected proposal: `{selected.get('id') or selected.get('selected_proposal_id')}` {selected.get('title') or selected.get('selected_title') or ''}",
                f"- Train delta: {metric_delta_text(train_delta)}",
                f"- Failed checks: `{', '.join(record.get('failed_checks') or [])}`",
                "",
            ]
        )
    return "\n".join(lines).rstrip()


def public_context_dir(repo_root: Path, config: dict) -> Path:
    return resolve_repo_path(repo_root, config.get("public_context_dir", "workspace/public_context/current"))


def infer_intervention_layer(*parts: object) -> str:
    text = " ".join(str(part or "") for part in parts).lower()
    if any(token in text for token in ("finalizer", "postprocess", "post-process", "format", "surface", "boxed")):
        return "answer_surface"
    if any(token in text for token in ("retrieval", "rag", "rerank", "bge", "dense", "knowledge")):
        return "retrieval"
    if any(token in text for token in ("prompt", "instruction", "context", "question rewrite", "input contract")):
        return "prompting"
    if any(token in text for token in ("calculator", "arithmetic", "numeric", "equation", "formula", "expression")):
        return "reasoning_verification"
    if any(token in text for token in ("api", "retry", "timeout", "parallel", "concurrency")):
        return "execution"
    if any(token in text for token in ("trace", "cache", "logging")):
        return "observability"
    return "other"


def normalize_mechanism_family(value: object, fallback_parts: list[object] | None = None) -> str:
    text = str(value or "").strip().lower()
    if not text and fallback_parts:
        text = infer_intervention_layer(*fallback_parts)
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return text or "unknown"


SURFACE_INTERVENTION_LAYERS = {
    "answer_surface",
    "answer_postprocess",
    "postprocess",
    "postprocessing",
    "finalizer",
    "format",
    "formatting",
    "surface",
}
SURFACE_FAMILY_MARKERS = (
    "answer_surface",
    "finalizer",
    "postprocess",
    "post_process",
    "format",
    "formatting",
    "surface",
    "boxed",
    "canonical",
    "canonicalization",
    "canonicalizer",
    "condenser",
    "normalizer",
    "numeric_scalar_extractor",
    "scalar_extractor",
)
COOLDOWN_OVERRIDE_FIELDS = (
    "new_correctness_source",
    "why_recent_failure_is_avoided",
    "why_not_surface_variant",
)
INDEPENDENT_CORRECTNESS_SOURCE_TYPES = {
    "retrieval_evidence",
    "external_source_evidence",
    "independent_solver",
    "symbolic_verifier",
    "deterministic_verifier",
    "calculator_check",
    "unit_consistency_check",
    "multi_candidate_consensus",
    "formal_validator",
    "structured_slot_validator",
}
WEAK_CORRECTNESS_SOURCE_TYPES = {
    "source_span",
    "raw_answer_span",
    "regex",
    "surface_parser",
    "format_validator",
    "parser_only",
    "narrower_activation",
}


def normalize_intervention_layer(value: object, *fallback_parts: object) -> str:
    text = str(value or "").strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    if text:
        return text
    return infer_intervention_layer(*fallback_parts)


def proposal_expected_impact(proposal: dict | None) -> dict:
    impact = (proposal or {}).get("expected_impact")
    return impact if isinstance(impact, dict) else {}


def proposal_mechanism_family(proposal: dict | None) -> str:
    impact = proposal_expected_impact(proposal)
    return normalize_mechanism_family(
        (proposal or {}).get("mechanism_family") or impact.get("mechanism_family"),
        fallback_parts=[
            (proposal or {}).get("title"),
            (proposal or {}).get("hypothesis"),
            " ".join((proposal or {}).get("change_plan") or []),
        ],
    )


def proposal_intervention_layer(proposal: dict | None) -> str:
    impact = proposal_expected_impact(proposal)
    return normalize_intervention_layer(
        (proposal or {}).get("intervention_layer") or impact.get("intervention_layer"),
        proposal_mechanism_family(proposal),
        (proposal or {}).get("title"),
        (proposal or {}).get("hypothesis"),
    )


def proposal_is_answer_surface(proposal: dict | None) -> bool:
    if isinstance(proposal, dict) and proposal.get("is_answer_surface") is True:
        return True
    layer = proposal_intervention_layer(proposal)
    family = proposal_mechanism_family(proposal)
    title = normalize_mechanism_family((proposal or {}).get("title"))
    if layer in SURFACE_INTERVENTION_LAYERS:
        return True
    combined = " ".join([layer, family, title])
    return any(marker in combined for marker in SURFACE_FAMILY_MARKERS)


def proposal_mechanism_group(proposal: dict | None) -> str:
    if isinstance(proposal, dict):
        explicit = normalize_mechanism_family(proposal.get("mechanism_group"))
        if explicit and explicit != "unknown":
            return explicit
    layer = proposal_intervention_layer(proposal)
    family = proposal_mechanism_family(proposal)
    title = normalize_mechanism_family((proposal or {}).get("title"))
    combined = " ".join([layer, family, title])
    if proposal_is_answer_surface(proposal):
        return "answer_surface"
    if any(token in combined for token in ("retrieval", "rag", "rerank", "bge", "dense", "knowledge")):
        return "retrieval_grounding"
    if any(token in combined for token in ("numeric", "unit", "calculator", "arithmetic", "recompute")):
        return "numeric_reasoning"
    if any(token in combined for token in ("tuple", "interval", "structured", "slot", "multi_object")):
        return "structured_reasoning"
    if any(token in combined for token in ("prompt", "instruction", "context", "planner", "profile")):
        return "prompting"
    if any(token in combined for token in ("ensemble", "selector", "selection", "candidate_compare")):
        return "answer_selection"
    if any(token in combined for token in ("api", "retry", "timeout", "parallel", "concurrency")):
        return "execution"
    return layer or family or "other"


def proposal_correctness_source_type(proposal: dict | None) -> str:
    impact = proposal_expected_impact(proposal)
    value = (
        (proposal or {}).get("correctness_source_type")
        or impact.get("correctness_source_type")
        or impact.get("new_correctness_source_type")
    )
    text = str(value or "").strip().lower()
    return re.sub(r"[^a-z0-9]+", "_", text).strip("_")


def proposal_has_independent_correctness_source(proposal: dict | None) -> bool:
    impact = proposal_expected_impact(proposal)
    source = str(impact.get("new_correctness_source") or "").strip()
    source_type = proposal_correctness_source_type(proposal)
    if not source:
        return False
    if source_type in WEAK_CORRECTNESS_SOURCE_TYPES:
        return False
    return source_type in INDEPENDENT_CORRECTNESS_SOURCE_TYPES


def proposal_has_cooldown_override(proposal: dict | None) -> bool:
    impact = proposal_expected_impact(proposal)
    if not all(isinstance(impact.get(field), str) and impact.get(field).strip() for field in COOLDOWN_OVERRIDE_FIELDS):
        return False
    if proposal_is_answer_surface(proposal):
        return proposal_has_independent_correctness_source(proposal)
    return True


def selected_proposal_from_gate(repo_root: Path, selected_summary: dict) -> dict | None:
    proposal_id = selected_summary.get("selected_proposal_id") or selected_summary.get("id")
    gate_dir = selected_summary.get("proposal_gate_dir")
    if not proposal_id or not gate_dir:
        return None
    proposal_set_path = resolve_repo_path(repo_root, gate_dir) / "proposal_set.json"
    if not proposal_set_path.exists():
        return None
    try:
        proposal_set = load_json(proposal_set_path)
    except (OSError, json.JSONDecodeError):
        return None
    for proposal in proposal_set.get("proposals") or []:
        if proposal.get("id") == proposal_id:
            return proposal
    return None


def change_manifest_from_record(repo_root: Path, record: dict) -> dict | None:
    manifest_record = record.get("change_manifest")
    if not isinstance(manifest_record, dict):
        return None
    path_value = manifest_record.get("path")
    if not path_value:
        return None
    path = resolve_repo_path(repo_root, path_value)
    if not path.exists():
        return None
    try:
        data = load_json(path)
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def family_history_for_prompt(*, repo_root: Path, config: dict) -> dict:
    records = load_recent_change_evaluations(
        repo_root=repo_root,
        config=config,
        verifier=False,
        limit=config.get("change_history_limit", 8),
    )
    attempts = []
    family_stats: dict[str, dict] = {}
    group_stats: dict[str, dict] = {}
    for record in records:
        selected_summary = record.get("selected_proposal") or {}
        proposal = selected_proposal_from_gate(repo_root, selected_summary) or {}
        expected = proposal.get("expected_impact") if isinstance(proposal.get("expected_impact"), dict) else {}
        manifest = change_manifest_from_record(repo_root, record) or {}
        title = (
            proposal.get("title")
            or selected_summary.get("selected_title")
            or selected_summary.get("title")
            or manifest.get("selected_title")
            or ""
        )
        family = normalize_mechanism_family(
            expected.get("mechanism_family") or manifest.get("mechanism_family"),
            fallback_parts=[title, manifest.get("targeted_fix"), manifest.get("root_cause")],
        )
        layer = str(expected.get("intervention_layer") or "").strip()
        if not layer:
            layer = infer_intervention_layer(
                family,
                title,
                manifest.get("targeted_fix"),
                manifest.get("root_cause"),
                manifest.get("implementation_scope"),
            )
        taxonomy_probe = {
            "title": title,
            "expected_impact": {
                "mechanism_family": family,
                "intervention_layer": layer,
            },
        }
        if isinstance(proposal, dict):
            taxonomy_probe.update(proposal)
            taxonomy_probe.setdefault("expected_impact", expected)
            taxonomy_probe["mechanism_family"] = family
            taxonomy_probe["intervention_layer"] = layer
        group = proposal_mechanism_group(taxonomy_probe)
        is_surface = proposal_is_answer_surface(taxonomy_probe)
        train_delta = ((record.get("overall_delta") or {}).get("train") or {}).get("delta")
        attempt = {
            "candidate_run_id": record.get("candidate_run_id"),
            "baseline_run_id": record.get("baseline_run_id"),
            "proposal_id": selected_summary.get("selected_proposal_id") or selected_summary.get("id"),
            "title": title,
            "mechanism_family": family,
            "intervention_layer": layer,
            "mechanism_group": group,
            "is_answer_surface": is_surface,
            "accepted": bool(record.get("accepted")),
            "status": record.get("status"),
            "gate_reason": record.get("gate_reason"),
            "failed_checks": record.get("failed_checks") or [],
            "train_delta": train_delta,
        }
        attempts.append(attempt)
        stats = family_stats.setdefault(
            family,
            {
                "mechanism_family": family,
                "intervention_layers": set(),
                "attempt_count": 0,
                "accepted_count": 0,
                "rejected_count": 0,
                "recent_attempts": [],
                "latest_gate_reasons": [],
                "failed_checks": set(),
            },
        )
        stats["intervention_layers"].add(layer)
        stats["attempt_count"] += 1
        if attempt["accepted"]:
            stats["accepted_count"] += 1
        else:
            stats["rejected_count"] += 1
        stats["recent_attempts"].append(
            {
                "run_id": attempt["candidate_run_id"],
                "title": title,
                "accepted": attempt["accepted"],
                "gate_reason": attempt["gate_reason"],
                "train_delta": train_delta,
            }
        )
        if attempt["gate_reason"]:
            stats["latest_gate_reasons"].append(attempt["gate_reason"])
        for check in attempt["failed_checks"]:
            stats["failed_checks"].add(check)

        group_record = group_stats.setdefault(
            group,
            {
                "mechanism_group": group,
                "mechanism_families": set(),
                "intervention_layers": set(),
                "attempt_count": 0,
                "accepted_count": 0,
                "rejected_count": 0,
                "recent_attempts": [],
                "latest_gate_reasons": [],
                "failed_checks": set(),
            },
        )
        group_record["mechanism_families"].add(family)
        group_record["intervention_layers"].add(layer)
        group_record["attempt_count"] += 1
        if attempt["accepted"]:
            group_record["accepted_count"] += 1
        else:
            group_record["rejected_count"] += 1
        group_record["recent_attempts"].append(
            {
                "run_id": attempt["candidate_run_id"],
                "title": title,
                "mechanism_family": family,
                "intervention_layer": layer,
                "accepted": attempt["accepted"],
                "gate_reason": attempt["gate_reason"],
                "train_delta": train_delta,
            }
        )
        if attempt["gate_reason"]:
            group_record["latest_gate_reasons"].append(attempt["gate_reason"])
        for check in attempt["failed_checks"]:
            group_record["failed_checks"].add(check)

    families = []
    for family, stats in family_stats.items():
        recent_for_family = [attempt for attempt in attempts if attempt["mechanism_family"] == family]
        rejection_streak = 0
        for attempt in reversed(recent_for_family):
            if attempt["accepted"]:
                break
            rejection_streak += 1
        cooldown = rejection_streak >= 2 or (
            stats["attempt_count"] >= 3 and stats["accepted_count"] == 0
        )
        reasons = []
        if rejection_streak >= 2:
            reasons.append(f"recent_rejection_streak={rejection_streak}")
        if stats["attempt_count"] >= 3 and stats["accepted_count"] == 0:
            reasons.append("no_recent_acceptance")
        families.append(
            {
                "mechanism_family": family,
                "intervention_layers": sorted(stats["intervention_layers"]),
                "attempt_count": stats["attempt_count"],
                "accepted_count": stats["accepted_count"],
                "rejected_count": stats["rejected_count"],
                "recent_rejection_streak": rejection_streak,
                "cooldown": cooldown,
                "cooldown_reason": "; ".join(reasons) if reasons else None,
                "latest_gate_reasons": stats["latest_gate_reasons"][-5:],
                "failed_checks": sorted(stats["failed_checks"]),
                "recent_attempts": stats["recent_attempts"][-5:],
            }
        )
    families.sort(
        key=lambda item: (
            bool(item["cooldown"]),
            item["attempt_count"],
            item["recent_rejection_streak"],
        ),
        reverse=True,
    )

    mechanism_groups = []
    for group, stats in group_stats.items():
        recent_for_group = [attempt for attempt in attempts if attempt["mechanism_group"] == group]
        rejection_streak = 0
        for attempt in reversed(recent_for_group):
            if attempt["accepted"]:
                break
            rejection_streak += 1
        cooldown = rejection_streak >= 2 or (
            stats["attempt_count"] >= 3 and stats["accepted_count"] == 0
        )
        reasons = []
        if rejection_streak >= 2:
            reasons.append(f"recent_rejection_streak={rejection_streak}")
        if stats["attempt_count"] >= 3 and stats["accepted_count"] == 0:
            reasons.append("no_recent_acceptance")
        if group == "answer_surface" and stats["accepted_count"] >= 1:
            cooldown = True
            reasons.append("answer_surface_ceiling_after_acceptance")
        mechanism_groups.append(
            {
                "mechanism_group": group,
                "mechanism_families": sorted(stats["mechanism_families"]),
                "intervention_layers": sorted(stats["intervention_layers"]),
                "attempt_count": stats["attempt_count"],
                "accepted_count": stats["accepted_count"],
                "rejected_count": stats["rejected_count"],
                "recent_rejection_streak": rejection_streak,
                "cooldown": cooldown,
                "cooldown_reason": "; ".join(reasons) if reasons else None,
                "latest_gate_reasons": stats["latest_gate_reasons"][-5:],
                "failed_checks": sorted(stats["failed_checks"]),
                "recent_attempts": stats["recent_attempts"][-5:],
            }
        )
    mechanism_groups.sort(
        key=lambda item: (
            bool(item["cooldown"]),
            item["attempt_count"],
            item["recent_rejection_streak"],
        ),
        reverse=True,
    )
    return {
        "schema_version": "family_history.v1",
        "generated_at": utc_now(),
        "visibility": "public_train_only_validation_redacted",
        "selection": "recent public change evaluations",
        "attempt_count": len(attempts),
        "families": families,
        "mechanism_groups": mechanism_groups,
        "attempts": attempts,
        "guidance": [
            "A cooled-down family or mechanism_group is not forbidden, but a new proposal there must introduce a genuinely independent source of correctness rather than a narrower surface rewrite.",
            "The answer_surface group enters cooldown after an accepted surface/finalizer change because repeated variants usually have a low ceiling.",
            "Use this file to diversify mechanism families and mechanism_groups before spending another full evaluation round.",
        ],
    }


def public_objective_for_prompt(
    *,
    repo_root: Path,
    config: dict,
    config_path: Path,
    state_path: Path,
    state: dict,
    candidate_dir: Path,
) -> dict:
    policy = validation_gate_policy(config)
    return {
        "schema_version": "public_objective.v1",
        "generated_at": utc_now(),
        "primary_objective": "maximize official training SEED; validation is run every round as a private monitor for generalization",
        "metric": policy.get("metric", "seed"),
        "acceptance_mode": policy.get("acceptance_mode", "train_metric"),
        "validation_role": policy.get("validation_role", "monitor_only"),
        "public_gate_summary": {
            "train_metric_min_delta": policy.get("train_min_delta", policy.get("min_delta")),
            "train_acc_tolerance": policy.get("train_acc_tolerance"),
            "validation_monitor": "full private validation runs are recorded every round, but validation metrics do not automatically block promotion",
            "note": "Proposer must still consider generalization. Validation metrics and item-level validation/test data are verifier-only, and the user may inspect validation behavior when choosing future directions.",
        },
        "run_identity": {
            "accepted_best_run_id": state.get("accepted_best_run_id") or state.get("best_run_id"),
            "best_run_id": state.get("best_run_id"),
            "latest_run_id": state.get("latest_run_id"),
            "next_run_number": state.get("next_run_number"),
            "next_loop_number": state.get("next_loop_number"),
        },
        "paths": {
            "repo_root": str(repo_root),
            "candidate_dir": display_path(candidate_dir, repo_root),
            "candidate_entry": display_path(candidate_dir / "evaluation.py", repo_root),
            "accepted_best_dir": config.get("best_dir"),
            "config": display_path(config_path, repo_root),
            "state": display_path(state_path, repo_root),
            "train_dataset": config.get("dataset_path"),
            "training_runs": config.get("runs_dir"),
        },
    }


def resources_for_prompt(config: dict) -> dict:
    return {
        "schema_version": "public_resources.v1",
        "rag": {
            "knowledge_base_root": "rag",
            "current_index": config.get("rag_index_dir", "rag/index_17books"),
            "env_files": [".rag_env_system", ".rag_env"],
        },
        "dense_retrieval": {
            "local_bge_m3_dir": config.get("bge_m3_dir", "bge-m3"),
            "supported_python": config.get("evaluation_python", ".rag_env_system/bin/python3"),
            "supported_loader": "sentence_transformers.SentenceTransformer",
            "unsupported_loader": "FlagEmbedding",
        },
        "evaluation_runtime": {
            "model": config.get("model"),
            "workers": config.get("workers"),
            "dense_workers": config.get("dense_workers"),
            "dense_torch_threads": config.get("dense_torch_threads"),
            "request_timeout": config.get("request_timeout"),
            "max_retries": config.get("max_retries"),
        },
        "note": "Latency, local CPU cost, reranking time, and prompt length are not optimization targets unless execution would break.",
    }


def artifact_map_for_prompt(*, repo_root: Path, config: dict, candidate_dir: Path) -> dict:
    runs_dir = resolve_repo_path(repo_root, config["runs_dir"])
    return {
        "schema_version": "public_artifact_map.v1",
        "allowed_public_inputs": {
            "candidate_code": display_path(candidate_dir, repo_root),
            "accepted_best_code": config.get("best_dir"),
            "training_dataset": config.get("dataset_path"),
            "training_run_manifests": display_path(runs_dir / "run_*/manifest.json", repo_root),
            "training_traces": display_path(runs_dir / "run_*/traces", repo_root),
            "training_predictions": display_path(runs_dir / "run_*/outputs/predictions.jsonl", repo_root),
            "training_metrics": display_path(runs_dir / "run_*/eval/metrics.json", repo_root),
            "public_change_evaluations": display_path(runs_dir / "run_*/analysis/change_evaluation_public.json", repo_root),
            "public_rejection_attributions": display_path(runs_dir / "run_*/analysis/attribution_public.json", repo_root),
        },
        "forbidden_inputs": [
            "api_key.json",
            "private_workspace/datasets/validation.json",
            "private_workspace/datasets/test.json",
            "private_workspace/private_eval/",
            "private_workspace/codex_sessions/",
            "private_workspace/loops/*/proposal_gate/*/verify_prompt.txt",
        ],
    }


def write_public_context_readme(
    *,
    context_dir: Path,
    repo_root: Path,
    objective_path: Path,
    run_index_path: Path,
    change_history_path: Path,
    change_history_json_path: Path,
    attribution_history_path: Path,
    attribution_history_json_path: Path,
    family_history_path: Path,
    resources_path: Path,
    artifact_map_path: Path,
) -> None:
    lines = [
        "# Public Evidence Pack",
        "",
        "This directory is the proposer-visible entry point for the current optimization round.",
        "Read these files first, then inspect training artifacts only when needed.",
        "",
        "## Start Here",
        "",
        f"1. Objective and gate summary: `{display_path(objective_path, repo_root)}`",
        f"2. Run index: `{display_path(run_index_path, repo_root)}`",
        f"3. Recent change history summary: `{display_path(change_history_path, repo_root)}`",
        f"4. Rejected-run attribution history: `{display_path(attribution_history_path, repo_root)}`",
        f"5. Mechanism family history and cooldowns: `{display_path(family_history_path, repo_root)}`",
        f"6. Local resources: `{display_path(resources_path, repo_root)}`",
        f"7. Artifact map: `{display_path(artifact_map_path, repo_root)}`",
        "",
        "The JSON change-history detail is available at "
        f"`{display_path(change_history_json_path, repo_root)}` if the markdown summary is not enough.",
        "The JSON attribution detail is available at "
        f"`{display_path(attribution_history_json_path, repo_root)}` for causal/salvage analysis of rejected runs.",
        "Rejected-run attribution history is scoped to the current accepted best baseline; old-baseline attribution records remain on disk but are hidden from the current public context.",
        "",
        "## Evidence Boundary",
        "",
        "- Allowed: candidate code, accepted-best code, training dataset, training runs, public change evaluations, and the local RAG/BGE resources listed here.",
        "- Forbidden: API keys, raw validation/test datasets, raw validation/test traces, private validation/test predictions, verifier prompt logs, and exact private validation metrics.",
        "- Previous runs are evidence only. The candidate implementation always starts from the accepted best code.",
        "",
        "## Proposal Guidance",
        "",
        "- Submit distinct mechanisms, not near-duplicate variants of one answer-format fix.",
        "- Submit exactly the requested number of proposals when the proposer prompt requests 3.",
        "- The proposal tool requires at least two distinct intervention layers across the proposal set.",
        "- The proposal tool also requires at least two distinct mechanism groups when three proposals are requested.",
        "- The proposal tool currently forbids answer-surface/finalizer/postprocess proposals because repeated surface cleanup has shown a low ceiling.",
        "- Use `family_history.json` to avoid repeatedly proposing recently failed mechanism families or cooled-down mechanism groups.",
        "- Use `attribution_history.json` to distinguish causal failures from noisy score movement and to identify narrow salvageable slices from rejected candidates.",
        "- A proposal in a cooled-down family/group needs a genuinely independent source of correctness, not just a narrower surface rule.",
        "- Cooled-down-family/group proposals must include `new_correctness_source`, `correctness_source_type`, `why_recent_failure_is_avoided`, and `why_not_surface_variant` in `expected_impact`.",
        "- Spend proposal slots on non-surface mechanisms such as retrieval grounding, reasoning/verification, answer selection, prompting, or execution reliability.",
        "- Prefer mechanisms with plausible training SEED upside, held-out transfer, and measurable trace signals.",
    ]
    context_dir.mkdir(parents=True, exist_ok=True)
    (context_dir / "README.md").write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def write_public_context_pack(
    *,
    repo_root: Path,
    config: dict,
    config_path: Path,
    state_path: Path,
    state: dict,
    run_manifests: list[dict],
    candidate_dir: Path,
) -> dict:
    context_dir = public_context_dir(repo_root, config)
    if context_dir.exists():
        shutil.rmtree(context_dir)
    context_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = resolve_repo_path(repo_root, config["runs_dir"])
    run_index = compact_run_manifest_index(
        repo_root=repo_root,
        runs_dir=runs_dir,
        state=state,
        run_manifests=run_manifests,
        recent_limit=int(config.get("run_manifest_recent_limit", 8)),
        top_limit=int(config.get("run_manifest_top_limit", 5)),
    )
    change_history = change_history_for_prompt(repo_root=repo_root, config=config, verifier=False)
    attribution_history = attribution_history_for_prompt(repo_root=repo_root, config=config, state=state)
    family_history = family_history_for_prompt(repo_root=repo_root, config=config)
    objective = public_objective_for_prompt(
        repo_root=repo_root,
        config=config,
        config_path=config_path,
        state_path=state_path,
        state=state,
        candidate_dir=candidate_dir,
    )
    resources = resources_for_prompt(config)
    artifact_map = artifact_map_for_prompt(repo_root=repo_root, config=config, candidate_dir=candidate_dir)

    manifest_path = context_dir / "manifest.json"
    objective_path = context_dir / "objective.json"
    run_index_path = context_dir / "run_index.json"
    change_history_path = context_dir / "change_history.md"
    change_history_json_path = context_dir / "change_history.json"
    attribution_history_path = context_dir / "attribution_history.md"
    attribution_history_json_path = context_dir / "attribution_history.json"
    family_history_path = context_dir / "family_history.json"
    resources_path = context_dir / "resources.json"
    artifact_map_path = context_dir / "artifact_map.json"

    write_json(objective_path, objective)
    write_json(run_index_path, run_index)
    write_json(change_history_json_path, change_history)
    change_history_path.write_text(change_history_markdown(change_history) + "\n", encoding="utf-8")
    write_json(attribution_history_json_path, attribution_history)
    attribution_history_path.write_text(attribution_history_markdown(attribution_history) + "\n", encoding="utf-8")
    write_json(family_history_path, family_history)
    write_json(resources_path, resources)
    write_json(artifact_map_path, artifact_map)
    write_public_context_readme(
        context_dir=context_dir,
        repo_root=repo_root,
        objective_path=objective_path,
        run_index_path=run_index_path,
        change_history_path=change_history_path,
        change_history_json_path=change_history_json_path,
        attribution_history_path=attribution_history_path,
        attribution_history_json_path=attribution_history_json_path,
        family_history_path=family_history_path,
        resources_path=resources_path,
        artifact_map_path=artifact_map_path,
    )
    manifest = {
        "schema_version": "public_context_manifest.v1",
        "generated_at": utc_now(),
        "manifest": display_path(manifest_path, repo_root),
        "context_dir": display_path(context_dir, repo_root),
        "readme": display_path(context_dir / "README.md", repo_root),
        "objective": display_path(objective_path, repo_root),
        "run_index": display_path(run_index_path, repo_root),
        "change_history": display_path(change_history_path, repo_root),
        "change_history_json": display_path(change_history_json_path, repo_root),
        "attribution_history": display_path(attribution_history_path, repo_root),
        "attribution_history_json": display_path(attribution_history_json_path, repo_root),
        "family_history": display_path(family_history_path, repo_root),
        "resources": display_path(resources_path, repo_root),
        "artifact_map": display_path(artifact_map_path, repo_root),
    }
    write_json(manifest_path, manifest)
    return manifest


def private_validation_summary_for_run(repo_root: Path, config: dict, run_id: str | None) -> dict | None:
    if not run_id:
        return None
    policy = validation_gate_policy(config)
    private_root = resolve_repo_path(repo_root, policy["private_eval_dir"])
    summary_dir = private_root / "validation_summaries"
    for summary_path in sorted(summary_dir.glob(f"{run_id}_*.json")):
        try:
            summary = load_json(summary_path)
        except (OSError, json.JSONDecodeError):
            continue
        if summary.get("run_id") == run_id and (summary.get("overall") or {}).get("seed") is not None:
            return summary
    summary_index = load_validation_summary_index(repo_root, config)
    for section in (
        (summary_index.get("accepted_best") or {}).get("validation_summary"),
        (summary_index.get("latest_gate") or {}).get("baseline_validation"),
        (summary_index.get("latest_gate") or {}).get("candidate_validation"),
    ):
        if isinstance(section, dict) and section.get("run_id") == run_id:
            if (section.get("overall") or {}).get("seed") is not None:
                return section
    return None


def full_gate_from_round_record(repo_root: Path, config: dict, round_record: dict) -> dict | None:
    public_gate = round_record.get("generalization_gate")
    after_summary = ((round_record.get("after") or {}).get("summary") or {})
    candidate_run_id = after_summary.get("run_id") or (round_record.get("after") or {}).get("run_id")
    if not isinstance(public_gate, dict) or not candidate_run_id:
        return None
    gate = json.loads(json.dumps(public_gate))
    baseline = gate.setdefault("baseline", {})
    candidate = gate.setdefault("candidate", {})
    baseline_train_summary = baseline.get("train_summary") or ((round_record.get("before") or {}).get("summary") or {})
    candidate_train_summary = candidate.get("train_summary") or after_summary
    baseline["train_summary"] = baseline_train_summary
    candidate["train_summary"] = candidate_train_summary

    baseline_validation_run_id = ((baseline.get("validation_summary") or {}).get("run_id"))
    candidate_validation_run_id = ((candidate.get("validation_summary") or {}).get("run_id"))
    baseline_validation_summary = private_validation_summary_for_run(repo_root, config, baseline_validation_run_id)
    candidate_validation_summary = private_validation_summary_for_run(repo_root, config, candidate_validation_run_id)
    if baseline_validation_summary is not None:
        baseline["validation_summary"] = baseline_validation_summary
    if candidate_validation_summary is not None:
        candidate["validation_summary"] = candidate_validation_summary

    policy = gate.get("policy") or validation_gate_policy(config)
    gate["policy"] = policy
    if baseline.get("validation_summary"):
        baseline["acceptance_score"] = generalization_score(
            train_summary=baseline_train_summary,
            validation_summary=baseline["validation_summary"],
            baseline_validation_summary=None,
            policy=policy,
        )
    if candidate.get("validation_summary"):
        candidate["acceptance_score"] = generalization_score(
            train_summary=candidate_train_summary,
            validation_summary=candidate["validation_summary"],
            baseline_validation_summary=baseline.get("validation_summary"),
            policy=policy,
        )
    if "acceptance_decision" not in gate or not isinstance(gate.get("acceptance_decision"), dict):
        gate["acceptance_decision"] = {}
    return gate


def backfill_change_evaluations(
    *,
    repo_root: Path,
    config: dict,
    run_ids: set[str] | None = None,
    overwrite: bool = False,
) -> dict:
    runs_dir = resolve_repo_path(repo_root, config["runs_dir"])
    loop_root = resolve_repo_path(repo_root, config.get("loops_dir", "private_workspace/loops"))
    private_analysis_root = resolve_repo_path(
        repo_root,
        config.get("private_analysis_dir", "private_workspace/run_analysis"),
    )
    result = {
        "schema_version": "change_evaluation_backfill.v1",
        "generated_at": utc_now(),
        "overwrite": overwrite,
        "requested_run_ids": sorted(run_ids) if run_ids else [],
        "created": [],
        "skipped": [],
        "failed": [],
    }
    for manifest_path in sorted(loop_root.glob("loop_*/manifest.json")):
        try:
            loop_manifest = load_json(manifest_path)
        except (OSError, json.JSONDecodeError) as exc:
            result["failed"].append(
                {
                    "loop_manifest": display_path(manifest_path, repo_root),
                    "error": f"unreadable_loop_manifest:{exc}",
                }
            )
            continue
        for round_record in loop_manifest.get("rounds") or []:
            after_summary = ((round_record.get("after") or {}).get("summary") or {})
            candidate_run_id = after_summary.get("run_id") or (round_record.get("after") or {}).get("run_id")
            if not candidate_run_id or (run_ids and candidate_run_id not in run_ids):
                continue
            analysis_path = private_analysis_root / candidate_run_id / "change_evaluation.json"
            if analysis_path.exists() and not overwrite:
                result["skipped"].append(
                    {
                        "run_id": candidate_run_id,
                        "reason": "analysis_exists",
                        "path": display_path(analysis_path, repo_root),
                    }
                )
                continue
            gate = full_gate_from_round_record(repo_root, config, round_record)
            if gate is None:
                result["skipped"].append(
                    {
                        "run_id": candidate_run_id,
                        "reason": "missing_generalization_gate",
                    }
                )
                continue
            candidate_dir_value = (round_record.get("candidate") or {}).get("candidate_dir")
            candidate_dir = resolve_repo_path(repo_root, candidate_dir_value) if candidate_dir_value else None
            if candidate_dir is not None and not candidate_dir.exists():
                candidate_dir = None
            try:
                analysis = write_candidate_change_evaluation(
                    repo_root=repo_root,
                    config=config,
                    runs_dir=runs_dir,
                    candidate_run_id=candidate_run_id,
                    candidate_dir=candidate_dir,
                    gate=gate,
                    proposal_gate=round_record.get("proposal_gate"),
                )
                result["created"].append(
                    {
                        "run_id": candidate_run_id,
                        "loop_id": loop_manifest.get("loop_id") or manifest_path.parent.name,
                        "round": round_record.get("round"),
                        **analysis,
                    }
                )
            except Exception as exc:
                result["failed"].append(
                    {
                        "run_id": candidate_run_id,
                        "loop_id": loop_manifest.get("loop_id") or manifest_path.parent.name,
                        "round": round_record.get("round"),
                        "error": str(exc),
                    }
                )
    return result


def public_metric_summary(summary: dict | None) -> dict | None:
    if not summary:
        return None
    return {
        "run_id": summary.get("run_id"),
        "dataset_count": summary.get("dataset_count"),
        "seed": summary.get("seed"),
        "acc": summary.get("acc"),
        "status": summary.get("status"),
        "eval_status": summary.get("eval_status"),
        "metrics_path": summary.get("metrics_path"),
    }


def validation_summary_display_path(repo_root: Path, config: dict) -> str:
    policy = validation_gate_policy(config)
    summary_path = resolve_repo_path(repo_root, policy["private_eval_dir"]) / "validation_summary.json"
    return display_path(summary_path, repo_root)


def load_validation_summary_index(repo_root: Path, config: dict) -> dict:
    policy = validation_gate_policy(config)
    summary_path = resolve_repo_path(repo_root, policy["private_eval_dir"]) / "validation_summary.json"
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


def redact_state_for_prompt(state: dict, *, verifier: bool = False) -> dict:
    if verifier:
        return state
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


def redacted_validation_summary(summary: dict | None) -> dict | None:
    if not summary:
        return None
    return {
        "schema_version": summary.get("schema_version"),
        "split": summary.get("split"),
        "run_id": summary.get("run_id"),
        "generated_at": summary.get("generated_at"),
        "status": summary.get("status"),
        "official_eval_status": summary.get("official_eval_status"),
        "dataset_count": summary.get("dataset_count"),
        "dataset_hash": summary.get("dataset_hash"),
        "code_snapshot_hash": summary.get("code_snapshot_hash"),
        "metrics": redacted_validation_marker(),
        "topics": redacted_validation_marker(),
    }


def redacted_acceptance_score(score: dict | None) -> dict | None:
    if not score:
        return None
    return {
        "metric": score.get("metric"),
        "mode": score.get("mode"),
        "score": redacted_validation_marker(),
        "components": redacted_validation_marker(),
    }


def redacted_acceptance_decision(decision: dict | None) -> dict | None:
    if not decision:
        return None
    checks = []
    for check in decision.get("checks") or []:
        checks.append(
            {
                "name": check.get("name"),
                "passed": check.get("passed"),
                "threshold": check.get("threshold"),
                "values": redacted_validation_marker(),
            }
        )
    redacted = {
        "mode": decision.get("mode"),
        "metric": decision.get("metric"),
        "accepted": decision.get("accepted"),
        "reason": decision.get("reason"),
        "checks": checks,
        "failed_checks": decision.get("failed_checks") or [],
        "missing_checks": decision.get("missing_checks") or [],
    }
    if "validation_skipped" in decision:
        redacted["validation_skipped"] = bool(decision.get("validation_skipped"))
    if "skipped_checks" in decision:
        redacted["skipped_checks"] = decision.get("skipped_checks") or []
    return redacted


def public_generalization_gate(gate: dict | None) -> dict | None:
    if not gate:
        return None
    public = json.loads(json.dumps(gate))
    if "validation_summary_index" in public:
        public["validation_summary_index"] = redacted_validation_marker()
    if "acceptance_decision" in public:
        public["acceptance_decision"] = redacted_acceptance_decision(public.get("acceptance_decision"))
    for section in ("baseline", "candidate"):
        if isinstance(public.get(section), dict):
            public[section]["validation_summary"] = redacted_validation_summary(
                public[section].get("validation_summary")
            )
            public[section]["acceptance_score"] = redacted_acceptance_score(
                public[section].get("acceptance_score")
            )
    return public


def public_validation_baseline_result(baseline: dict | None) -> dict | None:
    if not baseline:
        return None
    validation_result = baseline.get("validation_result") or {}
    public_result = {
        "reused": baseline.get("reused"),
        "status": baseline.get("status", "completed"),
        "train_summary": public_metric_summary(baseline.get("train_summary")),
        "validation_summary": redacted_validation_summary(baseline.get("validation_summary")),
        "acceptance_score": redacted_acceptance_score(baseline.get("score")),
    }
    if validation_result:
        public_result["validation_result"] = {
            "status": validation_result.get("status"),
            "run_id": validation_result.get("run_id"),
            "summary_path": validation_result.get("summary_path"),
            "run_once": {
                "return_code": (validation_result.get("run_once") or {}).get("return_code"),
                "logs": (validation_result.get("run_once") or {}).get("logs"),
            },
            "eval_once": {
                "return_code": (validation_result.get("eval_once") or {}).get("return_code"),
                "logs": (validation_result.get("eval_once") or {}).get("logs"),
            }
            if validation_result.get("eval_once")
            else None,
        }
    return public_result


def load_validation_summary_from_private_index(repo_root: Path, config: dict, record: dict) -> dict | None:
    private_index = load_validation_summary_index(repo_root, config)
    accepted_best = private_index.get("accepted_best")
    if not isinstance(accepted_best, dict):
        return None
    if record.get("run_id") and accepted_best.get("run_id") != record.get("run_id"):
        return None
    if record.get("code_hash") and accepted_best.get("code_hash") != record.get("code_hash"):
        return None
    summary = accepted_best.get("validation_summary")
    if isinstance(summary, dict) and (summary.get("overall") or {}).get("seed") is not None:
        return summary
    return None


def load_validation_summary_from_state_record(repo_root: Path, config: dict, record: dict) -> dict | None:
    summary = record.get("validation_summary")
    if isinstance(summary, dict) and (summary.get("overall") or {}).get("seed") is not None:
        return summary
    private_summary = load_validation_summary_from_private_index(repo_root, config, record)
    if private_summary is not None:
        return private_summary
    summary_path = record.get("validation_summary_path")
    if not summary_path:
        return None
    path = resolve_repo_path(repo_root, summary_path)
    if not path.exists():
        return None
    try:
        data = load_json(path)
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def state_generalization_best_record(
    *,
    run_id: str | None,
    code_hash: str,
    train_summary: dict | None,
    validation_summary: dict,
    acceptance_score: dict,
    validation_summary_path: str | None = None,
) -> dict:
    record = {
        "run_id": run_id,
        "code_hash": code_hash,
        "train_summary": public_metric_summary(train_summary),
        "validation_summary": redacted_validation_summary(validation_summary),
        "acceptance_score": redacted_acceptance_score(acceptance_score),
        "validation_gate": redacted_validation_marker(),
        "updated_at": utc_now(),
    }
    if validation_summary_path:
        record["validation_summary_path"] = validation_summary_path
    return record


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


def copy_code_tree(source: Path, destination: Path) -> None:
    if not source.exists():
        raise FileNotFoundError(f"Code source not found: {source}")
    if not (source / "evaluation.py").exists():
        raise FileNotFoundError(f"Code source has no evaluation.py: {source}")
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(
        source,
        destination,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )


def prepare_round_candidate(
    *,
    repo_root: Path,
    config: dict,
    loop_dir: Path,
    round_index: int,
    base_run_id: str | None = None,
) -> dict:
    best_dir = resolve_repo_path(repo_root, configured_best_dir(config))
    candidate_dir = loop_dir / "candidates" / f"round_{round_index:03d}"
    copy_code_tree(best_dir, candidate_dir)
    return {
        "candidate_dir": candidate_dir,
        "record": {
            "candidate_dir": display_path(candidate_dir, repo_root),
            "source": "workspace_best",
            "source_dir": display_path(best_dir, repo_root),
            "source_run_id": base_run_id,
            "source_hash": hash_directory(best_dir),
            "candidate_hash": hash_directory(candidate_dir),
            "created_at": utc_now(),
        },
    }


def promote_run_to_best(
    *,
    repo_root: Path,
    config: dict,
    state_path: Path,
    runs_dir: Path,
    run_id: str,
) -> dict:
    run_manifest_path = runs_dir / run_id / "manifest.json"
    if not run_manifest_path.exists():
        raise FileNotFoundError(f"Run manifest not found: {run_manifest_path}")
    run_manifest = load_json(run_manifest_path)
    source_dir = resolve_repo_path(repo_root, run_manifest["code_snapshot"])
    best_dir = resolve_repo_path(repo_root, configured_best_dir(config))
    before_hash = hash_directory(best_dir)
    copy_code_tree(source_dir, best_dir)
    after_hash = hash_directory(best_dir)

    state = load_json(state_path)
    state["accepted_best_run_id"] = run_id
    state["accepted_best_code_snapshot_hash"] = after_hash
    state["accepted_best_promoted_at"] = utc_now()
    state.pop("current_run_id", None)
    state.pop("current_code_snapshot_hash", None)
    state.pop("current_promoted_at", None)
    write_json(state_path, state)

    return {
        "promoted": True,
        "run_id": run_id,
        "source": display_path(source_dir, repo_root),
        "destination": display_path(best_dir, repo_root),
        "before_hash": before_hash,
        "after_hash": after_hash,
        "promoted_at": state["accepted_best_promoted_at"],
    }


def resolve_reuse_before_run_id(state: dict, value: str | None) -> str | None:
    if not value:
        return None
    normalized = value.strip().lower()
    if normalized == "latest":
        run_id = state.get("latest_run_id")
    elif normalized == "best":
        run_id = state.get("best_run_id")
    else:
        run_id = value.strip()
    if not run_id:
        raise ValueError(f"Could not resolve --reuse-before-run-id {value!r}")
    return run_id


def accepted_best_run_id(state: dict) -> str | None:
    return state.get("accepted_best_run_id") or state.get("best_run_id")


def resolve_round_baseline_run_id(state: dict, value: str | None) -> str | None:
    if value:
        return resolve_reuse_before_run_id(state, value)
    return accepted_best_run_id(state)


def effective_run_parameters(args: argparse.Namespace, config: dict) -> dict:
    return {
        "model": args.model or config.get("model", "gpt5.5"),
        "k": args.k if args.k is not None else int(config.get("k", 1)),
        "temperature": config.get("temperature", 0.0),
        "top_p": config.get("top_p", 0.95),
        "max_tokens": config.get("max_tokens", 16384),
        "request_timeout": config.get("request_timeout", 600),
        "max_retries": config.get("max_retries", 3),
        "workers": args.workers if args.workers is not None else int(config.get("workers", 8)),
        "limit": args.limit,
    }


def validate_reusable_before_run(
    *,
    repo_root: Path,
    args: argparse.Namespace,
    config: dict,
    runs_dir: Path,
    run_id: str,
) -> dict:
    manifest_path = runs_dir / run_id / "manifest.json"
    validation = {
        "run_id": run_id,
        "manifest": display_path(manifest_path, repo_root),
        "errors": [],
        "warnings": [],
    }
    if not manifest_path.exists():
        validation["errors"].append("manifest_missing")
        return validation

    manifest = load_json(manifest_path)
    best_dir = resolve_repo_path(repo_root, configured_best_dir(config))
    dataset_path = resolve_repo_path(repo_root, args.dataset_path or config["dataset_path"])
    best_code_hash = hash_directory(best_dir)
    expected_dataset_hash, expected_dataset_count = hash_dataset_for_run(dataset_path, args.limit)
    expected_parameters = effective_run_parameters(args, config)
    actual_parameters = manifest.get("parameters") or {}
    official_eval = manifest.get("official_eval") or {}
    metrics = official_eval.get("metrics") or {}

    validation.update(
        {
            "status": manifest.get("status"),
            "return_code": manifest.get("return_code"),
            "official_eval_status": official_eval.get("status"),
            "official_eval_return_code": official_eval.get("return_code"),
            "seed": metrics.get("seed"),
            "acc": metrics.get("acc"),
            "accepted_best_code_snapshot_hash": best_code_hash,
            "run_code_snapshot_hash": manifest.get("code_snapshot_hash"),
            "expected_dataset_hash": expected_dataset_hash,
            "run_dataset_hash": manifest.get("dataset_hash"),
            "expected_dataset_count": expected_dataset_count,
            "run_dataset_count": manifest.get("dataset_count"),
            "expected_parameters": expected_parameters,
            "run_parameters": actual_parameters,
        }
    )

    if manifest.get("status") != "completed":
        validation["errors"].append(f"run_status_not_completed:{manifest.get('status')}")
    if manifest.get("return_code") != 0:
        validation["errors"].append(f"run_return_code_nonzero:{manifest.get('return_code')}")
    if official_eval.get("status") != "completed":
        validation["errors"].append(f"official_eval_status_not_completed:{official_eval.get('status')}")
    if official_eval.get("return_code") != 0:
        validation["errors"].append(f"official_eval_return_code_nonzero:{official_eval.get('return_code')}")
    if metrics.get("seed") is None or metrics.get("acc") is None:
        validation["errors"].append("official_metrics_missing_seed_or_acc")
    if best_code_hash != manifest.get("code_snapshot_hash"):
        validation["warnings"].append("accepted_best_code_hash_differs_from_run_snapshot")
    if expected_dataset_hash != manifest.get("dataset_hash"):
        validation["errors"].append("dataset_hash_differs_from_run_snapshot")
    if expected_dataset_count != manifest.get("dataset_count"):
        validation["errors"].append("dataset_count_differs_from_run_snapshot")
    if official_eval.get("prediction_rows") not in (None, manifest.get("dataset_count")):
        validation["errors"].append("official_prediction_rows_differs_from_dataset_count")

    predictions = manifest.get("predictions")
    traces_dir = manifest.get("traces_dir")
    if not predictions or not resolve_repo_path(repo_root, predictions).exists():
        validation["errors"].append("predictions_missing")
    if not traces_dir or not resolve_repo_path(repo_root, traces_dir).exists():
        validation["errors"].append("traces_dir_missing")

    for key, expected in expected_parameters.items():
        if actual_parameters.get(key) != expected:
            if key in {"temperature", "workers", "dense_workers", "dense_torch_threads"}:
                validation["warnings"].append(f"parameter_differs:{key}")
            else:
                validation["errors"].append(f"parameter_differs:{key}")

    return validation


def list_run_manifests(repo_root: Path, runs_dir: Path) -> list[dict]:
    manifests = []
    if not runs_dir.exists():
        return manifests
    for manifest_path in sorted(runs_dir.glob("run_*/manifest.json")):
        try:
            manifest = load_json(manifest_path)
        except (OSError, json.JSONDecodeError):
            continue
        metrics = official_metrics_from_manifest(manifest)
        manifests.append(
            {
                "run_id": manifest.get("run_id", manifest_path.parent.name),
                "status": manifest.get("status"),
                "dataset_count": manifest.get("dataset_count"),
                "predictions": manifest.get("predictions"),
                "traces_dir": manifest.get("traces_dir"),
                "eval_dir": manifest.get("eval_dir"),
                "official_eval_status": metrics["status"],
                "seed": metrics["seed"],
                "acc": metrics["acc"],
                "metrics_path": metrics["metrics_path"],
                "manifest": display_path(manifest_path, repo_root),
            }
        )
    return manifests


def compact_run_manifest_index(
    *,
    repo_root: Path,
    runs_dir: Path,
    state: dict,
    run_manifests: list[dict],
    recent_limit: int = 8,
    top_limit: int = 5,
) -> dict:
    def metric_value(manifest: dict, key: str) -> float:
        value = to_float(manifest.get(key))
        return value if value is not None else float("-inf")

    def summarize(manifest: dict) -> dict:
        run_id = manifest.get("run_id")
        record = {
            "run_id": run_id,
            "status": manifest.get("status"),
            "dataset_count": manifest.get("dataset_count"),
            "official_eval_status": manifest.get("official_eval_status"),
            "seed": manifest.get("seed"),
            "acc": manifest.get("acc"),
            "manifest": manifest.get("manifest"),
            "predictions": manifest.get("predictions"),
            "traces_dir": manifest.get("traces_dir"),
            "metrics_path": manifest.get("metrics_path"),
        }
        quality = prediction_quality_summary(repo_root, runs_dir, run_id)
        if quality.get("status") != "missing":
            record["prediction_quality"] = {
                "status": quality.get("status"),
                "prediction_rows": quality.get("prediction_rows"),
                "expected_rows": quality.get("expected_rows"),
                "empty_answer_count": quality.get("empty_answer_count"),
                "incomplete_count": quality.get("incomplete_count"),
                "complete": quality.get("complete"),
            }
        public_change_path = runs_dir / str(run_id or "") / "analysis" / "change_evaluation_public.json"
        if public_change_path.exists():
            try:
                public_change = load_json(public_change_path)
            except (OSError, json.JSONDecodeError):
                public_change = None
            record["public_change_evaluation"] = display_path(public_change_path, repo_root)
            if isinstance(public_change, dict):
                selected = public_change.get("selected_proposal") or {}
                train_delta = ((public_change.get("overall_delta") or {}).get("train") or {})
                record["change_outcome"] = {
                    "status": public_change.get("status"),
                    "accepted": public_change.get("accepted"),
                    "gate_reason": public_change.get("gate_reason"),
                    "failed_checks": public_change.get("failed_checks") or [],
                    "selected_proposal_id": selected.get("selected_proposal_id") or selected.get("id"),
                    "selected_title": selected.get("selected_title") or selected.get("title"),
                    "train_delta": train_delta.get("delta"),
                }
        return record

    recent_limit = max(1, int(recent_limit))
    top_limit = max(1, int(top_limit))
    run_by_id = {
        manifest.get("run_id"): manifest
        for manifest in run_manifests
        if manifest.get("run_id")
    }
    important_ids = []
    for key in ("accepted_best_run_id", "best_run_id", "latest_run_id"):
        run_id = state.get(key)
        if run_id and run_id not in important_ids:
            important_ids.append(run_id)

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
        "full_manifest_access": {
            "glob": display_path(runs_dir / "run_*/manifest.json", repo_root),
            "note": "Full training run artifacts remain readable on disk; inspect them only when needed.",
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
    config: dict,
    state: dict,
    run_manifests: list[dict],
    user_prompt: str,
    prompt_file: str,
    candidate_dir: Path | None = None,
    verifier: bool = False,
    context_dir: Path | None = None,
    context_prefix: str = "context",
    public_context: dict | None = None,
) -> dict[str, object]:
    accepted_best_dir = resolve_repo_path(repo_root, configured_best_dir(config))
    candidate_dir = candidate_dir or accepted_best_dir
    runs_dir = resolve_repo_path(repo_root, config["runs_dir"])
    dataset_path = resolve_repo_path(repo_root, config["dataset_path"])
    versions_dir = resolve_repo_path(repo_root, config.get("versions_dir", "workspace/versions"))
    prompt_state = redact_state_for_prompt(state, verifier=verifier)
    run_manifest_index = compact_run_manifest_index(
        repo_root=repo_root,
        runs_dir=runs_dir,
        state=state,
        run_manifests=run_manifests,
        recent_limit=int(config.get("run_manifest_recent_limit", 8)),
        top_limit=int(config.get("run_manifest_top_limit", 5)),
    )
    validation_summary = load_validation_summary_index(repo_root, config) if verifier else redacted_validation_marker()
    change_history = change_history_for_prompt(
        repo_root=repo_root,
        config=config,
        verifier=verifier,
    )
    change_history_text = change_history_markdown(change_history)
    run_manifest_index_path = ""
    change_history_path = ""
    change_history_summary_path = ""
    if context_dir is not None:
        context_dir.mkdir(parents=True, exist_ok=True)
        safe_prefix = re.sub(r"[^A-Za-z0-9_.-]+", "_", context_prefix).strip("_") or "context"
        run_manifest_index_file = context_dir / f"{safe_prefix}_run_manifest_index.json"
        change_history_file = context_dir / f"{safe_prefix}_change_history.json"
        change_history_summary_file = context_dir / f"{safe_prefix}_change_history.md"
        write_json(run_manifest_index_file, run_manifest_index)
        write_json(change_history_file, change_history)
        change_history_summary_file.write_text(change_history_text, encoding="utf-8")
        run_manifest_index_path = display_path(run_manifest_index_file, repo_root)
        change_history_path = display_path(change_history_file, repo_root)
        change_history_summary_path = display_path(change_history_summary_file, repo_root)
    public_context = public_context or {}
    return {
        "repo_root": str(repo_root),
        "accepted_best_dir": display_path(accepted_best_dir, repo_root),
        "candidate_dir": display_path(candidate_dir, repo_root),
        "candidate_entry": display_path(candidate_dir / "evaluation.py", repo_root),
        "change_manifest_path": display_path(candidate_dir / "change_manifest.json", repo_root),
        "config_path": display_path(config_path, repo_root),
        "state_path": display_path(state_path, repo_root),
        "dataset_path": display_path(dataset_path, repo_root),
        "runs_dir": display_path(runs_dir, repo_root),
        "versions_dir": display_path(versions_dir, repo_root),
        "prompt_file": prompt_file,
        "accepted_best_run_id": state.get("accepted_best_run_id") or state.get("best_run_id") or "",
        "latest_run_id": state.get("latest_run_id") or "",
        "best_run_id": state.get("best_run_id") or "",
        "run_manifest_index_path": run_manifest_index_path,
        "change_history_path": change_history_path,
        "change_history_summary_path": change_history_summary_path,
        "public_context_dir": public_context.get("context_dir", ""),
        "public_context_readme_path": public_context.get("readme", ""),
        "public_context_manifest_path": public_context.get("manifest", ""),
        "public_objective_path": public_context.get("objective", ""),
        "public_run_index_path": public_context.get("run_index", ""),
        "public_change_history_path": public_context.get("change_history", ""),
        "public_change_history_json_path": public_context.get("change_history_json", ""),
        "public_attribution_history_path": public_context.get("attribution_history", ""),
        "public_attribution_history_json_path": public_context.get("attribution_history_json", ""),
        "public_family_history_path": public_context.get("family_history", ""),
        "public_resources_path": public_context.get("resources", ""),
        "public_artifact_map_path": public_context.get("artifact_map", ""),
        "state_json": json.dumps(prompt_state, ensure_ascii=False, indent=2),
        "config_json": json.dumps(config, ensure_ascii=False, indent=2),
        "run_manifests_json": json.dumps(run_manifest_index, ensure_ascii=False, indent=2),
        "validation_summary_path": validation_summary_display_path(repo_root, config),
        "validation_summary_json": json.dumps(validation_summary, ensure_ascii=False, indent=2),
        "change_history_json": json.dumps(change_history, ensure_ascii=False, indent=2),
        "change_history_markdown": change_history_text,
        "user_prompt": user_prompt.rstrip(),
    }


def render_context_prompt(context_template: str, values: dict[str, object]) -> str:
    return replace_template_values(context_template, values)


def unique_codex_session_dir(sessions_dir: Path, role: str) -> tuple[str, Path]:
    base = f"codex_{role}_{safe_timestamp()}"
    session_id = base
    session_dir = sessions_dir / session_id
    suffix = 1
    while session_dir.exists():
        session_id = f"{base}_{suffix:02d}"
        session_dir = sessions_dir / session_id
        suffix += 1
    return session_id, session_dir


def extract_thread_id(stdout_log: Path) -> str | None:
    if not stdout_log.exists():
        return None
    with stdout_log.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("type") == "thread.started":
                return event.get("thread_id")
    return None


def parse_json_object_text(text: str) -> dict:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    try:
        data = json.loads(stripped)
    except json.JSONDecodeError:
        start = stripped.find("{")
        end = stripped.rfind("}")
        if start < 0 or end < start:
            raise
        data = json.loads(stripped[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object.")
    return data


def run_codex_prompt(
    *,
    repo_root: Path,
    sessions_dir: Path,
    role: str,
    prompt: str,
    candidate_dir: Path,
    model: str | None,
    sandbox: str | None,
    resume_thread_id: str | None = None,
    prompt_log_text: str | None = None,
) -> dict:
    session_id, session_dir = unique_codex_session_dir(sessions_dir, role)
    stdout_log = session_dir / "stdout.jsonl"
    stderr_log = session_dir / "stderr.log"
    last_message = session_dir / "last_message.txt"
    prompt_path = session_dir / "prompt.txt"
    manifest_path = session_dir / "manifest.json"

    if resume_thread_id:
        command = ["codex", "exec", "resume", "--skip-git-repo-check"]
        if model:
            command.extend(["--model", str(model)])
        command.extend(["--output-last-message", str(last_message), "--json", resume_thread_id, "-"])
    else:
        command = [
            "codex",
            "exec",
            "--cd",
            str(repo_root),
            "--skip-git-repo-check",
            "--sandbox",
            sandbox or "workspace-write",
            "--color",
            "never",
            "--output-last-message",
            str(last_message),
        ]
        if model:
            command.extend(["--model", str(model)])
        command.extend(["--json", "-"])

    session_dir.mkdir(parents=True, exist_ok=False)
    prompt_path.write_text(prompt_log_text if prompt_log_text is not None else prompt, encoding="utf-8")
    pre_candidate_hash = hash_directory(candidate_dir)
    manifest = {
        "session_id": session_id,
        "role": role,
        "thread_id": resume_thread_id,
        "resume_thread_id": resume_thread_id,
        "created_at": utc_now(),
        "started_at": None,
        "finished_at": None,
        "status": "prepared",
        "prompt": display_path(prompt_path, repo_root),
        "prompt_redacted": prompt_log_text is not None,
        "pre_candidate_hash": pre_candidate_hash,
        "post_candidate_hash": None,
        "command": command,
        "logs": {
            "stdout": display_path(stdout_log, repo_root),
            "stderr": display_path(stderr_log, repo_root),
            "last_message": display_path(last_message, repo_root),
        },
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
                input=prompt,
                text=True,
                stdout=stdout,
                stderr=stderr,
                check=False,
            )
        return_code = process.returncode
    except FileNotFoundError:
        stderr_log.write_text("codex executable not found on PATH\n", encoding="utf-8")
        return_code = 127

    thread_id = resume_thread_id or extract_thread_id(stdout_log)
    post_candidate_hash = hash_directory(candidate_dir)
    manifest["thread_id"] = thread_id
    manifest["finished_at"] = utc_now()
    manifest["return_code"] = return_code
    manifest["status"] = "completed" if return_code == 0 else "failed"
    manifest["post_candidate_hash"] = post_candidate_hash
    write_json(manifest_path, manifest)

    return {
        "session_id": session_id,
        "session_dir": display_path(session_dir, repo_root),
        "manifest": display_path(manifest_path, repo_root),
        "thread_id": thread_id,
        "return_code": return_code,
        "status": manifest["status"],
        "pre_candidate_hash": pre_candidate_hash,
        "post_candidate_hash": post_candidate_hash,
        "changed_candidate": pre_candidate_hash != post_candidate_hash,
        "logs": manifest["logs"],
        "command": command,
    }


def load_proposal_set(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Proposal set not found: {path}")
    data = load_json(path)
    if data.get("schema_version") != "proposal_set.v1":
        raise ValueError(f"Unexpected proposal set schema: {data.get('schema_version')}")
    proposals = data.get("proposals")
    if not isinstance(proposals, list) or not proposals:
        raise ValueError(f"Proposal set has no proposals: {path}")
    ids = [proposal.get("id") for proposal in proposals if isinstance(proposal, dict)]
    if len(ids) != len(proposals) or len(set(ids)) != len(ids):
        raise ValueError(f"Proposal ids are invalid or duplicated: {path}")
    return data


def load_decision(path: Path, proposal_set: dict) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Verifier decision not found: {path}")
    data = load_json(path)
    if data.get("schema_version") != "verification_decision.v1":
        raise ValueError(f"Unexpected verifier decision schema: {data.get('schema_version')}")
    allowed_fields = {
        "schema_version",
        "selected_proposal_id",
        "selected_proposal_ids",
        "decision",
        "implementation_instruction",
        "required_constraints",
        "ranking",
        "reject_reason",
    }
    unknown_fields = sorted(set(data) - allowed_fields)
    if unknown_fields:
        raise ValueError(f"verification_decision.v1 has unsupported fields: {unknown_fields}")
    decision = data.get("decision")
    if decision not in {"accept_one", "reject_all"}:
        raise ValueError(f"Invalid verifier decision: {decision}; expected accept_one or reject_all")
    proposal_ids = {proposal["id"] for proposal in proposal_set["proposals"]}
    selected = data.get("selected_proposal_id")
    selected_ids = data.get("selected_proposal_ids")
    if decision == "accept_one":
        if selected not in proposal_ids:
            raise ValueError(f"selected_proposal_id is not in proposal set: {selected}")
        if selected_ids is None:
            data["selected_proposal_ids"] = [selected]
        elif selected_ids != [selected]:
            raise ValueError("accept_one requires selected_proposal_ids to be omitted or equal to [selected_proposal_id]")
    if decision == "reject_all":
        if selected is not None:
            raise ValueError("reject_all requires selected_proposal_id=null")
        if selected_ids not in (None, []):
            raise ValueError("reject_all requires selected_proposal_ids=[]")
        data["selected_proposal_ids"] = []
    return data


def decision_selected_proposal_ids(decision: dict) -> list[str]:
    if decision.get("decision") != "accept_one":
        return []
    selected = decision.get("selected_proposal_id")
    return [str(selected)] if selected else []


def selected_ranking_score(decision: dict, proposal_id: str) -> float | None:
    for item in decision.get("ranking") or []:
        if not isinstance(item, dict) or item.get("proposal_id") != proposal_id:
            continue
        return to_float(item.get("score"))
    return None


def family_history_cooldown_families(family_history: dict | None) -> set[str]:
    families = set()
    for item in (family_history or {}).get("families") or []:
        if not isinstance(item, dict) or not item.get("cooldown"):
            continue
        family = normalize_mechanism_family(item.get("mechanism_family"))
        if family:
            families.add(family)
    return families


def family_history_cooldown_groups(family_history: dict | None) -> set[str]:
    groups = set()
    for item in (family_history or {}).get("mechanism_groups") or []:
        if not isinstance(item, dict) or not item.get("cooldown"):
            continue
        group = normalize_mechanism_family(item.get("mechanism_group"))
        if group:
            groups.add(group)
    return groups


def apply_verifier_policy_guard(
    decision: dict,
    proposal_set: dict,
    family_history: dict | None,
) -> dict:
    if decision.get("decision") == "reject_all":
        return decision
    selected_ids = decision_selected_proposal_ids(decision)
    if len(selected_ids) != 1:
        return decision
    selected_id = selected_ids[0]
    proposal = selected_proposal(proposal_set, selected_id)
    if not proposal:
        return decision

    reject_reasons = []
    score = selected_ranking_score(decision, selected_id)
    if score is None:
        reject_reasons.append("selected proposal has no verifier ranking score")
    elif score < 6.0:
        reject_reasons.append(f"selected proposal score {score} is below controller threshold 6.0")

    family = proposal_mechanism_family(proposal)
    group = proposal_mechanism_group(proposal)
    cooled_families = family_history_cooldown_families(family_history)
    cooled_groups = family_history_cooldown_groups(family_history)
    if family in cooled_families and not proposal_has_cooldown_override(proposal):
        reject_reasons.append(
            f"selected proposal repeats cooled-down mechanism_family={family!r} without required cooldown override fields"
        )
    if group in cooled_groups and not proposal_has_cooldown_override(proposal):
        reject_reasons.append(
            f"selected proposal repeats cooled-down mechanism_group={group!r} without an independent cooldown override"
        )

    if proposal_is_answer_surface(proposal):
        reject_reasons.append(
            "selected answer-surface/finalizer/postprocess proposal is out of scope for the current search policy"
        )

    if not reject_reasons:
        return decision

    guarded = json.loads(json.dumps(decision))
    guarded["decision"] = "reject_all"
    guarded["selected_proposal_id"] = None
    guarded["selected_proposal_ids"] = []
    guarded["implementation_instruction"] = ""
    guarded["required_constraints"] = []
    existing = str(guarded.get("reject_reason") or "").strip()
    guard_reason = "controller_policy_guard: " + "; ".join(reject_reasons)
    guarded["reject_reason"] = f"{existing}; {guard_reason}" if existing else guard_reason
    return guarded


def validate_candidate_change_manifest(candidate_dir: Path, selected_proposal_id: str | None) -> dict:
    path = candidate_dir / "change_manifest.json"
    result = {
        "path": str(path),
        "exists": path.exists(),
        "valid": False,
        "errors": [],
    }
    if not path.exists():
        result["errors"].append("missing_change_manifest")
        return result
    try:
        data = load_json(path)
    except Exception as exc:
        result["errors"].append(f"unreadable_json:{exc}")
        return result
    if not isinstance(data, dict):
        result["errors"].append("manifest_not_object")
        return result
    if data.get("schema_version") != "change_manifest.v1":
        result["errors"].append(f"unexpected_schema:{data.get('schema_version')}")
    if selected_proposal_id and data.get("selected_proposal_id") != selected_proposal_id:
        result["errors"].append(
            f"selected_proposal_id_mismatch:{data.get('selected_proposal_id')}!={selected_proposal_id}"
        )
    files_changed = data.get("files_changed")
    if not isinstance(files_changed, list) or not files_changed:
        result["errors"].append("files_changed_missing_or_empty")
    result["valid"] = not result["errors"]
    return result


SENSITIVE_DECISION_PATH_MARKERS = (
    "workspace/private_eval",
    "private_workspace/private_eval",
    "validation_runs",
    "validation_summaries",
    "workspace/datasets/validation",
    "private_workspace/datasets/validation",
    "workspace/datasets/test",
    "private_workspace/datasets/test",
)
SENSITIVE_DECISION_CONTEXT_WORDS = (
    "validation",
    "held-out",
    "heldout",
    "private",
    "topic",
    "generalization gate",
)
SENSITIVE_DECISION_METRIC_WORDS = (
    "seed",
    "acc",
    "accuracy",
    "score",
    "metric",
    "value",
    "baseline",
    "candidate",
)
DECISION_NUMBER_RE = re.compile(r"[-+]?\d+(?:\.\d+)?%?")


def decision_text_has_sensitive_validation_detail(text: str) -> bool:
    lowered = text.lower()
    if any(marker in lowered for marker in SENSITIVE_DECISION_PATH_MARKERS):
        return True
    if not DECISION_NUMBER_RE.search(text):
        return False
    return (
        any(word in lowered for word in SENSITIVE_DECISION_CONTEXT_WORDS)
        and any(word in lowered for word in SENSITIVE_DECISION_METRIC_WORDS)
    )


def sanitize_decision_value(value: object, *, key: str | None = None) -> object:
    if isinstance(value, str):
        if decision_text_has_sensitive_validation_detail(value):
            return (
                "[redacted private validation detail; implement the selected proposal "
                "using only the non-private proposal text and constraints]"
            )
        return value
    if isinstance(value, list):
        return [sanitize_decision_value(item, key=key) for item in value]
    if isinstance(value, dict):
        return {
            str(item_key): sanitize_decision_value(item_value, key=str(item_key))
            for item_key, item_value in value.items()
        }
    return value


def sanitize_decision_for_proposer(decision: dict) -> dict:
    sanitized = sanitize_decision_value(decision)
    if not isinstance(sanitized, dict):
        raise ValueError("Sanitized decision is not an object.")
    return sanitized


def markdown_json_block(value: object) -> str:
    return "```json\n" + json.dumps(value, ensure_ascii=False, indent=2) + "\n```"


def markdown_bullets(items: list[str]) -> str:
    if not items:
        return "- None"
    return "\n".join(f"- {item}" for item in items)


def write_status_markdown(path: Path, title: str, message: str, details: dict[str, object] | None = None) -> None:
    lines = [f"# {title}", "", message.strip(), ""]
    if details:
        for key, value in details.items():
            lines.append(f"- {key}: `{value if value is not None else ''}`")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def proposal_summaries(proposal_set: dict) -> list[dict]:
    summaries = []
    for proposal in proposal_set.get("proposals", []):
        summaries.append(
            {
                "id": proposal.get("id"),
                "title": proposal.get("title"),
                "mechanism_family": proposal_mechanism_family(proposal),
                "intervention_layer": proposal_intervention_layer(proposal),
                "mechanism_group": proposal_mechanism_group(proposal),
                "is_answer_surface": proposal_is_answer_surface(proposal),
                "correctness_source_type": proposal_correctness_source_type(proposal),
                "hypothesis": proposal.get("hypothesis"),
                "target_files": proposal.get("target_files"),
                "risk": proposal.get("risk"),
                "cost": proposal.get("cost"),
                "change_plan": proposal.get("change_plan"),
            }
        )
    return summaries


def selected_proposal(proposal_set: dict, proposal_id: str | None) -> dict | None:
    if proposal_id is None:
        return None
    for proposal in proposal_set.get("proposals", []):
        if proposal.get("id") == proposal_id:
            return proposal
    return None


def decision_for_selected_proposal(decision: dict, selected_proposal_id: str) -> dict:
    selected_decision = json.loads(json.dumps(decision))
    selected_decision["decision"] = "accept_one"
    selected_decision["selected_proposal_id"] = selected_proposal_id
    selected_decision["selected_proposal_ids"] = [selected_proposal_id]
    return selected_decision


def write_proposals_markdown(proposal_set: dict, path: Path) -> None:
    lines = [
        "# Proposer Improvement Proposals",
        "",
        f"- Generated at: `{proposal_set.get('generated_at')}`",
        f"- Proposer session: `{proposal_set.get('proposer_session') or ''}`",
        f"- Proposer thread: `{proposal_set.get('proposer_thread_id') or ''}`",
        f"- Accepted from attempt: `{proposal_set.get('accepted_from_attempt') or ''}`",
        "",
    ]
    for proposal in proposal_set.get("proposals", []):
        evidence_lines = []
        for item in proposal.get("evidence", []):
            run_id = item.get("run_id") or ""
            paths = ", ".join(item.get("paths") or [])
            prefix = f"run={run_id}"
            if paths:
                prefix += f", paths={paths}"
            evidence_lines.append(f"{prefix}: {item.get('observation')}")

        lines.extend(
            [
                f"## {proposal.get('id')}: {proposal.get('title')}",
                "",
                f"- Mechanism family: `{proposal_mechanism_family(proposal)}`",
                f"- Intervention layer: `{proposal_intervention_layer(proposal)}`",
                f"- Mechanism group: `{proposal_mechanism_group(proposal)}`",
                f"- Answer surface: `{proposal_is_answer_surface(proposal)}`",
                f"- Correctness source type: `{proposal_correctness_source_type(proposal) or ''}`",
                f"- Risk: `{proposal.get('risk')}`",
                f"- Cost: `{proposal.get('cost')}`",
                "",
                "Target files:",
                markdown_bullets(proposal.get("target_files") or []),
                "",
                "Hypothesis:",
                "",
                proposal.get("hypothesis") or "",
                "",
                "Evidence:",
                markdown_bullets(evidence_lines),
                "",
                "Change plan:",
                markdown_bullets(proposal.get("change_plan") or []),
                "",
                "Expected impact:",
                markdown_json_block(proposal.get("expected_impact") or {}),
                "",
                "Validation plan:",
                markdown_bullets(proposal.get("validation_plan") or []),
                "",
            ]
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def decision_summary(decision: dict, proposal_set: dict) -> dict:
    selected_ids = decision_selected_proposal_ids(decision)
    selected = selected_proposal(proposal_set, selected_ids[0] if selected_ids else None)
    return {
        "decision": decision.get("decision"),
        "selected_proposal_id": decision.get("selected_proposal_id"),
        "selected_proposal_ids": selected_ids,
        "selected_title": selected.get("title") if selected else None,
        "selected_mechanism_family": proposal_mechanism_family(selected) if selected else None,
        "selected_intervention_layer": proposal_intervention_layer(selected) if selected else None,
        "selected_mechanism_group": proposal_mechanism_group(selected) if selected else None,
        "selected_is_answer_surface": proposal_is_answer_surface(selected) if selected else None,
        "selected_correctness_source_type": proposal_correctness_source_type(selected) if selected else None,
        "implementation_instruction": decision.get("implementation_instruction"),
        "reject_reason": decision.get("reject_reason"),
    }


def write_decision_markdown(decision: dict, proposal_set: dict, path: Path) -> None:
    selected_ids = decision_selected_proposal_ids(decision)
    selected = selected_proposal(proposal_set, selected_ids[0] if selected_ids else None)
    lines = [
        "# Verifier Decision",
        "",
        f"- Decision: `{decision.get('decision')}`",
        f"- Selected proposal: `{decision.get('selected_proposal_id')}`",
        f"- Selected proposals: `{', '.join(selected_ids)}`",
        f"- Selected title: `{selected.get('title') if selected else ''}`",
        f"- Selected mechanism family: `{proposal_mechanism_family(selected) if selected else ''}`",
        f"- Selected intervention layer: `{proposal_intervention_layer(selected) if selected else ''}`",
        f"- Selected mechanism group: `{proposal_mechanism_group(selected) if selected else ''}`",
        f"- Selected answer surface: `{proposal_is_answer_surface(selected) if selected else ''}`",
        f"- Selected correctness source type: `{proposal_correctness_source_type(selected) if selected else ''}`",
        f"- Accepted from attempt: `{decision.get('accepted_from_attempt') or ''}`",
        "",
        "Implementation instruction:",
        "",
        decision.get("implementation_instruction") or "",
        "",
        "Required constraints:",
        markdown_bullets(decision.get("required_constraints") or []),
        "",
    ]
    if decision.get("reject_reason"):
        lines.extend(["Reject reason:", "", str(decision.get("reject_reason")), ""])

    lines.extend(["Ranking:", ""])
    for item in decision.get("ranking") or []:
        lines.extend(
            [
                f"## {item.get('proposal_id')}",
                "",
                f"- Score: `{item.get('score')}`",
                f"- Main risk: {item.get('main_risk')}",
                "",
                "Reason:",
                "",
                item.get("reason") or "",
                "",
            ]
        )

    for selected_id in selected_ids:
        selected = selected_proposal(proposal_set, selected_id)
        if not selected:
            continue
        lines.extend(
            [
                "Selected proposal details:",
                "",
                f"## {selected.get('id')}: {selected.get('title')}",
                "",
                "Hypothesis:",
                "",
                selected.get("hypothesis") or "",
                "",
                "Change plan:",
                markdown_bullets(selected.get("change_plan") or []),
                "",
            ]
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def maybe_write_decision_from_last_message(decision_path: Path, last_message_path: Path, overwrite: bool = False) -> None:
    if decision_path.exists() and not overwrite:
        return
    if not last_message_path.exists():
        return
    data = parse_json_object_text(last_message_path.read_text(encoding="utf-8", errors="replace"))
    write_json(decision_path, data)


def append_option(command: list[str], flag: str, value: object | None) -> None:
    if value is not None:
        command.extend([flag, str(value)])


def build_run_once_command(
    repo_root: Path,
    args: argparse.Namespace,
    config_path: str,
    state_path: str,
    candidate_dir: Path | None = None,
) -> list[str]:
    command = [
        sys.executable,
        str(repo_root / "workspace" / "tools" / "run_once.py"),
        "--config",
        config_path,
        "--state",
        state_path,
    ]
    if candidate_dir is not None:
        append_option(command, "--candidate-dir", display_path(candidate_dir, repo_root))
    append_option(command, "--dataset-path", args.dataset_path)
    append_option(command, "--model", args.model)
    append_option(command, "--k", args.k)
    append_option(command, "--workers", args.workers)
    append_option(command, "--dense-workers", args.dense_workers)
    append_option(command, "--dense-torch-threads", args.dense_torch_threads)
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


def build_wake_codex_command(
    repo_root: Path,
    args: argparse.Namespace,
    config_path: str,
    state_path: str,
    candidate_dir: Path | None = None,
) -> list[str]:
    command = [
        sys.executable,
        str(repo_root / "workspace" / "tools" / "wake_codex.py"),
        "--config",
        config_path,
        "--state",
        state_path,
    ]
    if candidate_dir is not None:
        append_option(command, "--candidate-dir", display_path(candidate_dir, repo_root))
    append_option(command, "--prompt-file", args.prompt_file)
    append_option(command, "--context-prompt-file", args.context_prompt_file)
    append_option(command, "--phase-prompt-file", args.phase_prompt_file)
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


def evaluate_candidate_code(
    *,
    repo_root: Path,
    args: argparse.Namespace,
    config: dict,
    state_path_arg: str,
    state_path: Path,
    runs_dir: Path,
    loop_logs: Path,
    label: str,
    candidate_dir: Path | None = None,
    promote_improvements: bool = True,
) -> tuple[dict, dict | None]:
    run_command = build_run_once_command(repo_root, args, args.config, state_path_arg, candidate_dir)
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
        "promotion": None,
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
        if promote_improvements:
            result["best"] = refresh_best_run(repo_root, state_path, runs_dir, run_id)
            if result["best"].get("updated"):
                result["promotion"] = promote_run_to_best(
                    repo_root=repo_root,
                    config=config,
                    state_path=state_path,
                    runs_dir=runs_dir,
                    run_id=run_id,
                )
            else:
                result["promotion"] = {
                    "promoted": False,
                    "reason": "not_new_best",
                }
        else:
            state = load_json(state_path)
            result["best"] = {
                "updated": False,
                "best_run": run_summary(repo_root, runs_dir, state.get("best_run_id")),
                "reason": "best_update_disabled",
            }
            result["promotion"] = {
                "promoted": False,
                "reason": "best_update_disabled",
            }
    return result, result["summary"]


def preallocate_run_numbers(state_path: Path, count: int) -> list[int]:
    state = load_json(state_path)
    try:
        start = int(state.get("next_run_number") or 1)
    except (TypeError, ValueError):
        start = 1
    numbers = list(range(start, start + count))
    state["next_run_number"] = start + count
    write_json(state_path, state)
    return numbers


def evaluate_candidate_code_with_state(
    *,
    repo_root: Path,
    args: argparse.Namespace,
    config: dict,
    temp_state_path: Path,
    state_path_arg: str,
    state_path: Path,
    runs_dir: Path,
    loop_logs: Path,
    label: str,
    candidate_dir: Path,
) -> tuple[dict, dict | None]:
    result, summary = evaluate_candidate_code(
        repo_root=repo_root,
        args=args,
        config=config,
        state_path_arg=state_path_arg,
        state_path=temp_state_path,
        runs_dir=runs_dir,
        loop_logs=loop_logs,
        label=label,
        candidate_dir=candidate_dir,
        promote_improvements=False,
    )
    result["state"] = display_path(temp_state_path, repo_root)
    return result, summary


def sync_main_state_after_parallel_evals(state_path: Path, runs_dir: Path, summaries: list[dict | None]) -> None:
    state = load_json(state_path)
    max_existing = max(
        [run_id_number(path.name) for path in runs_dir.glob("run_*") if path.is_dir()] or [0]
    )
    next_run_number = int(state.get("next_run_number") or 1)
    if max_existing >= next_run_number:
        state["next_run_number"] = max_existing + 1
    completed = [summary for summary in summaries if summary and summary.get("run_id")]
    if completed:
        completed.sort(key=lambda summary: run_id_number(summary.get("run_id")))
        state["latest_run_id"] = completed[-1]["run_id"]
        state["current_iteration"] = run_id_number(completed[-1]["run_id"])
    write_json(state_path, state)


def evaluate_candidate_portfolio_parallel(
    *,
    repo_root: Path,
    args: argparse.Namespace,
    config: dict,
    main_state_path_arg: str,
    main_state_path: Path,
    runs_dir: Path,
    loop_dir: Path,
    loop_logs: Path,
    candidates: list[dict],
    max_workers: int | None = None,
) -> list[dict]:
    if not candidates:
        return []
    allocated_numbers = preallocate_run_numbers(main_state_path, len(candidates))
    state_dir = loop_dir / "candidate_states"
    state_dir.mkdir(parents=True, exist_ok=True)
    base_state = load_json(main_state_path)
    jobs = []
    for candidate, run_number in zip(candidates, allocated_numbers, strict=True):
        proposal_id = candidate.get("selected_proposal_id") or "candidate"
        temp_state_path = state_dir / f"{proposal_id}_state.json"
        temp_state = dict(base_state)
        temp_state["next_run_number"] = run_number
        temp_state.pop("latest_run_id", None)
        write_json(temp_state_path, temp_state)
        jobs.append(
            {
                "candidate": candidate,
                "run_number": run_number,
                "temp_state_path": temp_state_path,
                "label": f"{candidate.get('label') or proposal_id}_train",
            }
        )

    def worker(job: dict) -> dict:
        candidate = job["candidate"]
        result, summary = evaluate_candidate_code_with_state(
            repo_root=repo_root,
            args=args,
            config=config,
            temp_state_path=job["temp_state_path"],
            state_path_arg=display_path(job["temp_state_path"], repo_root),
            state_path=main_state_path,
            runs_dir=runs_dir,
            loop_logs=loop_logs,
            label=job["label"],
            candidate_dir=resolve_repo_path(repo_root, candidate["candidate_dir"]),
        )
        return {
            **candidate,
            "allocated_run_number": job["run_number"],
            "after": result,
            "summary": summary,
        }

    worker_count = max(1, min(max_workers or len(jobs), len(jobs)))
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=worker_count) as executor:
        futures = [executor.submit(worker, job) for job in jobs]
        for future in concurrent.futures.as_completed(futures):
            results.append(future.result())

    results.sort(key=lambda item: item.get("allocated_run_number") or 0)
    sync_main_state_after_parallel_evals(
        main_state_path,
        runs_dir,
        [item.get("summary") for item in results],
    )
    return results


def validation_gate_policy(config: dict) -> dict:
    gate = config.get("generalization_gate") or {}
    enabled = bool(config.get("validation_gate_enabled") or gate.get("enabled"))
    acceptance_mode = str(gate.get("acceptance_mode") or "train_metric")
    if acceptance_mode == "hard_threshold":
        train_weight = 0.0
        validation_weight = 1.0
        train_gap_penalty = 0.0
        topic_regression_penalty = 0.0
    elif acceptance_mode == "train_metric":
        train_weight = 1.0
        validation_weight = 0.0
        train_gap_penalty = 0.0
        topic_regression_penalty = 0.0
    else:
        train_weight = max(0.0, float(gate.get("train_weight", 0.35)))
        validation_weight = max(0.0, float(gate.get("validation_weight", 0.65)))
        weight_sum = train_weight + validation_weight
        if weight_sum <= 0:
            train_weight = 0.0
            validation_weight = 1.0
        else:
            train_weight /= weight_sum
            validation_weight /= weight_sum
        train_gap_penalty = float(gate.get("train_gap_penalty", 0.1))
        topic_regression_penalty = float(gate.get("topic_regression_penalty", 0.2))
    return {
        "enabled": enabled,
        "validation_dataset_path": gate.get("validation_dataset_path")
        or config.get("validation_dataset_path")
        or "private_workspace/datasets/validation.json",
        "private_eval_dir": gate.get("private_eval_dir")
        or config.get("private_eval_dir")
        or "private_workspace/private_eval",
        "metric": str(gate.get("metric") or "seed"),
        "acceptance_mode": acceptance_mode,
        "validation_role": str(
            gate.get("validation_role")
            or ("monitor_only" if acceptance_mode == "train_metric" else "gate")
        ),
        "train_weight": train_weight,
        "validation_weight": validation_weight,
        "train_gap_penalty": train_gap_penalty,
        "topic_regression_penalty": topic_regression_penalty,
        "min_delta": float(gate.get("min_delta", 0.3)),
        "train_min_delta": float(gate.get("train_min_delta", gate.get("min_delta", 0.3))),
        "train_metric_tolerance": float(
            gate.get("train_metric_tolerance", gate.get("train_seed_tolerance", 1.0))
        ),
        "train_acc_tolerance": float(gate.get("train_acc_tolerance", 2.0)),
        "validation_acc_tolerance": float(gate.get("validation_acc_tolerance", 2.0)),
        "topic_regression_tolerance": float(gate.get("topic_regression_tolerance", 2.0)),
    }


def private_eval_config_path(repo_root: Path, private_root: Path) -> Path:
    return private_root / "private_config.json"


def private_eval_state_path(private_root: Path) -> Path:
    return private_root / "state.json"


def sync_private_eval_next_run_number(
    *,
    state_path: Path,
    preferred_run_id: str | None,
) -> dict:
    preferred_number = run_id_number(preferred_run_id)
    result = {
        "preferred_run_id": preferred_run_id,
        "preferred_run_number": preferred_number if preferred_number >= 1 else None,
        "previous_next_run_number": None,
        "next_run_number": None,
        "updated": False,
        "status": "not_requested",
    }
    if preferred_number < 1:
        result["status"] = "invalid_preferred_run_id" if preferred_run_id else "not_requested"
        return result

    state = load_json(state_path) if state_path.exists() else {}
    try:
        current_next = int(state.get("next_run_number") or 1)
    except (TypeError, ValueError):
        current_next = 1
    result["previous_next_run_number"] = current_next

    if current_next < preferred_number:
        state["next_run_number"] = preferred_number
        write_json(state_path, state)
        result["next_run_number"] = preferred_number
        result["updated"] = True
        result["status"] = "aligned_to_preferred_run"
    else:
        result["next_run_number"] = current_next
        result["status"] = "already_aligned_or_ahead"
    return result


def write_private_eval_config(
    *,
    repo_root: Path,
    config: dict,
    private_root: Path,
    private_runs_dir: Path,
    validation_dataset_path: Path,
) -> Path:
    private_config = dict(config)
    private_config["runs_dir"] = display_path(private_runs_dir, repo_root)
    private_config["dataset_path"] = display_path(validation_dataset_path, repo_root)
    private_config["private_eval"] = True
    config_path = private_eval_config_path(repo_root, private_root)
    write_json(config_path, private_config)
    state_path = private_eval_state_path(private_root)
    if not state_path.exists():
        write_json(state_path, {"next_run_number": 1})
    return config_path


def build_private_run_once_command(
    repo_root: Path,
    args: argparse.Namespace,
    private_config: Path,
    private_state: Path,
    candidate_dir: Path,
    validation_dataset_path: Path,
) -> list[str]:
    command = [
        sys.executable,
        str(repo_root / "workspace" / "tools" / "run_once.py"),
        "--config",
        display_path(private_config, repo_root),
        "--state",
        display_path(private_state, repo_root),
        "--candidate-dir",
        display_path(candidate_dir, repo_root),
        "--dataset-path",
        display_path(validation_dataset_path, repo_root),
    ]
    append_option(command, "--model", args.model)
    append_option(command, "--k", args.k)
    append_option(command, "--workers", args.workers)
    append_option(command, "--dense-workers", args.dense_workers)
    append_option(command, "--dense-torch-threads", args.dense_torch_threads)
    append_option(command, "--limit", args.limit)
    return command


def validation_public_summary(
    *,
    repo_root: Path,
    private_runs_dir: Path,
    run_id: str,
    summary: dict | None,
) -> dict:
    run_dir = private_runs_dir / run_id
    manifest_path = run_dir / "manifest.json"
    manifest = load_json(manifest_path) if manifest_path.exists() else {}
    eval_dir = resolve_repo_path(repo_root, manifest.get("eval_dir", str(run_dir / "eval")))
    logs_dir = run_dir / "logs"
    rows = official_table_rows_from_eval(eval_dir, logs_dir)
    overall = rows.get("Overall") or {
        "count": manifest.get("dataset_count"),
        "seed": summary.get("seed") if summary else None,
        "acc": summary.get("acc") if summary else None,
    }
    topics = {topic: row for topic, row in rows.items() if topic != "Overall"}
    return {
        "schema_version": "validation_summary.v1",
        "split": "validation",
        "run_id": run_id,
        "generated_at": utc_now(),
        "status": manifest.get("status"),
        "return_code": manifest.get("return_code"),
        "official_eval_status": (manifest.get("official_eval") or {}).get("status"),
        "official_eval_return_code": (manifest.get("official_eval") or {}).get("return_code"),
        "dataset_count": manifest.get("dataset_count"),
        "dataset_hash": manifest.get("dataset_hash"),
        "code_snapshot_hash": manifest.get("code_snapshot_hash"),
        "parameters": manifest.get("parameters") or {},
        "overall": overall,
        "topics": topics,
        "raw_artifacts_redacted": True,
    }


def run_private_validation_eval(
    *,
    repo_root: Path,
    args: argparse.Namespace,
    config: dict,
    candidate_dir: Path,
    loop_logs: Path,
    label: str,
    policy: dict,
    preferred_run_id: str | None = None,
) -> dict:
    private_root = resolve_repo_path(repo_root, policy["private_eval_dir"])
    private_runs_dir = private_root / "validation_runs"
    validation_dataset_path = resolve_repo_path(repo_root, policy["validation_dataset_path"])
    private_root.mkdir(parents=True, exist_ok=True)
    private_runs_dir.mkdir(parents=True, exist_ok=True)
    private_config = write_private_eval_config(
        repo_root=repo_root,
        config=config,
        private_root=private_root,
        private_runs_dir=private_runs_dir,
        validation_dataset_path=validation_dataset_path,
    )
    private_state = private_eval_state_path(private_root)
    run_number_sync = sync_private_eval_next_run_number(
        state_path=private_state,
        preferred_run_id=preferred_run_id,
    )

    run_command = build_private_run_once_command(
        repo_root,
        args,
        private_config,
        private_state,
        candidate_dir,
        validation_dataset_path,
    )
    run_step_result = run_step(
        repo_root=repo_root,
        command=run_command,
        stdout_path=loop_logs / f"{label}_validation_run_once.stdout.log",
        stderr_path=loop_logs / f"{label}_validation_run_once.stderr.log",
    )
    state_after_run = load_json(private_state)
    run_id = state_after_run.get("latest_run_id")
    result = {
        "run_once": run_step_result,
        "run_id": run_id,
        "eval_once": None,
        "summary": None,
        "summary_path": None,
        "status": "failed" if run_step_result["return_code"] != 0 else "running",
        "run_number_sync": run_number_sync,
    }
    if run_step_result["return_code"] != 0 or not run_id:
        return result

    eval_command = [
        sys.executable,
        str(repo_root / "workspace" / "tools" / "eval_once.py"),
        "--state",
        display_path(private_state, repo_root),
        "--runs-dir",
        display_path(private_runs_dir, repo_root),
        "--run-id",
        run_id,
        "--official-eval",
        args.official_eval,
        "--user-id",
        str(args.user_id),
    ]
    if args.add_to_leaderboard:
        eval_command.append("--add-to-leaderboard")
    eval_step_result = run_step(
        repo_root=repo_root,
        command=eval_command,
        stdout_path=loop_logs / f"{label}_validation_eval_once.stdout.log",
        stderr_path=loop_logs / f"{label}_validation_eval_once.stderr.log",
    )
    result["eval_once"] = eval_step_result
    summary = run_summary(repo_root, private_runs_dir, run_id)
    public_summary = validation_public_summary(
        repo_root=repo_root,
        private_runs_dir=private_runs_dir,
        run_id=run_id,
        summary=summary,
    )
    summary_path = private_root / "validation_summaries" / f"{run_id}_{label}.json"
    write_json(summary_path, public_summary)
    result["summary"] = public_summary
    result["summary_path"] = display_path(summary_path, repo_root)
    result["status"] = "completed" if eval_step_result["return_code"] == 0 else "failed"
    return result


def topic_regression_penalty(candidate_topics: dict, baseline_topics: dict, metric: str) -> float:
    weighted_loss = 0.0
    total_count = 0
    for topic, baseline in baseline_topics.items():
        candidate = candidate_topics.get(topic)
        if not candidate:
            continue
        count = int(baseline.get("count") or candidate.get("count") or 0)
        baseline_value = to_float(baseline.get(metric))
        candidate_value = to_float(candidate.get(metric))
        if count <= 0 or baseline_value is None or candidate_value is None:
            continue
        weighted_loss += count * max(0.0, baseline_value - candidate_value)
        total_count += count
    if total_count <= 0:
        return 0.0
    return weighted_loss / total_count


def generalization_score(
    *,
    train_summary: dict | None,
    validation_summary: dict,
    baseline_validation_summary: dict | None,
    policy: dict,
) -> dict:
    metric = policy["metric"]
    mode = policy.get("acceptance_mode", "train_metric")
    train_value = to_float((train_summary or {}).get(metric))
    train_acc = to_float((train_summary or {}).get("acc"))
    validation_value = to_float((validation_summary.get("overall") or {}).get(metric))
    validation_acc = to_float((validation_summary.get("overall") or {}).get("acc"))
    if mode == "train_metric":
        return {
            "metric": metric,
            "mode": mode,
            "score": train_value,
            "validation_value": validation_value,
            "validation_acc": validation_acc,
            "train_value": train_value,
            "train_acc": train_acc,
            "train_component_value": train_value,
            "weighted_raw_score": train_value,
            "train_weight": policy["train_weight"],
            "validation_weight": policy["validation_weight"],
            "train_gap": None,
            "topic_regression": None,
            "train_gap_penalty": policy["train_gap_penalty"],
            "topic_regression_penalty": policy["topic_regression_penalty"],
        }
    if validation_value is None:
        return {
            "metric": metric,
            "mode": mode,
            "score": None,
            "validation_value": None,
            "validation_acc": validation_acc,
            "train_value": train_value,
            "train_acc": train_acc,
            "train_component_value": train_value,
            "weighted_raw_score": None,
            "train_gap": None,
            "topic_regression": None,
        }
    train_component_value = train_value if train_value is not None else validation_value
    train_gap = max(0.0, train_component_value - validation_value)
    topic_regression = 0.0
    if baseline_validation_summary:
        topic_regression = topic_regression_penalty(
            validation_summary.get("topics") or {},
            baseline_validation_summary.get("topics") or {},
            metric,
        )
    weighted_raw_score = (
        policy["validation_weight"] * validation_value
        + policy["train_weight"] * train_component_value
    )
    score = (
        weighted_raw_score
        - policy["train_gap_penalty"] * train_gap
        - policy["topic_regression_penalty"] * topic_regression
    )
    if policy.get("acceptance_mode") == "hard_threshold":
        score = validation_value
    return {
        "metric": metric,
        "mode": mode,
        "score": score,
        "validation_value": validation_value,
        "validation_acc": validation_acc,
        "train_value": train_value,
        "train_acc": train_acc,
        "train_component_value": train_component_value,
        "weighted_raw_score": weighted_raw_score,
        "train_weight": policy["train_weight"],
        "validation_weight": policy["validation_weight"],
        "train_gap": train_gap,
        "topic_regression": topic_regression,
        "train_gap_penalty": policy["train_gap_penalty"],
        "topic_regression_penalty": policy["topic_regression_penalty"],
    }


def threshold_check(
    *,
    name: str,
    passed: bool,
    candidate_value: float | None,
    baseline_value: float | None,
    threshold: float | None,
) -> dict:
    return {
        "name": name,
        "passed": bool(passed),
        "candidate_value": candidate_value,
        "baseline_value": baseline_value,
        "threshold": threshold,
    }


def hard_threshold_acceptance_decision(
    *,
    candidate_score: dict,
    baseline_score: dict,
    policy: dict,
    candidate_quality: dict | None = None,
) -> dict:
    metric = policy["metric"]
    min_delta = float(policy["min_delta"])
    train_metric_tolerance = float(policy["train_metric_tolerance"])
    train_acc_tolerance = float(policy["train_acc_tolerance"])
    validation_acc_tolerance = float(policy["validation_acc_tolerance"])
    topic_regression_tolerance = float(policy["topic_regression_tolerance"])

    candidate_validation = to_float(candidate_score.get("validation_value"))
    baseline_validation = to_float(baseline_score.get("validation_value"))
    candidate_train = to_float(candidate_score.get("train_value"))
    baseline_train = to_float(baseline_score.get("train_value"))
    candidate_validation_acc = to_float(candidate_score.get("validation_acc"))
    baseline_validation_acc = to_float(baseline_score.get("validation_acc"))
    candidate_train_acc = to_float(candidate_score.get("train_acc"))
    baseline_train_acc = to_float(baseline_score.get("train_acc"))
    topic_regression = to_float(candidate_score.get("topic_regression"))
    candidate_quality = candidate_quality or {}
    train_quality = candidate_quality.get("train") or {}
    validation_quality = candidate_quality.get("validation") or {}

    checks = []
    checks.append(
        threshold_check(
            name="validation_metric_min_delta",
            passed=(
                candidate_validation is not None
                and baseline_validation is not None
                and candidate_validation >= baseline_validation + min_delta
            ),
            candidate_value=candidate_validation,
            baseline_value=baseline_validation,
            threshold=min_delta,
        )
    )
    checks.append(
        threshold_check(
            name="train_metric_regression_tolerance",
            passed=(
                candidate_train is not None
                and baseline_train is not None
                and candidate_train >= baseline_train - train_metric_tolerance
            ),
            candidate_value=candidate_train,
            baseline_value=baseline_train,
            threshold=train_metric_tolerance,
        )
    )
    checks.append(
        threshold_check(
            name="validation_acc_regression_tolerance",
            passed=(
                candidate_validation_acc is not None
                and baseline_validation_acc is not None
                and candidate_validation_acc >= baseline_validation_acc - validation_acc_tolerance
            ),
            candidate_value=candidate_validation_acc,
            baseline_value=baseline_validation_acc,
            threshold=validation_acc_tolerance,
        )
    )
    checks.append(
        threshold_check(
            name="train_acc_regression_tolerance",
            passed=(
                candidate_train_acc is not None
                and baseline_train_acc is not None
                and candidate_train_acc >= baseline_train_acc - train_acc_tolerance
            ),
            candidate_value=candidate_train_acc,
            baseline_value=baseline_train_acc,
            threshold=train_acc_tolerance,
        )
    )
    checks.append(
        threshold_check(
            name="topic_regression_tolerance",
            passed=topic_regression is not None and topic_regression <= topic_regression_tolerance,
            candidate_value=topic_regression,
            baseline_value=0.0,
            threshold=topic_regression_tolerance,
        )
    )
    checks.append(
        threshold_check(
            name="train_predictions_complete",
            passed=bool(train_quality.get("complete")),
            candidate_value=to_float(train_quality.get("incomplete_count")),
            baseline_value=0.0,
            threshold=0.0,
        )
    )
    checks.append(
        threshold_check(
            name="validation_predictions_complete",
            passed=bool(validation_quality.get("complete")),
            candidate_value=to_float(validation_quality.get("incomplete_count")),
            baseline_value=0.0,
            threshold=0.0,
        )
    )

    missing = [
        check["name"]
        for check in checks
        if check["candidate_value"] is None
        or (check["name"] != "topic_regression_tolerance" and check["baseline_value"] is None)
    ]
    failed = [check["name"] for check in checks if not check["passed"]]
    accepted = not missing and not failed
    reason = "candidate_hard_thresholds_satisfied" if accepted else "candidate_hard_thresholds_not_satisfied"
    if missing:
        reason = "acceptance_score_missing"
    elif failed:
        reason = failed[0]
    return {
        "mode": "hard_threshold",
        "metric": metric,
        "accepted": accepted,
        "reason": reason,
        "checks": checks,
        "failed_checks": failed,
        "missing_checks": missing,
    }


def train_metric_acceptance_decision(
    *,
    candidate_score: dict,
    baseline_score: dict,
    policy: dict,
    candidate_quality: dict | None = None,
) -> dict:
    metric = policy["metric"]
    train_min_delta = float(policy.get("train_min_delta", policy.get("min_delta", 0.3)))
    train_acc_tolerance = float(policy["train_acc_tolerance"])

    candidate_train = to_float(candidate_score.get("train_value"))
    baseline_train = to_float(baseline_score.get("train_value"))
    candidate_train_acc = to_float(candidate_score.get("train_acc"))
    baseline_train_acc = to_float(baseline_score.get("train_acc"))
    candidate_quality = candidate_quality or {}
    train_quality = candidate_quality.get("train") or {}

    checks = [
        threshold_check(
            name="train_metric_min_delta",
            passed=(
                candidate_train is not None
                and baseline_train is not None
                and candidate_train >= baseline_train + train_min_delta
            ),
            candidate_value=candidate_train,
            baseline_value=baseline_train,
            threshold=train_min_delta,
        ),
        threshold_check(
            name="train_acc_regression_tolerance",
            passed=(
                candidate_train_acc is not None
                and baseline_train_acc is not None
                and candidate_train_acc >= baseline_train_acc - train_acc_tolerance
            ),
            candidate_value=candidate_train_acc,
            baseline_value=baseline_train_acc,
            threshold=train_acc_tolerance,
        ),
        threshold_check(
            name="train_predictions_complete",
            passed=bool(train_quality.get("complete")),
            candidate_value=to_float(train_quality.get("incomplete_count")),
            baseline_value=0.0,
            threshold=0.0,
        ),
    ]
    missing = [
        check["name"]
        for check in checks
        if check["candidate_value"] is None or check["baseline_value"] is None
    ]
    failed = [check["name"] for check in checks if not check["passed"]]
    accepted = not missing and not failed
    reason = "candidate_train_metric_improved" if accepted else "candidate_train_metric_not_improved"
    if missing:
        reason = "train_acceptance_score_missing"
    elif failed:
        reason = failed[0]
    return {
        "mode": "train_metric",
        "metric": metric,
        "accepted": accepted,
        "reason": reason,
        "checks": checks,
        "failed_checks": failed,
        "missing_checks": missing,
        "validation_role": policy.get("validation_role", "monitor_only"),
    }


def hard_threshold_train_precheck_decision(
    *,
    candidate_train_summary: dict | None,
    baseline_train_summary: dict | None,
    policy: dict,
    train_quality: dict | None = None,
) -> dict:
    metric = policy["metric"]
    train_metric_tolerance = float(policy["train_metric_tolerance"])
    train_acc_tolerance = float(policy["train_acc_tolerance"])
    candidate_train = to_float((candidate_train_summary or {}).get(metric))
    baseline_train = to_float((baseline_train_summary or {}).get(metric))
    candidate_train_acc = to_float((candidate_train_summary or {}).get("acc"))
    baseline_train_acc = to_float((baseline_train_summary or {}).get("acc"))
    train_quality = train_quality or {}

    checks = [
        threshold_check(
            name="train_metric_regression_tolerance",
            passed=(
                candidate_train is not None
                and baseline_train is not None
                and candidate_train >= baseline_train - train_metric_tolerance
            ),
            candidate_value=candidate_train,
            baseline_value=baseline_train,
            threshold=train_metric_tolerance,
        ),
        threshold_check(
            name="train_acc_regression_tolerance",
            passed=(
                candidate_train_acc is not None
                and baseline_train_acc is not None
                and candidate_train_acc >= baseline_train_acc - train_acc_tolerance
            ),
            candidate_value=candidate_train_acc,
            baseline_value=baseline_train_acc,
            threshold=train_acc_tolerance,
        ),
        threshold_check(
            name="train_predictions_complete",
            passed=bool(train_quality.get("complete")),
            candidate_value=to_float(train_quality.get("incomplete_count")),
            baseline_value=0.0,
            threshold=0.0,
        ),
    ]
    missing = [
        check["name"]
        for check in checks
        if check["candidate_value"] is None or check["baseline_value"] is None
    ]
    failed = [check["name"] for check in checks if not check["passed"]]
    accepted = not missing and not failed
    reason = "train_precheck_satisfied" if accepted else "train_precheck_not_satisfied"
    if missing:
        reason = "train_precheck_missing_metrics"
    elif failed:
        reason = failed[0]
    return {
        "mode": "hard_threshold_train_precheck",
        "metric": metric,
        "accepted": accepted,
        "reason": reason,
        "checks": checks,
        "failed_checks": failed,
        "missing_checks": missing,
    }


def write_validation_summary_index(repo_root: Path, policy: dict, payload: dict) -> str:
    private_root = resolve_repo_path(repo_root, policy["private_eval_dir"])
    summary_path = private_root / "validation_summary.json"
    write_json(summary_path, payload)
    return display_path(summary_path, repo_root)


def write_accepted_best_validation_index(
    *,
    repo_root: Path,
    policy: dict,
    run_id: str | None,
    code_hash: str,
    train_summary: dict | None,
    validation_summary: dict,
    acceptance_score: dict,
    reason: str,
) -> str:
    summary_index = {
        "schema_version": "validation_gate_summary.v1",
        "updated_at": utc_now(),
        "policy": policy,
        "latest_gate": {
            "status": "baseline_ready",
            "accepted": False,
            "reason": reason,
            "baseline_score": acceptance_score,
            "candidate_score": None,
            "baseline_validation": validation_summary,
            "candidate_validation": None,
        },
        "accepted_best": {
            "run_id": run_id,
            "code_hash": code_hash,
            "train_summary": public_metric_summary(train_summary),
            "validation_summary": validation_summary,
            "acceptance_score": acceptance_score,
            "updated_at": utc_now(),
        },
    }
    return write_validation_summary_index(repo_root, policy, summary_index)


def ensure_best_validation_baseline(
    *,
    repo_root: Path,
    args: argparse.Namespace,
    config: dict,
    state_path: Path,
    runs_dir: Path,
    loop_logs: Path,
    policy: dict,
) -> dict:
    state = load_json(state_path)
    best_dir = resolve_repo_path(repo_root, configured_best_dir(config))
    validation_dataset_path = resolve_repo_path(repo_root, policy["validation_dataset_path"])
    best_hash = hash_directory(best_dir)
    validation_hash = hash_file(validation_dataset_path)
    existing = state.get("generalization_best") or {}
    validation_summary = load_validation_summary_from_state_record(repo_root, config, existing)
    if (
        validation_summary
        and existing.get("code_hash") == best_hash
        and validation_summary.get("dataset_hash") == validation_hash
        and (validation_summary.get("overall") or {}).get(policy["metric"]) is not None
    ):
        train_summary = run_summary(repo_root, runs_dir, state.get("best_run_id"))
        score = generalization_score(
            train_summary=train_summary,
            validation_summary=validation_summary,
            baseline_validation_summary=None,
            policy=policy,
        )
        validation_summary_path = existing.get("validation_summary_path")
        index_path = write_accepted_best_validation_index(
            repo_root=repo_root,
            policy=policy,
            run_id=state.get("best_run_id"),
            code_hash=best_hash,
            train_summary=train_summary,
            validation_summary=validation_summary,
            acceptance_score=score,
            reason="baseline_validation_reused",
        )
        state["generalization_best"] = state_generalization_best_record(
            run_id=state.get("best_run_id"),
            code_hash=best_hash,
            train_summary=train_summary,
            validation_summary=validation_summary,
            acceptance_score=score,
            validation_summary_path=validation_summary_path,
        )
        state["generalization_best"]["validation_summary_index"] = index_path
        write_json(state_path, state)
        return {
            "reused": True,
            "train_summary": train_summary,
            "validation_summary": validation_summary,
            "score": score,
        }

    validation_result = run_private_validation_eval(
        repo_root=repo_root,
        args=args,
        config=config,
        candidate_dir=best_dir,
        loop_logs=loop_logs,
        label="best_baseline",
        policy=policy,
        preferred_run_id=state.get("best_run_id"),
    )
    if validation_result["status"] != "completed":
        return {
            "reused": False,
            "status": "failed",
            "validation_result": validation_result,
        }
    train_summary = run_summary(repo_root, runs_dir, state.get("best_run_id"))
    score = generalization_score(
        train_summary=train_summary,
        validation_summary=validation_result["summary"],
        baseline_validation_summary=None,
        policy=policy,
    )
    index_path = write_accepted_best_validation_index(
        repo_root=repo_root,
        policy=policy,
        run_id=state.get("best_run_id"),
        code_hash=best_hash,
        train_summary=train_summary,
        validation_summary=validation_result["summary"],
        acceptance_score=score,
        reason="baseline_validation_initialized",
    )
    state["generalization_best"] = state_generalization_best_record(
        run_id=state.get("best_run_id"),
        code_hash=best_hash,
        train_summary=train_summary,
        validation_summary=validation_result["summary"],
        acceptance_score=score,
        validation_summary_path=validation_result.get("summary_path"),
    )
    state["generalization_best"]["validation_summary_index"] = index_path
    write_json(state_path, state)
    return {
        "reused": False,
        "train_summary": train_summary,
        "validation_summary": validation_result["summary"],
        "validation_result": validation_result,
        "score": score,
    }


def promote_generalized_candidate(
    *,
    repo_root: Path,
    config: dict,
    state_path: Path,
    runs_dir: Path,
    run_id: str,
    train_summary: dict,
    validation_result: dict,
    acceptance_score: dict,
) -> dict:
    promotion = promote_run_to_best(
        repo_root=repo_root,
        config=config,
        state_path=state_path,
        runs_dir=runs_dir,
        run_id=run_id,
    )
    best_dir = resolve_repo_path(repo_root, configured_best_dir(config))
    state = load_json(state_path)
    state["best_run_id"] = run_id
    state["best_score"] = {
        "seed": train_summary.get("seed"),
        "acc": train_summary.get("acc"),
        "updated_at": utc_now(),
        "selection": "train_metric_gate_with_validation_monitor",
    }
    state["generalization_best"] = state_generalization_best_record(
        run_id=run_id,
        code_hash=hash_directory(best_dir),
        train_summary=train_summary,
        validation_summary=validation_result.get("summary") or {},
        acceptance_score=acceptance_score,
    )
    write_json(state_path, state)
    return promotion


def run_generalization_gate(
    *,
    repo_root: Path,
    args: argparse.Namespace,
    config: dict,
    state_path: Path,
    runs_dir: Path,
    loop_logs: Path,
    candidate_dir: Path,
    candidate_train_summary: dict,
    policy: dict,
    label: str = "candidate",
) -> dict:
    state = load_json(state_path)
    baseline_train_summary = run_summary(repo_root, runs_dir, state.get("best_run_id"))
    private_runs_dir = resolve_repo_path(repo_root, policy["private_eval_dir"]) / "validation_runs"
    train_quality = prediction_quality_summary(
        repo_root,
        runs_dir,
        candidate_train_summary.get("run_id"),
    )
    candidate_quality = {
        "train": train_quality,
        "validation": prediction_quality_summary(
            repo_root,
            private_runs_dir,
            None,
        ),
    }
    train_only_validation = {"overall": {}}
    baseline_train_score = generalization_score(
        train_summary=baseline_train_summary,
        validation_summary=train_only_validation,
        baseline_validation_summary=None,
        policy=policy,
    )
    candidate_train_score = generalization_score(
        train_summary=candidate_train_summary,
        validation_summary=train_only_validation,
        baseline_validation_summary=None,
        policy=policy,
    )
    gate = {
        "schema_version": "generalization_gate.v1",
        "policy": policy,
        "baseline": {
            "reused": None,
            "train_summary": public_metric_summary(baseline_train_summary),
            "validation_summary": None,
            "acceptance_score": baseline_train_score,
        },
        "candidate": {
            "train_summary": public_metric_summary(candidate_train_summary),
            "validation_summary": None,
            "acceptance_score": candidate_train_score,
            "prediction_quality": candidate_quality,
        },
        "accepted": False,
        "promotion": None,
        "reason": None,
        "acceptance_decision": None,
        "status": "running",
    }

    mode = policy.get("acceptance_mode", "train_metric")
    train_precheck = None
    if mode == "train_metric":
        train_precheck = train_metric_acceptance_decision(
            candidate_score=candidate_train_score,
            baseline_score=baseline_train_score,
            policy=policy,
            candidate_quality=candidate_quality,
        )
    elif mode == "hard_threshold":
        train_precheck = hard_threshold_train_precheck_decision(
            candidate_train_summary=candidate_train_summary,
            baseline_train_summary=baseline_train_summary,
            policy=policy,
            train_quality=train_quality,
        )
    if train_precheck is not None:
        gate["train_precheck_decision"] = train_precheck
        if not train_precheck["accepted"]:
            acceptance_decision = {
                **train_precheck,
                "validation_skipped": True,
                "skipped_checks": [
                    "private_validation_monitor",
                    "validation_metric_min_delta",
                    "validation_acc_regression_tolerance",
                    "topic_regression_tolerance",
                    "validation_predictions_complete",
                ],
            }
            gate["acceptance_decision"] = acceptance_decision
            gate["status"] = "failed" if train_precheck["missing_checks"] else "rejected"
            gate["reason"] = train_precheck["reason"]
            candidate_quality["validation"] = {
                "run_id": None,
                "status": "skipped",
                "reason": "train_precheck_not_satisfied",
                "prediction_rows": None,
                "expected_rows": None,
                "empty_answer_count": None,
                "incomplete_count": None,
                "complete": False,
            }
            return gate

    baseline = ensure_best_validation_baseline(
        repo_root=repo_root,
        args=args,
        config=config,
        state_path=state_path,
        runs_dir=runs_dir,
        loop_logs=loop_logs,
        policy=policy,
    )
    gate["baseline"] = {
        "reused": baseline.get("reused"),
        "train_summary": public_metric_summary(baseline.get("train_summary")),
        "validation_summary": baseline.get("validation_summary"),
        "acceptance_score": baseline.get("score"),
    }
    gate["candidate"]["acceptance_score"] = None
    if baseline.get("status") == "failed":
        gate["status"] = "failed"
        gate["reason"] = "baseline_validation_failed"
        return gate

    baseline_score = baseline.get("score") or generalization_score(
        train_summary=baseline.get("train_summary"),
        validation_summary=baseline["validation_summary"],
        baseline_validation_summary=None,
        policy=policy,
    )
    gate["baseline"]["acceptance_score"] = baseline_score
    candidate_validation = None
    candidate_score = None
    gate["candidate"]["prediction_quality"] = candidate_quality

    should_run_validation = True
    if policy.get("acceptance_mode") == "hard_threshold":
        train_precheck = hard_threshold_train_precheck_decision(
            candidate_train_summary=candidate_train_summary,
            baseline_train_summary=baseline.get("train_summary"),
            policy=policy,
            train_quality=train_quality,
        )
        gate["train_precheck_decision"] = train_precheck
        if not train_precheck["accepted"]:
            should_run_validation = False
            acceptance_decision = {
                **train_precheck,
                "validation_skipped": True,
                "skipped_checks": [
                    "validation_metric_min_delta",
                    "validation_acc_regression_tolerance",
                    "topic_regression_tolerance",
                    "validation_predictions_complete",
                ],
            }
            gate["acceptance_decision"] = acceptance_decision
            gate["status"] = "failed" if train_precheck["missing_checks"] else "rejected"
            gate["reason"] = train_precheck["reason"]
            candidate_quality["validation"] = {
                "run_id": None,
                "status": "skipped",
                "reason": "train_precheck_not_satisfied",
                "prediction_rows": None,
                "expected_rows": None,
                "empty_answer_count": None,
                "incomplete_count": None,
                "complete": False,
            }

    if should_run_validation:
        candidate_validation = run_private_validation_eval(
            repo_root=repo_root,
            args=args,
            config=config,
            candidate_dir=candidate_dir,
            loop_logs=loop_logs,
            label=label,
            policy=policy,
            preferred_run_id=candidate_train_summary.get("run_id"),
        )
        gate["candidate"]["validation_summary"] = candidate_validation.get("summary")
        if candidate_validation["status"] != "completed":
            gate["status"] = "failed"
            gate["reason"] = "candidate_validation_failed"
            return gate

        candidate_score = generalization_score(
            train_summary=candidate_train_summary,
            validation_summary=candidate_validation["summary"],
            baseline_validation_summary=baseline.get("validation_summary"),
            policy=policy,
        )
        gate["candidate"]["acceptance_score"] = candidate_score
        candidate_quality["validation"] = prediction_quality_summary(
            repo_root,
            private_runs_dir,
            candidate_validation.get("run_id"),
        )
        gate["candidate"]["prediction_quality"] = candidate_quality

    if should_run_validation and policy.get("acceptance_mode") == "hard_threshold":
        acceptance_decision = hard_threshold_acceptance_decision(
            candidate_score=candidate_score,
            baseline_score=baseline_score,
            policy=policy,
            candidate_quality=candidate_quality,
        )
        gate["acceptance_decision"] = acceptance_decision
        if acceptance_decision["missing_checks"]:
            gate["status"] = "failed"
            gate["reason"] = acceptance_decision["reason"]
        elif acceptance_decision["accepted"]:
            gate["accepted"] = True
            gate["status"] = "accepted"
            gate["reason"] = acceptance_decision["reason"]
            gate["promotion"] = promote_generalized_candidate(
                repo_root=repo_root,
                config=config,
                state_path=state_path,
                runs_dir=runs_dir,
                run_id=candidate_train_summary["run_id"],
                train_summary=candidate_train_summary,
                validation_result=candidate_validation,
                acceptance_score=candidate_score,
            )
        else:
            gate["status"] = "rejected"
            gate["reason"] = acceptance_decision["reason"]
    elif should_run_validation and policy.get("acceptance_mode") == "train_metric":
        acceptance_decision = train_metric_acceptance_decision(
            candidate_score=candidate_score,
            baseline_score=baseline_score,
            policy=policy,
            candidate_quality=candidate_quality,
        )
        gate["acceptance_decision"] = acceptance_decision
        if acceptance_decision["missing_checks"]:
            gate["status"] = "failed"
            gate["reason"] = acceptance_decision["reason"]
        elif acceptance_decision["accepted"]:
            gate["accepted"] = True
            gate["status"] = "accepted"
            gate["reason"] = acceptance_decision["reason"]
            gate["promotion"] = promote_generalized_candidate(
                repo_root=repo_root,
                config=config,
                state_path=state_path,
                runs_dir=runs_dir,
                run_id=candidate_train_summary["run_id"],
                train_summary=candidate_train_summary,
                validation_result=candidate_validation,
                acceptance_score=candidate_score,
            )
        else:
            gate["status"] = "rejected"
            gate["reason"] = acceptance_decision["reason"]
    elif should_run_validation:
        candidate_value = candidate_score.get("score")
        baseline_value = baseline_score.get("score")
        if candidate_value is None or baseline_value is None:
            gate["status"] = "failed"
            gate["reason"] = "acceptance_score_missing"
        elif candidate_value > baseline_value + policy["min_delta"]:
            gate["accepted"] = True
            gate["status"] = "accepted"
            gate["reason"] = "candidate_generalization_score_improved"
            gate["promotion"] = promote_generalized_candidate(
                repo_root=repo_root,
                config=config,
                state_path=state_path,
                runs_dir=runs_dir,
                run_id=candidate_train_summary["run_id"],
                train_summary=candidate_train_summary,
                validation_result=candidate_validation,
                acceptance_score=candidate_score,
            )
        else:
            gate["status"] = "rejected"
            gate["reason"] = "candidate_generalization_score_not_improved"

    if gate["status"] not in {"accepted", "failed", "rejected"}:
        gate["status"] = "failed"
        gate["reason"] = gate["reason"] or "acceptance_decision_missing"

    accepted_train_summary = candidate_train_summary if gate["accepted"] else baseline.get("train_summary")
    accepted_validation_summary = (
        candidate_validation.get("summary")
        if gate["accepted"]
        else baseline.get("validation_summary")
    )
    accepted_score = candidate_score if gate["accepted"] else baseline_score
    candidate_validation_summary = candidate_validation.get("summary") if candidate_validation else None
    accepted_code_hash = hash_directory(resolve_repo_path(repo_root, configured_best_dir(config)))
    summary_index = {
        "schema_version": "validation_gate_summary.v1",
        "updated_at": utc_now(),
        "policy": policy,
        "latest_gate": {
            "status": gate["status"],
            "accepted": gate["accepted"],
            "reason": gate["reason"],
            "baseline_score": baseline_score,
            "candidate_score": candidate_score,
            "acceptance_decision": gate.get("acceptance_decision"),
            "baseline_validation": baseline.get("validation_summary"),
            "candidate_validation": candidate_validation_summary,
        },
        "accepted_best": {
            "run_id": (accepted_train_summary or {}).get("run_id"),
            "code_hash": accepted_code_hash,
            "train_summary": public_metric_summary(accepted_train_summary),
            "validation_summary": accepted_validation_summary,
            "acceptance_score": accepted_score,
            "updated_at": utc_now(),
        },
    }
    gate["validation_summary_index"] = write_validation_summary_index(repo_root, policy, summary_index)
    return gate


def reuse_before_evaluation(
    *,
    repo_root: Path,
    args: argparse.Namespace,
    config: dict,
    state_path: Path,
    runs_dir: Path,
    run_id: str,
    reason: str = "explicit_reuse_before_run_id",
    promote_improvements: bool = True,
) -> tuple[dict, dict | None]:
    validation = validate_reusable_before_run(
        repo_root=repo_root,
        args=args,
        config=config,
        runs_dir=runs_dir,
        run_id=run_id,
    )
    if validation["errors"]:
        errors = ", ".join(validation["errors"])
        raise ValueError(f"Cannot reuse {run_id} as before evaluation: {errors}")

    summary = run_summary(repo_root, runs_dir, run_id)
    if promote_improvements:
        best_result = refresh_best_run(repo_root, state_path, runs_dir, run_id)
    else:
        state = load_json(state_path)
        best_result = {
            "updated": False,
            "best_run": run_summary(repo_root, runs_dir, state.get("best_run_id")),
            "reason": "best_update_disabled",
        }

    result = {
        "run_once": {
            "reused": True,
            "command": None,
            "return_code": 0,
            "source_run_id": run_id,
            "reason": reason,
        },
        "run_id": run_id,
        "eval_once": {
            "reused": True,
            "command": None,
            "return_code": 0,
            "source_run_id": run_id,
            "reason": "official_eval_already_completed",
        },
        "summary": summary,
        "best": best_result,
        "reuse_validation": validation,
    }
    return result, summary


def codex_model_from_args(args: argparse.Namespace, config: dict, verifier: bool = False) -> str | None:
    if verifier and args.verifier_model is not None:
        return args.verifier_model
    return args.codex_model if args.codex_model is not None else config.get("codex_model")


def read_prompt_template(repo_root: Path, value: str) -> str:
    return resolve_repo_path(repo_root, value).read_text(encoding="utf-8")


def verified_context_prompt_files(args: argparse.Namespace, config: dict) -> dict[str, str]:
    shared_override = args.context_prompt_file
    return {
        "proposer": args.proposer_context_file
        or shared_override
        or config.get("codex_proposer_context_file", "workspace/prompts/proposer_context.txt"),
        "verifier": args.verifier_context_file
        or shared_override
        or config.get("codex_verifier_context_file", "workspace/prompts/verifier_context.txt"),
        "implement": args.implement_context_file
        or shared_override
        or config.get("codex_implement_context_file", "workspace/prompts/implement_context.txt"),
    }


def run_verified_codex_flow(
    *,
    repo_root: Path,
    args: argparse.Namespace,
    config: dict,
    config_path: Path,
    state_path: Path,
    candidate_dir: Path,
    loop_dir: Path,
    round_index: int,
) -> tuple[dict, int]:
    state = load_json(state_path)
    runs_dir = resolve_repo_path(repo_root, config["runs_dir"])
    sessions_dir = resolve_repo_path(repo_root, config.get("codex_sessions_dir", "private_workspace/codex_sessions"))
    effective_portfolio_size = effective_verified_portfolio_size(args)
    gate_id = f"round_{round_index:03d}"
    proposal_gate_dir = loop_dir / "proposal_gate" / gate_id
    proposal_gate_dir.mkdir(parents=True, exist_ok=True)

    proposal_set_path = proposal_gate_dir / "proposal_set.json"
    proposals_markdown_path = proposal_gate_dir / "proposals.md"
    decision_path = proposal_gate_dir / "decision.json"
    decision_markdown_path = proposal_gate_dir / "decision.md"
    rendered_propose_prompt = proposal_gate_dir / "propose_prompt.txt"
    rendered_verify_prompt = proposal_gate_dir / "verify_prompt.txt"
    rendered_implement_prompt = proposal_gate_dir / "implement_prompt.txt"
    prompt_context_dir = proposal_gate_dir / "context"

    user_prompt_file = args.prompt_file or config.get("codex_prompt_file", "workspace/prompts/optimize_current.txt")
    user_prompt = read_prompt_template(repo_root, user_prompt_file)
    context_prompt_files = verified_context_prompt_files(args, config)
    proposer_context_template = read_prompt_template(repo_root, context_prompt_files["proposer"])
    verifier_context_template = read_prompt_template(repo_root, context_prompt_files["verifier"])
    implement_context_template = read_prompt_template(repo_root, context_prompt_files["implement"])
    run_manifests = list_run_manifests(repo_root, runs_dir)
    public_context = write_public_context_pack(
        repo_root=repo_root,
        config=config,
        config_path=config_path,
        state_path=state_path,
        state=state,
        run_manifests=run_manifests,
        candidate_dir=candidate_dir,
    )
    prompt_values_common = {
        "proposal_count": args.proposal_count,
        "portfolio_size": effective_portfolio_size,
        "requested_portfolio_size": args.portfolio_size,
        "proposal_gate_dir": display_path(proposal_gate_dir, repo_root),
        "proposal_set_path": display_path(proposal_set_path, repo_root),
        "decision_path": display_path(decision_path, repo_root),
        "proposal_set_json": "{}",
        "decision_json": "{}",
        "selected_proposal_id": "",
        "selected_proposal_json": "{}",
    }
    proposer_values = codex_prompt_values(
        repo_root=repo_root,
        config_path=config_path,
        state_path=state_path,
        config=config,
        state=state,
        run_manifests=run_manifests,
        user_prompt=user_prompt,
        prompt_file=user_prompt_file,
        candidate_dir=candidate_dir,
        verifier=False,
        context_dir=None,
        context_prefix="proposer_public",
        public_context=public_context,
    )
    verifier_values = codex_prompt_values(
        repo_root=repo_root,
        config_path=config_path,
        state_path=state_path,
        config=config,
        state=state,
        run_manifests=run_manifests,
        user_prompt=user_prompt,
        prompt_file=user_prompt_file,
        candidate_dir=candidate_dir,
        verifier=True,
        context_dir=prompt_context_dir,
        context_prefix="verifier_private",
        public_context=public_context,
    )
    verifier_log_values = verifier_values
    implement_values = codex_prompt_values(
        repo_root=repo_root,
        config_path=config_path,
        state_path=state_path,
        config=config,
        state=state,
        run_manifests=run_manifests,
        user_prompt=user_prompt,
        prompt_file=user_prompt_file,
        candidate_dir=candidate_dir,
        verifier=False,
        public_context=public_context,
    )

    propose_prompt = render_context_prompt(proposer_context_template, {**proposer_values, **prompt_values_common})
    verify_prompt = render_context_prompt(verifier_context_template, {**verifier_values, **prompt_values_common})
    verify_prompt_log = render_context_prompt(verifier_context_template, {**verifier_log_values, **prompt_values_common})
    implement_prompt = render_context_prompt(implement_context_template, {**implement_values, **prompt_values_common})
    rendered_propose_prompt.write_text(propose_prompt, encoding="utf-8")
    rendered_verify_prompt.write_text(verify_prompt_log, encoding="utf-8")
    rendered_implement_prompt.write_text(implement_prompt, encoding="utf-8")
    write_status_markdown(
        proposals_markdown_path,
        "Proposer Improvement Proposals",
        "No proposal set has been submitted yet.",
        {"gate_id": gate_id},
    )
    write_status_markdown(
        decision_markdown_path,
        "Verifier Decision",
        "No verifier decision has been submitted yet.",
        {"gate_id": gate_id},
    )

    gate_record = {
        "gate_id": gate_id,
        "loop_id": loop_dir.name,
        "loop_dir": display_path(loop_dir, repo_root),
        "loop_manifest": display_path(loop_dir / "manifest.json", repo_root),
        "round": round_index,
        "candidate_dir": display_path(candidate_dir, repo_root),
        "candidate_entry": display_path(candidate_dir / "evaluation.py", repo_root),
        "mode": "verified",
        "proposal_gate_dir": display_path(proposal_gate_dir, repo_root),
        "public_context": public_context,
        "proposal_set": display_path(proposal_set_path, repo_root),
        "proposals_markdown": display_path(proposals_markdown_path, repo_root),
        "decision": display_path(decision_path, repo_root),
        "decision_markdown": display_path(decision_markdown_path, repo_root),
        "rendered_prompts": {
            "propose": display_path(rendered_propose_prompt, repo_root),
            "verify": display_path(rendered_verify_prompt, repo_root),
            "implement": display_path(rendered_implement_prompt, repo_root),
        },
        "prompt_templates": {
            "user_prompt": user_prompt_file,
            "proposer_context": context_prompt_files["proposer"],
            "verifier_context": context_prompt_files["verifier"],
            "implement_context": context_prompt_files["implement"],
        },
        "requested_portfolio_size": args.portfolio_size,
        "effective_portfolio_size": effective_portfolio_size,
        "proposal_count": None,
        "proposal_summaries": [],
        "proposer_propose": None,
        "proposer_propose_attempts": [],
        "verifier": None,
        "verifier_attempts": [],
        "proposer_implement": None,
        "proposer_implement_attempts": [],
        "change_manifest": None,
        "selected_proposal_id": None,
        "selected_proposal_ids": [],
        "decision_status": None,
        "decision_summary": None,
        "verifier_policy_guard": None,
        "portfolio_candidates": [],
        "failed_portfolio_candidates": [],
        "error": None,
    }

    def persist_gate() -> None:
        write_json(proposal_gate_dir / "gate_record.json", gate_record)

    def finish_gate(return_code: int) -> tuple[dict, int]:
        persist_gate()
        return gate_record, return_code

    persist_gate()

    proposal_stage = None
    proposal_set = None
    proposal_error = None
    for attempt in range(1, args.codex_stage_attempts + 1):
        proposal_stage = run_codex_prompt(
            repo_root=repo_root,
            sessions_dir=sessions_dir,
            role=f"proposer_propose_a{attempt:02d}",
            prompt=propose_prompt,
            candidate_dir=candidate_dir,
            model=codex_model_from_args(args, config),
            sandbox=args.codex_sandbox or config.get("codex_sandbox", "workspace-write"),
        )
        proposal_stage["attempt"] = attempt
        gate_record["proposer_propose_attempts"].append(proposal_stage)
        gate_record["proposer_propose"] = proposal_stage
        if proposal_stage["changed_candidate"]:
            gate_record["error"] = "proposer_changed_candidate_during_proposal"
            return finish_gate(1)
        try:
            loaded_proposal_set = load_proposal_set(proposal_set_path)
            gate_record["proposal_count"] = len(loaded_proposal_set["proposals"])
            gate_record["proposal_summaries"] = proposal_summaries(loaded_proposal_set)
            write_proposals_markdown(loaded_proposal_set, proposals_markdown_path)
            persist_gate()
            if not proposal_stage["thread_id"]:
                raise ValueError("missing proposer thread_id")
            loaded_proposal_set["proposer_thread_id"] = proposal_stage["thread_id"]
            loaded_proposal_set["proposer_session"] = proposal_stage["session_dir"]
            loaded_proposal_set["accepted_from_attempt"] = attempt
            loaded_proposal_set["proposer_return_code"] = proposal_stage["return_code"]
            proposal_set = loaded_proposal_set
            write_json(proposal_set_path, proposal_set)
            gate_record["proposal_summaries"] = proposal_summaries(proposal_set)
            write_proposals_markdown(proposal_set, proposals_markdown_path)
            persist_gate()
            break
        except Exception as exc:
            proposal_error = exc
            persist_gate()
            if proposal_stage["return_code"] == 0:
                break
    if proposal_set is None:
        gate_record["error"] = f"invalid_or_missing_proposal_set: {proposal_error}"
        write_status_markdown(
            proposals_markdown_path,
            "Proposer Improvement Proposals",
            "Proposal stage did not produce a valid proposal_set.json.",
            {
                "gate_id": gate_id,
                "error": gate_record["error"],
            },
        )
        return finish_gate((proposal_stage or {}).get("return_code") or 1)

    verifier_stage = None
    decision = None
    verifier_error = None
    for attempt in range(1, args.codex_stage_attempts + 1):
        verifier_stage = run_codex_prompt(
            repo_root=repo_root,
            sessions_dir=sessions_dir,
            role=f"verifier_a{attempt:02d}",
            prompt=verify_prompt,
            candidate_dir=candidate_dir,
            model=codex_model_from_args(args, config, verifier=True),
            sandbox=args.verifier_sandbox,
            prompt_log_text=verify_prompt_log,
        )
        verifier_stage["attempt"] = attempt
        gate_record["verifier_attempts"].append(verifier_stage)
        gate_record["verifier"] = verifier_stage
        if verifier_stage["changed_candidate"]:
            gate_record["error"] = "verifier_changed_candidate"
            return finish_gate(1)
        try:
            try:
                loaded_decision = load_decision(decision_path, proposal_set)
            except Exception:
                maybe_write_decision_from_last_message(
                    decision_path,
                    resolve_repo_path(repo_root, verifier_stage["logs"]["last_message"]),
                    overwrite=True,
                )
                loaded_decision = load_decision(decision_path, proposal_set)
            loaded_decision = sanitize_decision_for_proposer(loaded_decision)
            write_json(decision_path, loaded_decision)
            loaded_decision = load_decision(decision_path, proposal_set)
            selected_ids = decision_selected_proposal_ids(loaded_decision)
            if len(selected_ids) > effective_portfolio_size:
                raise ValueError(
                    f"Verifier selected {len(selected_ids)} proposals, but this flow supports exactly one selected proposal"
                )
            family_history = {}
            if public_context.get("family_history"):
                family_history_path = resolve_repo_path(repo_root, public_context["family_history"])
                if family_history_path.exists():
                    family_history = load_json(family_history_path)
            guarded_decision = apply_verifier_policy_guard(
                loaded_decision,
                proposal_set,
                family_history,
            )
            if guarded_decision != loaded_decision:
                gate_record["verifier_policy_guard"] = {
                    "triggered": True,
                    "original_decision": loaded_decision.get("decision"),
                    "original_selected_proposal_id": loaded_decision.get("selected_proposal_id"),
                    "reason": guarded_decision.get("reject_reason"),
                }
                loaded_decision = guarded_decision
                write_json(decision_path, loaded_decision)
                loaded_decision = load_decision(decision_path, proposal_set)
                selected_ids = decision_selected_proposal_ids(loaded_decision)
            else:
                gate_record["verifier_policy_guard"] = {
                    "triggered": False,
                }
            loaded_decision["accepted_from_attempt"] = attempt
            loaded_decision["verifier_return_code"] = verifier_stage["return_code"]
            decision = loaded_decision
            write_json(decision_path, decision)
            gate_record["selected_proposal_id"] = decision.get("selected_proposal_id")
            gate_record["selected_proposal_ids"] = selected_ids
            gate_record["decision_status"] = decision.get("decision")
            gate_record["decision_summary"] = decision_summary(decision, proposal_set)
            write_decision_markdown(decision, proposal_set, decision_markdown_path)
            persist_gate()
            break
        except Exception as exc:
            verifier_error = exc
            persist_gate()
            if verifier_stage["return_code"] == 0:
                break
    if decision is None:
        gate_record["error"] = f"invalid_or_missing_verifier_decision: {verifier_error}"
        write_status_markdown(
            decision_markdown_path,
            "Verifier Decision",
            "Verifier stage did not produce a valid decision.json.",
            {
                "gate_id": gate_id,
                "error": gate_record["error"],
            },
        )
        return finish_gate((verifier_stage or {}).get("return_code") or 1)

    gate_record["selected_proposal_id"] = decision.get("selected_proposal_id")
    gate_record["selected_proposal_ids"] = decision_selected_proposal_ids(decision)
    gate_record["decision_status"] = decision.get("decision")
    gate_record["decision_summary"] = decision_summary(decision, proposal_set)

    selected_ids = gate_record["selected_proposal_ids"]
    if decision.get("decision") == "reject_all":
        state = load_json(state_path)
        state["latest_codex_session_id"] = verifier_stage["session_id"]
        state["latest_codex_session_dir"] = verifier_stage["session_dir"]
        write_json(state_path, state)
        return finish_gate(0)

    if not selected_ids:
        gate_record["error"] = "missing_selected_proposals"
        return finish_gate(1)
    if len(selected_ids) != 1:
        gate_record["error"] = f"expected_exactly_one_selected_proposal:{selected_ids}"
        return finish_gate(1)

    implementation_records = []
    failed_implementation_records = []
    selected_id = selected_ids[0]
    selected = selected_proposal(proposal_set, selected_id)
    if selected is None:
        gate_record["error"] = f"selected_proposal_missing:{selected_id}"
        return finish_gate(1)

    implementation_candidate_dir = candidate_dir
    selected_decision = decision_for_selected_proposal(decision, selected_id)
    selected_implement_values = codex_prompt_values(
        repo_root=repo_root,
        config_path=config_path,
        state_path=state_path,
        config=config,
        state=load_json(state_path),
        run_manifests=run_manifests,
        user_prompt=user_prompt,
        prompt_file=user_prompt_file,
        candidate_dir=implementation_candidate_dir,
        verifier=False,
        public_context=public_context,
    )
    implementation_values = {
        **selected_implement_values,
        **prompt_values_common,
        "proposal_set_json": json.dumps(proposal_set, ensure_ascii=False, indent=2),
        "decision_json": json.dumps(selected_decision, ensure_ascii=False, indent=2),
        "selected_proposal_id": selected_id,
        "selected_proposal_json": json.dumps(selected or {}, ensure_ascii=False, indent=2),
    }
    implement_prompt = render_context_prompt(implement_context_template, implementation_values)
    rendered_implement_prompt.write_text(implement_prompt, encoding="utf-8")

    implementation_stage = None
    for attempt in range(1, args.codex_stage_attempts + 1):
        implementation_stage = run_codex_prompt(
            repo_root=repo_root,
            sessions_dir=sessions_dir,
            role=f"proposer_implement_{selected_id.lower()}_a{attempt:02d}",
            prompt=implement_prompt,
            candidate_dir=implementation_candidate_dir,
            model=codex_model_from_args(args, config),
            sandbox=args.codex_sandbox or config.get("codex_sandbox", "workspace-write"),
            resume_thread_id=proposal_stage["thread_id"],
        )
        implementation_stage["attempt"] = attempt
        implementation_stage["selected_proposal_id"] = selected_id
        gate_record["proposer_implement_attempts"].append(implementation_stage)
        gate_record["proposer_implement"] = implementation_stage
        if implementation_stage["return_code"] == 0:
            break
        if implementation_stage["changed_candidate"]:
            break

    if implementation_stage["return_code"] != 0:
        failed_record = {
            "selected_proposal_id": selected_id,
            "candidate_dir": display_path(implementation_candidate_dir, repo_root),
            "candidate_entry": display_path(implementation_candidate_dir / "evaluation.py", repo_root),
            "label": f"round_{round_index:03d}_{selected_id.lower()}",
            "implement_prompt": display_path(rendered_implement_prompt, repo_root),
            "implementation": implementation_stage,
            "error": f"proposer_implement_failed:{selected_id}",
        }
        failed_implementation_records.append(failed_record)
        gate_record["failed_portfolio_candidates"] = failed_implementation_records
        gate_record["error"] = "proposer_implement_failed"
        persist_gate()
        return finish_gate(implementation_stage.get("return_code") or 1)

    change_manifest_validation = validate_candidate_change_manifest(
        implementation_candidate_dir,
        selected_id,
    )
    change_manifest_validation["path"] = display_path(
        implementation_candidate_dir / "change_manifest.json",
        repo_root,
    )
    record = {
        "selected_proposal_id": selected_id,
        "candidate_dir": display_path(implementation_candidate_dir, repo_root),
        "candidate_entry": display_path(implementation_candidate_dir / "evaluation.py", repo_root),
        "label": f"round_{round_index:03d}_{selected_id.lower()}",
        "implement_prompt": display_path(rendered_implement_prompt, repo_root),
        "implementation": implementation_stage,
        "change_manifest": change_manifest_validation,
    }
    implementation_records.append(record)
    gate_record["portfolio_candidates"] = implementation_records
    gate_record["change_manifest"] = change_manifest_validation
    persist_gate()
    if not change_manifest_validation["valid"]:
        record["error"] = f"invalid_or_missing_change_manifest:{selected_id}"
        failed_implementation_records.append(record)
        gate_record["portfolio_candidates"] = []
        gate_record["failed_portfolio_candidates"] = failed_implementation_records
        gate_record["change_manifest"] = None
        gate_record["error"] = record["error"]
        persist_gate()
        return finish_gate(1)

    if not implementation_records:
        gate_record["error"] = "all_proposer_implementations_failed"
        if failed_implementation_records:
            last_stage = (failed_implementation_records[-1].get("implementation") or {})
            return finish_gate(last_stage.get("return_code") or 1)
        return finish_gate(1)

    state = load_json(state_path)
    last_implementation = implementation_records[-1]["implementation"]
    state["latest_codex_session_id"] = last_implementation["session_id"]
    state["latest_codex_session_dir"] = last_implementation["session_dir"]
    write_json(state_path, state)
    return finish_gate(0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate, wake Codex, and evaluate again.")
    parser.add_argument("--config", default="workspace/config.json", help="Workspace config JSON path.")
    parser.add_argument("--state", default="workspace/state.json", help="Workspace state JSON path.")
    parser.add_argument("--rounds", type=int, default=1, help="Number of Codex optimization rounds to run.")
    parser.add_argument("--dataset-path", default=None, help="Override dataset path for all evaluation runs.")
    parser.add_argument("--model", default=None, help="Override inference model for evaluation runs.")
    parser.add_argument("--k", type=int, default=None, help="Override pass@k for evaluation runs.")
    parser.add_argument("--workers", type=int, default=None, help="Override concurrent API worker count for evaluation runs.")
    parser.add_argument("--dense-workers", type=int, default=None, help="Override concurrent local BGE-M3 rerank worker count for evaluation runs.")
    parser.add_argument("--dense-torch-threads", type=int, default=None, help="Override torch intra-op threads for local BGE-M3 rerank.")
    parser.add_argument("--limit", type=int, default=None, help="Limit each evaluation run to the first N records.")
    parser.add_argument(
        "--reuse-before-run-id",
        default=None,
        help=(
            "Reuse an existing completed run as the before evaluation. Accepts a run id, latest, or best. "
            "When unset, every round reuses the current accepted best run as the before-eval baseline."
        ),
    )
    parser.add_argument("--prompt-file", default=None, help="Override Codex optimization prompt txt.")
    parser.add_argument(
        "--context-prompt-file",
        default=None,
        help="Prompt template for non-verified Codex context; in verified mode, overrides all role contexts.",
    )
    parser.add_argument(
        "--proposer-context-file",
        default=None,
        help="Prompt template for verified-mode proposer context.",
    )
    parser.add_argument(
        "--verifier-context-file",
        default=None,
        help="Prompt template for verified-mode verifier context.",
    )
    parser.add_argument(
        "--implement-context-file",
        default=None,
        help="Prompt template for verified-mode resumed implementation context.",
    )
    parser.add_argument("--phase-prompt-file", default=None, help="Prompt template used to combine context and phase prompt.")
    parser.add_argument("--codex-model", default=None, help="Override model for the awakened Codex agent.")
    parser.add_argument(
        "--codex-sandbox",
        default=None,
        choices=["read-only", "workspace-write", "danger-full-access"],
        help="Override sandbox for the awakened Codex agent.",
    )
    parser.add_argument("--use-verifier", action="store_true", help="Use proposer -> verifier -> resumed proposer flow.")
    parser.add_argument("--proposal-count", type=int, default=5, help="Maximum proposal count for proposer phase.")
    parser.add_argument(
        "--portfolio-size",
        type=int,
        default=1,
        help="Compatibility option. Verified mode now selects exactly one proposal and resumes the proposer thread.",
    )
    parser.add_argument("--codex-stage-attempts", type=int, default=2, help="Attempts per Codex stage in verified mode.")
    parser.add_argument("--verifier-model", default=None, help="Override model for verifier Codex agent.")
    parser.add_argument(
        "--verifier-sandbox",
        default="workspace-write",
        choices=["read-only", "workspace-write", "danger-full-access"],
        help="Sandbox for verifier. workspace-write is needed if verifier writes decision.json.",
    )
    parser.add_argument(
        "--propose-prompt-file",
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--verify-prompt-file",
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--implement-prompt-file",
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--official-eval", default="official_eval.py", help="Path to official_eval.py.")
    parser.add_argument("--user-id", type=int, default=0, help="Official evaluator user id.")
    parser.add_argument("--add-to-leaderboard", action="store_true", help="Submit official eval result to leaderboard.")
    parser.add_argument(
        "--continue-on-failure",
        action="store_true",
        help="Continue to the next round after a failed step when possible.",
    )
    parser.add_argument(
        "--skip-attribution",
        action="store_true",
        help="Skip Codex attribution analysis after rejected candidate runs.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print planned commands without creating a loop.")
    parser.add_argument(
        "--backfill-change-evaluations",
        action="store_true",
        help="Backfill run analysis/change_evaluation artifacts from existing loop manifests and private summaries.",
    )
    parser.add_argument(
        "--overwrite-change-evaluations",
        action="store_true",
        help="Overwrite existing analysis/change_evaluation artifacts during backfill.",
    )
    parser.add_argument(
        "--backfill-run-id",
        action="append",
        default=None,
        help="Limit --backfill-change-evaluations to a specific candidate run id. Can be repeated.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.rounds < 1:
        raise ValueError("--rounds must be >= 1")
    if args.proposal_count < 1:
        raise ValueError("--proposal-count must be >= 1")
    if args.portfolio_size < 1:
        raise ValueError("--portfolio-size must be >= 1")
    if args.codex_stage_attempts < 1:
        raise ValueError("--codex-stage-attempts must be >= 1")
    if args.workers is not None and args.workers < 1:
        raise ValueError("--workers must be >= 1")
    if args.dense_workers is not None and args.dense_workers < 1:
        raise ValueError("--dense-workers must be >= 1")
    if args.dense_torch_threads is not None and args.dense_torch_threads < 1:
        raise ValueError("--dense-torch-threads must be >= 1")

    repo_root = Path(__file__).resolve().parents[2]
    config_path = resolve_repo_path(repo_root, args.config)
    state_path = resolve_repo_path(repo_root, args.state)
    config = load_json(config_path)
    state = load_json(state_path)
    runs_dir = resolve_repo_path(repo_root, config["runs_dir"])
    loop_root_dir = resolve_repo_path(repo_root, config.get("loops_dir", "private_workspace/loops"))
    generalization_policy = validation_gate_policy(config)

    if args.backfill_change_evaluations:
        result = backfill_change_evaluations(
            repo_root=repo_root,
            config=config,
            run_ids=set(args.backfill_run_id or []) or None,
            overwrite=args.overwrite_change_evaluations,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 1 if result["failed"] else 0

    loop_number, loop_id = next_loop_id(state, loop_root_dir)
    loop_dir = loop_root_dir / loop_id
    loop_logs = loop_dir / "logs"
    manifest_path = loop_dir / "manifest.json"
    verified_context_files = verified_context_prompt_files(args, config)
    initial_baseline_run_id = resolve_round_baseline_run_id(state, args.reuse_before_run_id)
    initial_baseline_validation = None
    if initial_baseline_run_id:
        initial_baseline_validation = validate_reusable_before_run(
            repo_root=repo_root,
            args=args,
            config=config,
            runs_dir=runs_dir,
            run_id=initial_baseline_run_id,
        )
        if initial_baseline_validation["errors"] and args.reuse_before_run_id:
            errors = ", ".join(initial_baseline_validation["errors"])
            raise ValueError(f"Cannot reuse {initial_baseline_run_id} as before evaluation: {errors}")

    dry_run_plan = {
        "loop_id": loop_id,
        "loop_dir": display_path(loop_dir, repo_root),
        "rounds": args.rounds,
        "round_baseline": {
            "policy": (
                "Each round copies workspace/best into an isolated candidate. "
                "The before-eval baseline is the current accepted best run unless --reuse-before-run-id is provided."
            ),
            "candidate_source": "workspace/best",
            "requested_reuse_before_run_id": args.reuse_before_run_id,
            "initial_resolved_baseline_run_id": initial_baseline_run_id,
            "initial_baseline_validation": initial_baseline_validation,
        },
        "reuse_before_run_id": args.reuse_before_run_id,
        "resolved_reuse_before_run_id": initial_baseline_run_id,
        "reuse_before_validation": initial_baseline_validation,
        "round_1_before_eval_command": None
        if initial_baseline_run_id
        else build_run_once_command(repo_root, args, args.config, args.state),
        "wake_codex_command_template": build_wake_codex_command(
            repo_root,
            args,
            args.config,
            args.state,
            Path("<round_candidate_dir>"),
        ),
        "after_eval_command": build_run_once_command(
            repo_root,
            args,
            args.config,
            args.state,
            Path("<round_candidate_dir>"),
        ),
        "eval_once_command_template": build_eval_once_command(repo_root, args, args.state, "<run_id>"),
        "use_verifier": args.use_verifier,
        "generalization_gate": generalization_policy,
        "attribution": {
            "enabled": attribution_enabled(args, config),
            "context_file": config.get("codex_attribution_context_file", "workspace/prompts/attribution_context.txt"),
            "history_limit": config.get("attribution_history_limit", config.get("change_history_limit", 8)),
        },
        "verified_flow": {
            "proposal_count": args.proposal_count,
            "requested_portfolio_size": args.portfolio_size,
            "effective_portfolio_size": effective_verified_portfolio_size(args),
            "implementation_thread": "resume_proposer_thread",
            "codex_stage_attempts": args.codex_stage_attempts,
            "context_prompt_file_override": args.context_prompt_file,
            "proposer_context_file": verified_context_files["proposer"],
            "verifier_context_file": verified_context_files["verifier"],
            "implement_context_file": verified_context_files["implement"],
        }
        if args.use_verifier
        else None,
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
            "workers": args.workers if args.workers is not None else config.get("workers", 8),
            "dense_workers": args.dense_workers if args.dense_workers is not None else config.get("dense_workers", 4),
            "dense_torch_threads": (
                args.dense_torch_threads
                if args.dense_torch_threads is not None
                else config.get("dense_torch_threads", 8)
            ),
            "limit": args.limit,
            "reuse_before_run_id": args.reuse_before_run_id,
            "resolved_reuse_before_run_id": initial_baseline_run_id,
            "round_baseline": {
                "policy": "resolve current accepted best at the start of every round unless --reuse-before-run-id is set",
                "candidate_source": "workspace/best is the accepted best code; round candidates are isolated copies.",
                "reuse_before_policy": (
                    "resolve --reuse-before-run-id at the start of every round"
                    if args.reuse_before_run_id
                    else "resolve accepted_best_run_id at the start of every round"
                ),
                "promotion_policy": (
                    (
                        "promote when official training SEED improves by the configured margin; "
                        "run full private validation every round as monitor-only generalization evidence"
                    )
                    if generalization_policy["enabled"]
                    and generalization_policy.get("acceptance_mode") == "train_metric"
                    else (
                        "promote only when validation generalization gate accepts the candidate"
                        if generalization_policy["enabled"]
                        else "promote only when official seed/acc beats best_run_id"
                    )
                ),
            },
            "generalization_gate": generalization_policy,
            "prompt_file": args.prompt_file or config.get("codex_prompt_file"),
            "context_prompt_file": args.context_prompt_file
            if args.use_verifier
            else args.context_prompt_file or config.get("codex_context_file"),
            "context_prompt_file_override": args.context_prompt_file if args.use_verifier else None,
            "phase_prompt_file": None
            if args.use_verifier
            else args.phase_prompt_file or config.get("codex_phase_prompt_file"),
            "codex_model": args.codex_model or config.get("codex_model"),
            "codex_sandbox": args.codex_sandbox or config.get("codex_sandbox"),
            "use_verifier": args.use_verifier,
            "proposal_count": args.proposal_count if args.use_verifier else None,
            "requested_portfolio_size": args.portfolio_size if args.use_verifier else None,
            "effective_portfolio_size": effective_verified_portfolio_size(args) if args.use_verifier else None,
            "implementation_thread": "resume_proposer_thread" if args.use_verifier else None,
            "codex_stage_attempts": args.codex_stage_attempts if args.use_verifier else None,
            "verifier_model": args.verifier_model if args.use_verifier else None,
            "verifier_sandbox": args.verifier_sandbox if args.use_verifier else None,
            "proposer_context_file": verified_context_files["proposer"] if args.use_verifier else None,
            "verifier_context_file": verified_context_files["verifier"] if args.use_verifier else None,
            "implement_context_file": verified_context_files["implement"] if args.use_verifier else None,
            "attribution_enabled": attribution_enabled(args, config),
            "attribution_context_file": config.get("codex_attribution_context_file", "workspace/prompts/attribution_context.txt"),
            "attribution_history_limit": config.get("attribution_history_limit", config.get("change_history_limit", 8)),
            "official_eval": args.official_eval,
            "user_id": args.user_id,
            "add_to_leaderboard": args.add_to_leaderboard,
        },
        "rounds": [],
        "return_code": None,
    }
    write_json(manifest_path, manifest)

    state["latest_loop_id"] = loop_id
    state["latest_loop_dir"] = display_path(loop_dir, repo_root)
    state["next_loop_number"] = loop_number + 1
    write_json(state_path, state)

    final_return_code = 0
    stop_requested = False

    for round_index in range(1, args.rounds + 1):
        round_record = {
            "round": round_index,
            "started_at": utc_now(),
            "finished_at": None,
            "status": "running",
            "before": None,
            "candidate": None,
            "codex": None,
            "proposal_gate": None,
            "after": None,
            "generalization_baseline": None,
            "generalization_gate": None,
            "change_evaluation": None,
            "attribution": None,
        }
        manifest["rounds"].append(round_record)
        write_json(manifest_path, manifest)

        state_for_round = load_json(state_path)
        round_baseline_run_id = resolve_round_baseline_run_id(state_for_round, args.reuse_before_run_id)

        if round_baseline_run_id:
            before, before_summary = reuse_before_evaluation(
                repo_root=repo_root,
                args=args,
                config=config,
                state_path=state_path,
                runs_dir=runs_dir,
                run_id=round_baseline_run_id,
                reason="explicit_reuse_before_run_id_each_round"
                if args.reuse_before_run_id
                else "accepted_best_baseline_each_round",
                promote_improvements=not generalization_policy["enabled"],
            )
        else:
            before, before_summary = evaluate_candidate_code(
                repo_root=repo_root,
                args=args,
                config=config,
                state_path_arg=args.state,
                state_path=state_path,
                runs_dir=runs_dir,
                loop_logs=loop_logs,
                label=f"round_{round_index:03d}_before",
                promote_improvements=not generalization_policy["enabled"],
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

        baseline_evidence_run_id = before_summary["run_id"] if before_summary else before.get("run_id")
        round_record["baseline_run_id"] = baseline_evidence_run_id
        if not baseline_evidence_run_id:
            final_return_code = final_return_code or 1
            round_record["status"] = "failed_missing_baseline_run"
            if not args.continue_on_failure:
                stop_requested = True
                round_record["finished_at"] = utc_now()
                write_json(manifest_path, manifest)
                break

        if generalization_policy["enabled"] and generalization_policy.get("acceptance_mode") != "train_metric":
            baseline = ensure_best_validation_baseline(
                repo_root=repo_root,
                args=args,
                config=config,
                state_path=state_path,
                runs_dir=runs_dir,
                loop_logs=loop_logs,
                policy=generalization_policy,
            )
            round_record["generalization_baseline"] = public_validation_baseline_result(baseline)
            write_json(manifest_path, manifest)
            if baseline.get("status") == "failed":
                final_return_code = final_return_code or 1
                round_record["status"] = "failed_generalization_baseline"
                if not args.continue_on_failure:
                    stop_requested = True
                    round_record["finished_at"] = utc_now()
                    write_json(manifest_path, manifest)
                    break
        elif generalization_policy["enabled"]:
            round_record["generalization_baseline"] = {
                "status": "deferred_until_candidate_train_precheck",
                "reused": None,
                "reason": "train_metric_mode_runs_private_validation_only_after_training_precheck_passes",
            }
            write_json(manifest_path, manifest)

        state_before_candidate = load_json(state_path)
        candidate_info = prepare_round_candidate(
            repo_root=repo_root,
            config=config,
            loop_dir=loop_dir,
            round_index=round_index,
            base_run_id=(
                state_before_candidate.get("accepted_best_run_id")
                or state_before_candidate.get("best_run_id")
            ),
        )
        candidate_dir = candidate_info["candidate_dir"]
        round_record["candidate"] = candidate_info["record"]
        write_json(manifest_path, manifest)

        if args.use_verifier:
            proposal_gate, codex_return_code = run_verified_codex_flow(
                repo_root=repo_root,
                args=args,
                config=config,
                config_path=config_path,
                state_path=state_path,
                candidate_dir=candidate_dir,
                loop_dir=loop_dir,
                round_index=round_index,
            )
            round_record["proposal_gate"] = proposal_gate
            round_record["codex"] = {
                "mode": "verified",
                "return_code": codex_return_code,
                "selected_proposal_id": proposal_gate.get("selected_proposal_id"),
                "selected_proposal_ids": proposal_gate.get("selected_proposal_ids") or [],
                "decision_status": proposal_gate.get("decision_status"),
                "error": proposal_gate.get("error"),
            }
        else:
            codex_command = build_wake_codex_command(
                repo_root,
                args,
                args.config,
                args.state,
                candidate_dir,
            )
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
                    pre_candidate_hash = session_manifest.get("pre_candidate_hash") or session_manifest.get("pre_current_hash")
                    post_candidate_hash = session_manifest.get("post_candidate_hash") or session_manifest.get("post_current_hash")
                    codex_manifest = {
                        "manifest": display_path(codex_manifest_path, repo_root),
                        "status": session_manifest.get("status"),
                        "return_code": session_manifest.get("return_code"),
                        "pre_candidate_hash": pre_candidate_hash,
                        "post_candidate_hash": post_candidate_hash,
                        "changed_candidate": pre_candidate_hash != post_candidate_hash,
                        "last_message": (session_manifest.get("logs") or {}).get("last_message"),
                    }
            round_record["codex"] = {
                **codex_step,
                "session_id": codex_session_id,
                "session_dir": codex_session_dir,
                "session_manifest": codex_manifest,
            }
            codex_return_code = codex_step["return_code"]
        write_json(manifest_path, manifest)

        if codex_return_code != 0:
            final_return_code = codex_return_code
            round_record["status"] = "failed_codex"
            if not args.continue_on_failure:
                stop_requested = True
                round_record["finished_at"] = utc_now()
                write_json(manifest_path, manifest)
                break

        if args.use_verifier and (round_record.get("codex") or {}).get("decision_status") == "reject_all":
            round_record["status"] = "completed_all_proposals_rejected"
            round_record["after"] = {
                "skipped": True,
                "reason": "verifier_reject_all",
            }
            round_record["finished_at"] = utc_now()
            write_json(manifest_path, manifest)
            continue

        if args.use_verifier:
            portfolio_candidates = (round_record.get("proposal_gate") or {}).get("portfolio_candidates") or []
            if not portfolio_candidates:
                portfolio_candidates = [
                    {
                        "selected_proposal_id": (round_record.get("codex") or {}).get("selected_proposal_id"),
                        "candidate_dir": display_path(candidate_dir, repo_root),
                        "candidate_entry": display_path(candidate_dir / "evaluation.py", repo_root),
                        "label": f"round_{round_index:03d}_candidate",
                    }
                ]
            portfolio_results = evaluate_candidate_portfolio_parallel(
                repo_root=repo_root,
                args=args,
                config=config,
                main_state_path_arg=args.state,
                main_state_path=state_path,
                runs_dir=runs_dir,
                loop_dir=loop_dir,
                loop_logs=loop_logs,
                candidates=portfolio_candidates,
                max_workers=effective_verified_portfolio_size(args),
            )
            round_record["portfolio_evaluations"] = portfolio_results
            completed_results = [
                item
                for item in portfolio_results
                if item.get("summary")
                and ((item.get("after") or {}).get("run_once") or {}).get("return_code") == 0
                and (
                    (item.get("after") or {}).get("eval_once") is None
                    or ((item.get("after") or {}).get("eval_once") or {}).get("return_code") == 0
                )
            ]
            completed_results.sort(
                key=lambda item: (
                    to_float((item.get("summary") or {}).get("seed")) or float("-inf"),
                    to_float((item.get("summary") or {}).get("acc")) or float("-inf"),
                    -run_id_number((item.get("summary") or {}).get("run_id")),
                ),
                reverse=True,
            )
            best_portfolio_result = completed_results[0] if completed_results else (portfolio_results[0] if portfolio_results else {})
            round_record["after"] = (best_portfolio_result.get("after") or None)
            after_summary = best_portfolio_result.get("summary")

            if not completed_results:
                final_return_code = final_return_code or 1
                round_record["status"] = "failed_after_eval"
                if not args.continue_on_failure:
                    stop_requested = True
            elif generalization_policy["enabled"]:
                accepted_any = False
                failed_gate = False
                promoted_result = None
                for item in completed_results:
                    candidate_summary = item.get("summary")
                    candidate_path = resolve_repo_path(repo_root, item["candidate_dir"])
                    gate = run_generalization_gate(
                        repo_root=repo_root,
                        args=args,
                        config=config,
                        state_path=state_path,
                        runs_dir=runs_dir,
                        loop_logs=loop_logs,
                        candidate_dir=candidate_path,
                        candidate_train_summary=candidate_summary,
                        policy=generalization_policy,
                        label=f"{item.get('label') or candidate_summary['run_id']}_candidate",
                    )
                    try:
                        change_eval = write_candidate_change_evaluation(
                            repo_root=repo_root,
                            config=config,
                            runs_dir=runs_dir,
                            candidate_run_id=candidate_summary["run_id"],
                            candidate_dir=candidate_path,
                            gate=gate,
                            proposal_gate=round_record.get("proposal_gate"),
                        )
                    except Exception as exc:
                        change_eval = {
                            "status": "failed",
                            "error": str(exc),
                        }
                    item["change_evaluation"] = change_eval
                    item["generalization_gate"] = public_generalization_gate(gate)
                    if item is best_portfolio_result:
                        round_record["change_evaluation"] = change_eval
                        round_record["generalization_gate"] = item["generalization_gate"]
                    if gate["status"] == "failed":
                        failed_gate = True
                    if gate["accepted"]:
                        accepted_any = True
                        promoted_result = item

                if accepted_any:
                    if promoted_result is not None:
                        round_record["after"] = promoted_result.get("after")
                        round_record["change_evaluation"] = promoted_result.get("change_evaluation")
                        round_record["generalization_gate"] = promoted_result.get("generalization_gate")
                    round_record["status"] = "completed_candidate_promoted"
                elif failed_gate:
                    final_return_code = final_return_code or 1
                    round_record["status"] = "failed_generalization_gate"
                    if not args.continue_on_failure:
                        stop_requested = True
                else:
                    round_record["status"] = "completed_candidate_rejected"
            else:
                round_record["status"] = "completed"
        else:
            after, after_summary = evaluate_candidate_code(
                repo_root=repo_root,
                args=args,
                config=config,
                state_path_arg=args.state,
                state_path=state_path,
                runs_dir=runs_dir,
                loop_logs=loop_logs,
                label=f"round_{round_index:03d}_after",
                candidate_dir=candidate_dir,
                promote_improvements=not generalization_policy["enabled"],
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
                if generalization_policy["enabled"]:
                    if not after_summary:
                        final_return_code = final_return_code or 1
                        round_record["status"] = "failed_missing_after_summary"
                        if not args.continue_on_failure:
                            stop_requested = True
                    else:
                        gate = run_generalization_gate(
                            repo_root=repo_root,
                            args=args,
                            config=config,
                            state_path=state_path,
                            runs_dir=runs_dir,
                            loop_logs=loop_logs,
                            candidate_dir=candidate_dir,
                            candidate_train_summary=after_summary,
                            policy=generalization_policy,
                            label=f"round_{round_index:03d}_candidate",
                        )
                        try:
                            round_record["change_evaluation"] = write_candidate_change_evaluation(
                                repo_root=repo_root,
                                config=config,
                                runs_dir=runs_dir,
                                candidate_run_id=after_summary["run_id"],
                                candidate_dir=candidate_dir,
                                gate=gate,
                                proposal_gate=round_record.get("proposal_gate"),
                            )
                        except Exception as exc:
                            round_record["change_evaluation"] = {
                                "status": "failed",
                                "error": str(exc),
                            }
                        round_record["generalization_gate"] = public_generalization_gate(gate)
                        if gate["status"] == "failed":
                            final_return_code = final_return_code or 1
                            round_record["status"] = "failed_generalization_gate"
                            if not args.continue_on_failure:
                                stop_requested = True
                        elif gate["accepted"]:
                            round_record["status"] = "completed_candidate_promoted"
                        else:
                            round_record["status"] = "completed_candidate_rejected"
                else:
                    round_record["status"] = "completed"
        if round_record.get("status") == "completed_candidate_rejected":
            round_record["attribution"] = maybe_run_rejection_attribution(
                repo_root=repo_root,
                args=args,
                config=config,
                state_path=state_path,
                loop_dir=loop_dir,
                round_index=round_index,
                round_record=round_record,
                candidate_dir=candidate_dir,
            )
            write_json(manifest_path, manifest)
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
