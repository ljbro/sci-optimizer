#!/usr/bin/env python3
"""Validate and record proposer improvement candidates."""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path


SCHEMA_VERSION = "proposal_set.v1"
RISK_VALUES = {"low", "medium", "high"}
PROPOSAL_ID_PATTERN = re.compile(r"^P\d{3}$")
REQUIRED_EXPECTED_IMPACT_FIELDS = {
    "mechanism_family",
    "intervention_layer",
}
COOLDOWN_OVERRIDE_FIELDS = {
    "new_correctness_source",
    "why_recent_failure_is_avoided",
    "why_not_surface_variant",
}
SURFACE_LAYERS = {
    "answer_surface",
    "answer_postprocess",
    "postprocess",
    "postprocessing",
    "finalizer",
    "format",
    "formatting",
    "surface",
}
SURFACE_MARKERS = (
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
REQUIRED_FIELDS = {
    "id",
    "title",
    "hypothesis",
    "evidence",
    "target_files",
    "change_plan",
    "expected_impact",
    "risk",
    "cost",
    "validation_plan",
}
FORBIDDEN_EVIDENCE_PATH_MARKERS = (
    "workspace/datasets/validation",
    "workspace/datasets/test",
    "private_workspace/datasets/validation",
    "private_workspace/datasets/test",
    "workspace/private_eval/",
    "workspace/private_eval/validation_runs/",
    "workspace/private_eval/validation_summaries/",
    "private_workspace/private_eval/",
    "private_workspace/private_eval/validation_runs/",
    "private_workspace/private_eval/validation_summaries/",
    "workspace/codex_sessions/",
    "private_workspace/codex_sessions/",
    "/workspace/private_eval/",
    "/private_workspace/private_eval/",
    "/validation_runs/",
    "/validation_summaries/",
    "/codex_sessions/",
    "verify_prompt.txt",
    "/tmp/",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_json_list(args: argparse.Namespace) -> list[dict]:
    if args.json is None and args.json_file is None:
        raise ValueError("Expected --json or --json-file.")
    if args.json is not None and args.json_file is not None:
        raise ValueError("Use only one of --json or --json-file.")

    if args.json_file is not None:
        text = Path(args.json_file).read_text(encoding="utf-8")
    else:
        text = args.json
    data = json.loads(text)
    if not isinstance(data, list):
        raise ValueError("Proposal payload must be a JSON list.")
    return data


def load_json_object(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def validate_string_list(value: object, field: str, proposal_id: str) -> list[str]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{proposal_id}.{field} must be a non-empty list.")
    result = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{proposal_id}.{field} items must be non-empty strings.")
        result.append(item.strip())
    return result


def normalize_label(value: object) -> str:
    text = str(value or "").strip().lower()
    return re.sub(r"[^a-z0-9]+", "_", text).strip("_")


def required_text_field(container: dict, key: str, proposal_id: str) -> str:
    value = container.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{proposal_id}.expected_impact.{key} must be a non-empty string.")
    return value.strip()


def is_surface_proposal(proposal: dict) -> bool:
    impact = proposal.get("expected_impact") or {}
    layer = normalize_label(proposal.get("intervention_layer") or impact.get("intervention_layer"))
    family = normalize_label(proposal.get("mechanism_family") or impact.get("mechanism_family"))
    title = normalize_label(proposal.get("title"))
    if layer in SURFACE_LAYERS:
        return True
    combined = " ".join([layer, family, title])
    return any(marker in combined for marker in SURFACE_MARKERS)


def mechanism_group_for(proposal: dict) -> str:
    impact = proposal.get("expected_impact") or {}
    layer = normalize_label(proposal.get("intervention_layer") or impact.get("intervention_layer"))
    family = normalize_label(proposal.get("mechanism_family") or impact.get("mechanism_family"))
    title = normalize_label(proposal.get("title"))
    combined = " ".join([layer, family, title])
    if is_surface_proposal(proposal):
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
    if layer:
        return layer
    return family or "other"


def correctness_source_type(proposal: dict) -> str:
    impact = proposal.get("expected_impact") or {}
    return normalize_label(
        impact.get("correctness_source_type")
        or impact.get("new_correctness_source_type")
        or proposal.get("correctness_source_type")
    )


def has_independent_correctness_source(proposal: dict) -> bool:
    impact = proposal.get("expected_impact") or {}
    source = str(impact.get("new_correctness_source") or "").strip()
    source_type = correctness_source_type(proposal)
    if not source:
        return False
    if source_type in WEAK_CORRECTNESS_SOURCE_TYPES:
        return False
    return source_type in INDEPENDENT_CORRECTNESS_SOURCE_TYPES


def add_taxonomy_metadata(proposal: dict) -> dict:
    impact = proposal.get("expected_impact") or {}
    family = normalize_label(impact.get("mechanism_family"))
    layer = normalize_label(impact.get("intervention_layer"))
    enriched = dict(proposal)
    enriched["mechanism_family"] = family or "unknown"
    enriched["intervention_layer"] = layer or "other"
    enriched["mechanism_group"] = mechanism_group_for(enriched)
    enriched["is_answer_surface"] = is_surface_proposal(enriched)
    source_type = correctness_source_type(enriched)
    if source_type:
        enriched["correctness_source_type"] = source_type
    return enriched


def candidate_prefixes(candidate_dir: str | None) -> list[str]:
    prefixes = ["workspace/best/"]
    if candidate_dir:
        raw = candidate_dir.strip().rstrip("/")
        if raw:
            prefixes.append(raw + "/")
            path = Path(raw)
            if path.is_absolute():
                try:
                    prefixes.append(str(path.resolve().relative_to(Path.cwd().resolve())).rstrip("/") + "/")
                except ValueError:
                    pass
            else:
                prefixes.append(str((Path.cwd() / path).resolve()).rstrip("/") + "/")
    return sorted(set(prefixes))


def validate_target_files(value: object, proposal_id: str, allowed_prefixes: list[str]) -> list[str]:
    paths = validate_string_list(value, "target_files", proposal_id)
    for path in paths:
        if path == "api_key.json" or "api_key" in path.lower():
            raise ValueError(f"{proposal_id}.target_files must not reference API keys.")
        if not any(path.startswith(prefix) for prefix in allowed_prefixes):
            raise ValueError(
                f"{proposal_id}.target_files must stay under one of {allowed_prefixes}: {path}"
            )
    return paths


def normalize_path_marker(path: str) -> str:
    return path.strip().replace("\\", "/").lower()


def is_allowed_train_dataset_path(path: str) -> bool:
    normalized = normalize_path_marker(path)
    return (
        normalized == "workspace/datasets/train.json"
        or normalized.startswith("workspace/datasets/train")
        or normalized.endswith("/workspace/datasets/train.json")
    )


def is_allowed_workspace_runs_path(path: str) -> bool:
    normalized = normalize_path_marker(path)
    return normalized.startswith("workspace/runs/") or "/workspace/runs/" in normalized


def is_allowed_workspace_config_or_state_path(path: str) -> bool:
    normalized = normalize_path_marker(path)
    return normalized in {"workspace/config.json", "workspace/state.json"} or normalized.endswith(
        ("/workspace/config.json", "/workspace/state.json")
    )


def is_allowed_public_context_path(path: str) -> bool:
    normalized = normalize_path_marker(path)
    return normalized.startswith("workspace/public_context/") or "/workspace/public_context/" in normalized


def reject_forbidden_evidence_path(path: str, proposal_id: str, index: int) -> None:
    normalized = normalize_path_marker(path)
    if "api_key" in normalized:
        raise ValueError(f"{proposal_id}.evidence[{index}] must not reference API keys.")
    if any(marker in normalized for marker in FORBIDDEN_EVIDENCE_PATH_MARKERS):
        raise ValueError(
            f"{proposal_id}.evidence[{index}] must not reference validation/test/private raw artifacts: {path}"
        )
    if normalized.startswith("workspace/datasets/") and not is_allowed_train_dataset_path(path):
        raise ValueError(f"{proposal_id}.evidence[{index}] may only reference training datasets: {path}")


def validate_evidence(value: object, proposal_id: str, allowed_candidate_prefixes: list[str]) -> list[dict]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{proposal_id}.evidence must be a non-empty list.")
    cleaned = []
    for index, item in enumerate(value, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"{proposal_id}.evidence[{index}] must be an object.")
        observation = item.get("observation")
        if not isinstance(observation, str) or not observation.strip():
            raise ValueError(f"{proposal_id}.evidence[{index}].observation is required.")
        paths = item.get("paths", [])
        if paths:
            paths = validate_string_list(paths, f"evidence[{index}].paths", proposal_id)
            for path in paths:
                reject_forbidden_evidence_path(path, proposal_id, index)
                allowed = (
                    is_allowed_workspace_runs_path(path)
                    or is_allowed_train_dataset_path(path)
                    or is_allowed_public_context_path(path)
                    or any(path.startswith(prefix) for prefix in allowed_candidate_prefixes)
                    or is_allowed_workspace_config_or_state_path(path)
                )
                if not allowed:
                    raise ValueError(f"{proposal_id}.evidence[{index}] has unsupported path: {path}")
        cleaned.append(
            {
                "run_id": str(item.get("run_id", "")).strip() or None,
                "paths": paths,
                "observation": observation.strip(),
            }
        )
    return cleaned


def validate_proposal(item: object, allowed_candidate_prefixes: list[str]) -> dict:
    if not isinstance(item, dict):
        raise ValueError("Each proposal must be an object.")
    missing = sorted(REQUIRED_FIELDS - set(item))
    if missing:
        raise ValueError(f"Proposal missing fields: {missing}")

    proposal_id = item["id"]
    if not isinstance(proposal_id, str) or not PROPOSAL_ID_PATTERN.match(proposal_id):
        raise ValueError(f"Proposal id must match P001 style: {proposal_id!r}")

    title = item["title"]
    hypothesis = item["hypothesis"]
    if not isinstance(title, str) or not title.strip():
        raise ValueError(f"{proposal_id}.title is required.")
    if not isinstance(hypothesis, str) or not hypothesis.strip():
        raise ValueError(f"{proposal_id}.hypothesis is required.")

    risk = str(item["risk"]).strip().lower()
    cost = str(item["cost"]).strip().lower()
    if risk not in RISK_VALUES:
        raise ValueError(f"{proposal_id}.risk must be one of {sorted(RISK_VALUES)}.")
    if cost not in RISK_VALUES:
        raise ValueError(f"{proposal_id}.cost must be one of {sorted(RISK_VALUES)}.")

    expected_impact = item["expected_impact"]
    if not isinstance(expected_impact, dict) or not expected_impact:
        raise ValueError(f"{proposal_id}.expected_impact must be a non-empty object.")
    missing_impact = sorted(
        key for key in REQUIRED_EXPECTED_IMPACT_FIELDS if not str(expected_impact.get(key) or "").strip()
    )
    if missing_impact:
        raise ValueError(f"{proposal_id}.expected_impact missing required fields: {missing_impact}")
    cleaned_expected_impact = dict(expected_impact)
    cleaned_expected_impact["mechanism_family"] = required_text_field(
        expected_impact,
        "mechanism_family",
        proposal_id,
    )
    cleaned_expected_impact["intervention_layer"] = required_text_field(
        expected_impact,
        "intervention_layer",
        proposal_id,
    )

    cleaned = {
        "id": proposal_id,
        "title": title.strip(),
        "hypothesis": hypothesis.strip(),
        "evidence": validate_evidence(item["evidence"], proposal_id, allowed_candidate_prefixes),
        "target_files": validate_target_files(item["target_files"], proposal_id, allowed_candidate_prefixes),
        "change_plan": validate_string_list(item["change_plan"], "change_plan", proposal_id),
        "expected_impact": cleaned_expected_impact,
        "risk": risk,
        "cost": cost,
        "validation_plan": validate_string_list(item["validation_plan"], "validation_plan", proposal_id),
    }
    return add_taxonomy_metadata(cleaned)


def load_family_history(public_context_dir: str | None) -> dict:
    context_dir = Path(public_context_dir or "workspace/public_context/current")
    family_path = context_dir / "family_history.json"
    if not family_path.exists():
        return {}
    return load_json_object(family_path)


def cooldown_families(family_history: dict) -> set[str]:
    families = set()
    for item in family_history.get("families") or []:
        if not isinstance(item, dict) or not item.get("cooldown"):
            continue
        family = normalize_label(item.get("mechanism_family"))
        if family:
            families.add(family)
    return families


def cooldown_groups(family_history: dict) -> set[str]:
    groups = set()
    for item in family_history.get("mechanism_groups") or []:
        if not isinstance(item, dict) or not item.get("cooldown"):
            continue
        group = normalize_label(item.get("mechanism_group"))
        if group:
            groups.add(group)
    return groups


def validate_proposal_diversity(
    proposals: list[dict],
    *,
    max_proposals: int,
    family_history: dict,
) -> None:
    if max_proposals >= 3 and len(proposals) < 3:
        raise ValueError(
            "Proposal diversity policy requires at least 3 proposals when --max-proposals is at least 3."
        )
    layers = [normalize_label(proposal.get("intervention_layer")) for proposal in proposals]
    distinct_layers = sorted(set(layer for layer in layers if layer))
    if len(proposals) >= 2 and len(distinct_layers) < 2:
        raise ValueError(
            f"Proposal diversity policy requires at least 2 distinct intervention_layer values; got {distinct_layers}."
        )
    groups = [normalize_label(proposal.get("mechanism_group")) for proposal in proposals]
    distinct_groups = sorted(set(group for group in groups if group))
    if len(proposals) >= 3 and len(distinct_groups) < 2:
        raise ValueError(
            f"Proposal diversity policy requires at least 2 distinct mechanism_group values; got {distinct_groups}."
        )

    surface_ids = [proposal["id"] for proposal in proposals if proposal.get("is_answer_surface")]
    if len(surface_ids) > 1:
        raise ValueError(
            "Proposal diversity policy allows at most 1 answer-surface/finalizer/postprocess proposal; "
            f"got {surface_ids}."
        )
    for proposal in proposals:
        if not proposal.get("is_answer_surface"):
            continue
        if not has_independent_correctness_source(proposal):
            source_type = correctness_source_type(proposal) or "<missing>"
            raise ValueError(
                f"{proposal['id']} is answer-surface/finalizer/postprocess and must include "
                "expected_impact.new_correctness_source plus expected_impact.correctness_source_type "
                f"from {sorted(INDEPENDENT_CORRECTNESS_SOURCE_TYPES)}; got {source_type!r}."
            )

    cooled_families = cooldown_families(family_history)
    cooled_groups = cooldown_groups(family_history)
    cooled_proposals = []
    for proposal in proposals:
        impact = proposal.get("expected_impact") or {}
        family = normalize_label(proposal.get("mechanism_family") or impact.get("mechanism_family"))
        group = normalize_label(proposal.get("mechanism_group"))
        cooled = family in cooled_families or group in cooled_groups
        if not cooled:
            continue
        cooled_proposals.append(proposal["id"])
        missing = sorted(
            field
            for field in COOLDOWN_OVERRIDE_FIELDS
            if not isinstance(impact.get(field), str) or not impact.get(field).strip()
        )
        if missing:
            raise ValueError(
                f"{proposal['id']} targets cooled-down mechanism_family={family!r}/mechanism_group={group!r} "
                "and must include "
                f"expected_impact fields {sorted(COOLDOWN_OVERRIDE_FIELDS)}; missing {missing}."
            )
        if proposal.get("is_answer_surface") and not has_independent_correctness_source(proposal):
            raise ValueError(
                f"{proposal['id']} targets cooled-down answer-surface work without an independent correctness source."
            )
    if len(cooled_proposals) > 1:
        raise ValueError(
            "Proposal diversity policy allows at most 1 cooled-down mechanism-family proposal; "
            f"got {cooled_proposals}."
        )


def validate_proposals(
    data: list[dict],
    max_proposals: int,
    allowed_candidate_prefixes: list[str],
    family_history: dict | None = None,
) -> list[dict]:
    if not data:
        raise ValueError("Proposal list must not be empty.")
    if len(data) > max_proposals:
        raise ValueError(f"Too many proposals: {len(data)} > {max_proposals}.")
    proposals = [validate_proposal(item, allowed_candidate_prefixes) for item in data]
    ids = [proposal["id"] for proposal in proposals]
    duplicates = sorted({proposal_id for proposal_id in ids if ids.count(proposal_id) > 1})
    if duplicates:
        raise ValueError(f"Duplicate proposal ids: {duplicates}")
    validate_proposal_diversity(
        proposals,
        max_proposals=max_proposals,
        family_history=family_history or {},
    )
    return proposals


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate and write a proposal_set.v1 JSON file.")
    parser.add_argument("--proposal-set", required=True, help="Output proposal_set.json path.")
    parser.add_argument("--json", default=None, help="JSON list of proposal objects.")
    parser.add_argument("--json-file", default=None, help="Path to a JSON list of proposal objects.")
    parser.add_argument("--max-proposals", type=int, default=8, help="Maximum allowed proposal count.")
    parser.add_argument("--candidate-dir", default=None, help="Candidate code directory allowed in target_files.")
    parser.add_argument(
        "--public-context-dir",
        default="workspace/public_context/current",
        help="Public evidence pack directory containing family_history.json for diversity/cooldown checks.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    allowed_prefixes = candidate_prefixes(args.candidate_dir)
    proposals = validate_proposals(
        load_json_list(args),
        args.max_proposals,
        allowed_prefixes,
        family_history=load_family_history(args.public_context_dir),
    )
    output_path = Path(args.proposal_set)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": utc_now(),
        "proposals": proposals,
    }
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(str(output_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
