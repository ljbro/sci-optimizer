"""Strict semiconductor route arbitrator for formula-success conflicts."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any

from formula_evidence_solver import Activation as FormulaActivation
from formula_evidence_solver import retrieve_formula_evidence
from numeric_solver import safe_eval_expression
from physics_constants import numeric_namespace
from semiconductor_evidence_solver import retrieve_evidence


SYSTEM_PROMPT = """You arbitrate a semiconductor physics answer only when semiconductor evidence is clearly stronger.
Return exactly one JSON object and no markdown.

Rules:
1. Use only the problem statement, provided symbols, baseline answer, and supplied semiconductor evidence.
2. Select passage source_id values only from passage_evidence.
3. Select formula_id values only from formula_evidence.
4. Every formula, material convention, constant, and numeric operation in the replacement answer must be supported by selected evidence.
5. If semiconductor evidence does not clearly support a better answer than the baseline, set decision="keep_baseline", confidence="low", and leave final_answer empty.
6. For numeric replacement answers or any arithmetic result, provide a Python-safe arithmetic expression with no units in the expression, an expected_unit, a unit_check_status, and computed_value.
7. final_answer must contain concise <think>...</think> reasoning and one final LaTeX \\boxed{} answer.

JSON schema:
{
  "decision": "replace or keep_baseline",
  "confidence": "high, medium, or low",
  "target_quantity": "requested target",
  "selected_source_ids": ["src_1"],
  "selected_formula_ids": ["formula_000001"],
  "formula_slots": [
    {"name": "slot name", "formula": "formula used", "formula_id": "formula_000001", "source_id": "formula_src_1"}
  ],
  "constants_used": [
    {"name": "ascii_identifier", "value": "numeric value if used", "unit": "unit", "source_id": "src_1 or formula_src_1"}
  ],
  "givens": [
    {"name": "ascii_identifier", "value": 1.23, "unit": "converted unit", "source": "problem or evidence id"}
  ],
  "safe_expression": "Python-safe arithmetic expression when a numeric value is computed",
  "expected_unit": "unit of the result when numeric",
  "unit_check_status": "ok, warning, unclear, or fail",
  "computed_value": "numeric value if computed",
  "why_candidate_stronger": "specific evidence-backed reason",
  "final_answer": "answer string"
}
"""


LOW_CONFIDENCE = {"", "low", "none", "unknown", "unclear", "insufficient"}
BAD_UNIT_STATUSES = {"", "low", "fail", "failed", "invalid", "unclear", "unknown", "insufficient"}
UNCLEAR_MARKERS = (
    "cannot determine",
    "cannot be determined",
    "not enough information",
    "insufficient information",
    "missing information",
    "unknown",
    "unclear",
)
PROTECTED_ANSWER_TYPES = {"tuple", "interval"}
DOMAIN_DOC_IDS = {
    "semiconductor_tutorial_problems",
    "huangkun_solid_state_solutions",
    "cas_solid_state_exam_analysis",
}
SEMICONDUCTOR_TERMS = (
    "semiconductor",
    "silicon",
    "germanium",
    "gaas",
    "gap",
    "algaas",
    "bi2te3",
    "bismuth telluride",
    "pote",
    "pn junction",
    "p-n junction",
    "schottky",
    "mos",
    "donor",
    "acceptor",
    "impurity",
    "doping",
    "carrier",
    "hole",
    "electron mobility",
    "hole mobility",
    "mobility",
    "resistivity",
    "conductivity",
    "intrinsic carrier",
    "depletion",
    "barrier capacitance",
    "surface recombination",
    "thermoelectric",
    "seebeck",
    "peltier",
    "lorenz",
    "band gap",
    "fermi level",
    "conduction band",
    "valence band",
    "impurity atoms",
)
STRONG_MATERIAL_OR_DEVICE_TERMS = (
    "semiconductor",
    "silicon",
    "germanium",
    "gaas",
    "gap",
    "algaas",
    "bi2te3",
    "bismuth telluride",
    "pote",
    "pn junction",
    "p-n junction",
    "schottky",
    "mos",
)
ROUTE_RISK_CUES = (
    "relationship curve",
    "\\begin{tabular",
    "tabulated",
    "versus",
    "capacitance",
    "reverse voltage",
    "depletion",
    "schottky",
    "donor ionization",
    "acceptor concentration",
    "ionization energy",
    "mott criterion",
    "surface recombination",
    "capture cross-section",
    "thermoelectric",
    "peltier",
    "seebeck",
    "mobility",
    "resistivity",
    "conductivity",
    "hall coefficient",
    "carrier concentration",
    "effective mass",
    "band gap",
    "lifetime",
)
QUERY_EXPANSIONS = {
    "donor": ("ionization", "impurity", "doping"),
    "acceptor": ("ionization", "impurity", "doping"),
    "junction": ("pn", "depletion", "barrier", "capacitance"),
    "capacitance": ("barrier", "depletion", "reverse", "voltage"),
    "schottky": ("barrier", "depletion", "metal", "contact"),
    "mobility": ("conductivity", "resistivity", "carrier"),
    "thermoelectric": ("seebeck", "peltier", "thermal", "conductivity"),
    "recombination": ("surface", "lifetime", "carrier"),
    "gaas": ("algaas", "heterojunction", "injection"),
    "gap": ("gaas", "algaas", "band"),
}
TARGET_CUE_GROUPS = {
    "capacitance": ("capacitance", "c_", "c^", "1/c", "barrier"),
    "depletion": ("depletion", "width", "x_", "x_d", "x\\", "layer"),
    "schottky": ("schottky", "barrier", "metal"),
    "ionization": ("ionization", "energy", "donor", "acceptor"),
    "concentration": ("concentration", "density", "carrier", "n_", "p_"),
    "mobility": ("mobility", "mu", "\\mu"),
    "resistivity": ("resistivity", "rho", "\\rho"),
    "conductivity": ("conductivity", "sigma", "\\sigma"),
    "recombination": ("recombination", "surface", "lifetime"),
    "thermoelectric": ("thermoelectric", "peltier", "seebeck", "thermal"),
    "hall": ("hall", "coefficient", "r_h"),
    "effective_mass": ("effective", "mass", "m_"),
    "current": ("current", "drift", "j_"),
    "band_gap": ("band", "gap", "e_g"),
}
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_+./-]+|[\u4e00-\u9fff]+")
NUMBER_PATTERN = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")


class SemiconductorRouteArbitratorError(Exception):
    pass


@dataclass(frozen=True)
class Activation:
    active: bool
    reason: str
    query_terms: list[str]
    high_risk_reasons: list[str]
    baseline_route: str | None


def default_metadata(
    activation_reason: str = "not_activated",
    fallback_reason: str | None = None,
    baseline_route: str | None = None,
) -> dict[str, Any]:
    return {
        "activated": False,
        "activation_reason": activation_reason,
        "high_risk_reasons": [],
        "baseline_route": baseline_route,
        "candidate_route": None,
        "query_terms": [],
        "top_source_ids": [],
        "top_formula_ids": [],
        "selected_source_ids": [],
        "selected_formula_ids": [],
        "target_quantity": None,
        "unit_check_status": None,
        "computed_value": None,
        "safe_expression": None,
        "evidence_confidence": None,
        "replacement_used": False,
        "fallback_reason": fallback_reason,
        "helper_used": False,
        "status": "not_activated",
        "baseline_path_used": True,
    }


def run_semiconductor_route_arbitrator(
    args: Any,
    api_config: dict[str, Any],
    item: dict[str, Any],
    question: str,
    full_input: str,
    numeric_metadata: dict[str, Any] | None,
    formula_metadata: dict[str, Any] | None,
    baseline_api_result: dict[str, Any],
    baseline_route: str,
    chat_callback: Any,
) -> dict[str, Any]:
    activation = should_activate_arbitrator(
        item,
        question,
        numeric_metadata,
        formula_metadata,
        baseline_route,
    )
    metadata = default_metadata(activation.reason, baseline_route=baseline_route)
    metadata["query_terms"] = activation.query_terms
    metadata["high_risk_reasons"] = activation.high_risk_reasons
    metadata["baseline_route"] = activation.baseline_route
    if not activation.active:
        metadata["fallback_reason"] = activation.reason
        return {"ok": False, "fallback_reason": activation.reason, "metadata": metadata}

    metadata.update({"activated": True, "status": "activated"})
    try:
        passage_evidence = retrieve_evidence(activation.query_terms, top_n=8)
        if not passage_evidence:
            raise SemiconductorRouteArbitratorError("retrieval_empty")

        formula_evidence, formula_info = _retrieve_formula_evidence(activation, item, question)
        if not formula_evidence:
            raise SemiconductorRouteArbitratorError("formula_retrieval_empty")

        metadata["top_source_ids"] = [entry["source_id"] for entry in passage_evidence]
        metadata["top_formula_ids"] = [entry["formula_id"] for entry in formula_evidence]
        metadata["formula_symbol_overlap"] = formula_info.get("symbol_overlap")

        solve_result = _call_arbitrator(
            args,
            api_config,
            item,
            question,
            full_input,
            baseline_api_result,
            baseline_route,
            activation,
            passage_evidence,
            formula_evidence,
            chat_callback,
        )
        solution_text = _first_answer(solve_result)
        solution = _extract_json_object(solution_text)
        validation = _validate_solution(solution, item, question, passage_evidence, formula_evidence, activation)

        metadata.update(
            {
                "candidate_route": "semiconductor_route_arbitrator",
                "selected_source_ids": validation["selected_source_ids"],
                "selected_formula_ids": validation["selected_formula_ids"],
                "target_quantity": validation["target_quantity"],
                "unit_check_status": validation["unit_check_status"],
                "computed_value": validation["computed_value"],
                "safe_expression": validation["safe_expression"],
                "evidence_confidence": validation["confidence"],
                "replacement_used": True,
                "helper_used": True,
                "status": "used",
                "fallback_reason": None,
                "baseline_path_used": False,
                "why_candidate_stronger": validation["why_candidate_stronger"],
            }
        )

        answers = [validation["final_answer"] for _ in range(max(1, int(getattr(args, "k", 1) or 1)))]
        return {
            "ok": True,
            "answers": answers,
            "metadata": metadata,
            "api_result": {
                "answers": answers,
                "raw_response": solve_result.get("raw_response"),
                "raw_responses": [solve_result.get("raw_response")],
                "request": {
                    "model": getattr(args, "model", None),
                    "temperature": 0.0,
                    "top_p": getattr(args, "top_p", None),
                    "max_tokens": {
                        "semiconductor_route_arbitration": solve_result.get("request", {}).get("max_tokens"),
                    },
                    "semiconductor_route_arbitrator": True,
                },
                "endpoint": solve_result.get("endpoint"),
                "attempts": solve_result.get("attempts") or 0,
                "errors": solve_result.get("errors") or [],
                "semiconductor_route_arbitrator": metadata,
            },
        }
    except Exception as exc:
        reason = _fallback_reason(exc)
        metadata.update(
            {
                "status": "fallback",
                "helper_used": False,
                "replacement_used": False,
                "fallback_reason": reason,
                "baseline_path_used": True,
            }
        )
        return {"ok": False, "fallback_reason": reason, "metadata": metadata}


def should_activate_arbitrator(
    item: dict[str, Any],
    question: str,
    numeric_metadata: dict[str, Any] | None,
    formula_metadata: dict[str, Any] | None,
    baseline_route: str,
) -> Activation:
    if baseline_route != "formula_evidence":
        return Activation(False, "unsupported_baseline_route", [], [], baseline_route)
    if numeric_metadata and numeric_metadata.get("numeric_solver_used"):
        return Activation(False, "numeric_solver_success", [], [], baseline_route)

    answer_type = str(item.get("answer_type") or "").strip().lower()
    if answer_type in PROTECTED_ANSWER_TYPES:
        return Activation(False, "protected_tuple_interval", [], [], baseline_route)

    text = _combined_text(item, question)
    topic_semiconductor = str(item.get("topic") or "").strip().lower() == "semiconductors"
    matched_terms = _matched_terms(text, SEMICONDUCTOR_TERMS)
    matched_strong = _matched_terms(text, STRONG_MATERIAL_OR_DEVICE_TERMS)
    strong_lexicon = bool(matched_strong) and len(matched_terms) >= 2
    if not topic_semiconductor and not strong_lexicon:
        return Activation(False, "not_semiconductor", [], [], baseline_route)

    risk_reasons = _route_risk_reasons(item, text, formula_metadata or {}, topic_semiconductor)
    query_terms = _build_query_terms(item, question, matched_terms, risk_reasons)
    if not risk_reasons:
        return Activation(False, "route_risk_cues_absent", query_terms, [], baseline_route)
    return Activation(True, "semiconductor_route_risk", query_terms, risk_reasons, baseline_route)


def _route_risk_reasons(
    item: dict[str, Any],
    text: str,
    formula_metadata: dict[str, Any],
    topic_semiconductor: bool,
) -> list[str]:
    reasons: list[str] = []
    answer_type = str(item.get("answer_type") or "").strip().lower()
    cue_hits = [cue for cue in ROUTE_RISK_CUES if cue in text]
    if cue_hits:
        reasons.append("semiconductor_recipe_cue")
    if "\\begin{tabular" in text or "relationship curve" in text or "versus" in text:
        reasons.append("table_or_curve_request")
    if answer_type == "numeric" and not str(formula_metadata.get("safe_expression") or "").strip():
        reasons.append("numeric_missing_safe_expression")
    selected_doc_ids = {
        str(doc_id or "").strip()
        for doc_id in (formula_metadata.get("selected_doc_ids") or [])
        if str(doc_id or "").strip()
    }
    if selected_doc_ids and not (selected_doc_ids & DOMAIN_DOC_IDS):
        reasons.append("baseline_formula_non_semiconductor_docs")
    confidence = str(formula_metadata.get("evidence_confidence") or "").strip().lower()
    if confidence == "medium":
        reasons.append("medium_formula_confidence")
    try:
        overlap = float(formula_metadata.get("symbol_overlap"))
    except (TypeError, ValueError):
        overlap = None
    if overlap is not None and overlap < 0.5:
        reasons.append("low_formula_symbol_overlap")
    target_quantity = str(formula_metadata.get("target_quantity") or "").strip()
    if topic_semiconductor and cue_hits and target_quantity and not _target_text_supports_question(text, target_quantity):
        reasons.append("formula_target_risk")

    result = []
    seen = set()
    for reason in reasons:
        if reason not in seen:
            seen.add(reason)
            result.append(reason)
    return result


def _retrieve_formula_evidence(
    activation: Activation,
    item: dict[str, Any],
    question: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    formula_activation = FormulaActivation(
        active=True,
        reason="semiconductor_route_arbitrator",
        topic_profile="semiconductor",
        query_terms=activation.query_terms,
    )
    evidence, info = retrieve_formula_evidence(formula_activation, item, question, top_n=8)
    rewritten = []
    for index, entry in enumerate(evidence, start=1):
        copied = dict(entry)
        copied["source_id"] = f"formula_src_{index}"
        rewritten.append(copied)
    return rewritten, info


def _call_arbitrator(
    args: Any,
    api_config: dict[str, Any],
    item: dict[str, Any],
    question: str,
    full_input: str,
    baseline_api_result: dict[str, Any],
    baseline_route: str,
    activation: Activation,
    passage_evidence: list[dict[str, Any]],
    formula_evidence: list[dict[str, Any]],
    chat_callback: Any,
) -> dict[str, Any]:
    user_prompt = {
        "question": _truncate(question, 4200),
        "full_input_excerpt": _truncate(full_input, 5200),
        "answer_type": item.get("answer_type"),
        "topic": item.get("topic"),
        "symbols": _truncate(str(item.get("symbol") or ""), 1600),
        "baseline_route": baseline_route,
        "baseline_answer": baseline_api_result.get("answers", [])[:1],
        "high_risk_reasons": activation.high_risk_reasons,
        "query_terms": activation.query_terms[:80],
        "passage_evidence": [
            {
                "source_id": entry["source_id"],
                "title": entry["title"],
                "chunk_id": entry["chunk_id"],
                "score": entry["score"],
                "text": _truncate(entry["text"], 1200),
            }
            for entry in passage_evidence
        ],
        "formula_evidence": [
            {
                "source_id": entry["source_id"],
                "formula_id": entry["formula_id"],
                "doc_id": entry["doc_id"],
                "title": entry["title"],
                "score": entry["score"],
                "formula": _truncate(entry["formula"], 700),
                "context": _truncate(entry["context"], 900),
            }
            for entry in formula_evidence
        ],
    }
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(user_prompt, ensure_ascii=False, indent=2)},
    ]
    return chat_callback(args, api_config, messages, max_tokens=4096, temperature=0.0)


def _validate_solution(
    solution: dict[str, Any],
    item: dict[str, Any],
    question: str,
    passage_evidence: list[dict[str, Any]],
    formula_evidence: list[dict[str, Any]],
    activation: Activation,
) -> dict[str, Any]:
    decision = str(solution.get("decision") or "").strip().lower()
    if decision != "replace":
        raise SemiconductorRouteArbitratorError("no_clearly_stronger_semiconductor_candidate")
    confidence = str(solution.get("confidence") or "").strip().lower()
    if confidence in LOW_CONFIDENCE:
        raise SemiconductorRouteArbitratorError("solution_low_confidence")

    valid_source_ids = {entry["source_id"] for entry in passage_evidence}
    selected_source_ids = _string_list(solution.get("selected_source_ids"))
    if not selected_source_ids:
        raise SemiconductorRouteArbitratorError("missing_source_ids")
    invalid_source_ids = sorted(source_id for source_id in selected_source_ids if source_id not in valid_source_ids)
    if invalid_source_ids:
        raise SemiconductorRouteArbitratorError(f"invalid_source_id:{','.join(invalid_source_ids)}")

    valid_formula_ids = {entry["formula_id"] for entry in formula_evidence}
    formula_source_ids = {entry["source_id"] for entry in formula_evidence}
    selected_formula_ids = _string_list(solution.get("selected_formula_ids"))
    if not selected_formula_ids:
        raise SemiconductorRouteArbitratorError("missing_formula_ids")
    invalid_formula_ids = sorted(formula_id for formula_id in selected_formula_ids if formula_id not in valid_formula_ids)
    if invalid_formula_ids:
        raise SemiconductorRouteArbitratorError(f"invalid_formula_id:{','.join(invalid_formula_ids)}")

    formula_slots = _clean_formula_slots(solution.get("formula_slots"), set(selected_formula_ids), formula_source_ids)
    if not formula_slots:
        raise SemiconductorRouteArbitratorError("missing_formula_slot")

    target_quantity = str(solution.get("target_quantity") or "").strip()
    if not target_quantity:
        raise SemiconductorRouteArbitratorError("target_mismatch")
    final_answer = str(solution.get("final_answer") or "").strip()
    if not final_answer:
        raise SemiconductorRouteArbitratorError("solution_empty_answer")
    if "\\boxed" not in final_answer:
        raise SemiconductorRouteArbitratorError("solution_missing_boxed_answer")
    if _contains_unclear_marker(final_answer):
        raise SemiconductorRouteArbitratorError("solution_answer_unclear")
    if not _target_text_supports_question(
        _combined_text(item, question),
        " ".join([target_quantity, final_answer, " ".join(slot["formula"] for slot in formula_slots)]),
    ):
        raise SemiconductorRouteArbitratorError("target_mismatch")

    why_candidate_stronger = str(solution.get("why_candidate_stronger") or "").strip()
    if len(why_candidate_stronger) < 12:
        raise SemiconductorRouteArbitratorError("no_clearly_stronger_semiconductor_candidate")
    if not activation.high_risk_reasons:
        raise SemiconductorRouteArbitratorError("route_risk_cues_absent")

    answer_type = str(item.get("answer_type") or "").strip().lower()
    safe_expression = str(solution.get("safe_expression") or "").strip()
    unit_check_status = str(solution.get("unit_check_status") or "").strip().lower()
    expected_unit = str(solution.get("expected_unit") or "").strip()
    computed_value_text = None
    if answer_type == "numeric" or safe_expression or solution.get("computed_value") not in (None, ""):
        if not safe_expression:
            raise SemiconductorRouteArbitratorError("unsafe_arithmetic")
        if not expected_unit or unit_check_status in BAD_UNIT_STATUSES:
            raise SemiconductorRouteArbitratorError("ambiguous_units")
        computed_value = _validate_numeric_solution(solution)
        computed_value_text = _format_number(computed_value)
    elif unit_check_status in BAD_UNIT_STATUSES and unit_check_status:
        raise SemiconductorRouteArbitratorError("ambiguous_units")

    return {
        "confidence": confidence,
        "selected_source_ids": selected_source_ids,
        "selected_formula_ids": selected_formula_ids,
        "target_quantity": target_quantity,
        "unit_check_status": unit_check_status or None,
        "computed_value": computed_value_text,
        "safe_expression": safe_expression or None,
        "why_candidate_stronger": why_candidate_stronger,
        "final_answer": final_answer,
    }


def _validate_numeric_solution(solution: dict[str, Any]) -> float:
    namespace = numeric_namespace()
    for given in solution.get("givens") or []:
        if not isinstance(given, dict):
            continue
        name = _sanitize_identifier(str(given.get("name") or ""))
        if name:
            namespace[name] = _coerce_float(given.get("value"))
    for constant in solution.get("constants_used") or []:
        if not isinstance(constant, dict):
            continue
        name = _sanitize_identifier(str(constant.get("name") or ""))
        if not name or name in namespace:
            continue
        value = constant.get("value")
        if value in (None, ""):
            continue
        namespace[name] = _coerce_float(value)

    computed_value, _names_used = safe_eval_expression(str(solution.get("safe_expression") or ""), namespace)
    if not math.isfinite(computed_value):
        raise SemiconductorRouteArbitratorError("non_finite_value")
    claimed = solution.get("computed_value")
    if claimed not in (None, ""):
        claimed_value = _coerce_float(claimed)
        scale = max(1.0, abs(computed_value), abs(claimed_value))
        if abs(computed_value - claimed_value) / scale > 1e-4:
            raise SemiconductorRouteArbitratorError("arithmetic_disagreement")
    return computed_value


def _clean_formula_slots(
    value: Any,
    selected_formula_ids: set[str],
    formula_source_ids: set[str],
) -> list[dict[str, str]]:
    if not isinstance(value, list):
        return []
    result = []
    for slot in value:
        if not isinstance(slot, dict):
            continue
        formula_id = str(slot.get("formula_id") or "").strip()
        formula = str(slot.get("formula") or "").strip()
        source_id = str(slot.get("source_id") or "").strip()
        name = str(slot.get("name") or "formula").strip()
        if formula_id not in selected_formula_ids or not formula:
            continue
        if source_id and source_id not in formula_source_ids:
            raise SemiconductorRouteArbitratorError(f"invalid_source_id:{source_id}")
        result.append({"name": name, "formula": formula, "formula_id": formula_id, "source_id": source_id})
    return result


def _target_text_supports_question(question_text: str, candidate_text: str) -> bool:
    cues = []
    lower_question = question_text.lower()
    for cue, terms in TARGET_CUE_GROUPS.items():
        if any(term in lower_question for term in terms):
            cues.append(cue)
    if not cues:
        return True
    lower_candidate = candidate_text.lower()
    for cue in cues:
        if any(term in lower_candidate for term in TARGET_CUE_GROUPS[cue]):
            return True
    return False


def _build_query_terms(
    item: dict[str, Any],
    question: str,
    matched_terms: list[str],
    risk_reasons: list[str],
) -> list[str]:
    pieces = [
        str(item.get("topic") or ""),
        str(item.get("answer_type") or ""),
        question,
        str(item.get("symbol") or ""),
        " ".join(matched_terms),
        " ".join(risk_reasons),
    ]
    terms = _tokenize(" ".join(pieces))
    expanded = list(terms)
    lower_text = " ".join(terms).lower()
    for key, values in QUERY_EXPANSIONS.items():
        if key in lower_text:
            expanded.extend(values)
    expanded.extend(["semiconductor", "carrier", "doping", "junction", "band"])

    result: list[str] = []
    seen: set[str] = set()
    for term in expanded:
        cleaned = str(term).strip().lower()
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        result.append(cleaned)
        if len(result) >= 90:
            break
    return result


def _combined_text(item: dict[str, Any], question: str) -> str:
    return " ".join(
        str(part or "")
        for part in (
            item.get("context"),
            item.get("question"),
            item.get("symbol"),
            item.get("topic"),
            item.get("answer_type"),
            question,
        )
    ).lower()


def _matched_terms(text: str, terms: tuple[str, ...]) -> list[str]:
    return [term for term in terms if term in text]


def _tokenize(text: str) -> list[str]:
    return [match.group(0).lower() for match in TOKEN_PATTERN.finditer(text or "")]


def _first_answer(result: dict[str, Any]) -> str:
    answers = result.get("answers") or []
    if not answers or not str(answers[0]).strip():
        raise SemiconductorRouteArbitratorError("empty_model_response")
    return str(answers[0]).strip()


def _extract_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    if start < 0:
        raise SemiconductorRouteArbitratorError("malformed_json")
    depth = 0
    in_string = False
    escape = False
    for index in range(start, len(cleaned)):
        char = cleaned[index]
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                payload = cleaned[start : index + 1]
                try:
                    data = json.loads(payload)
                except json.JSONDecodeError as exc:
                    raise SemiconductorRouteArbitratorError(f"malformed_json:{exc.msg}") from exc
                if not isinstance(data, dict):
                    raise SemiconductorRouteArbitratorError("malformed_json")
                return data
    raise SemiconductorRouteArbitratorError("malformed_json")


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    result = []
    for item in value:
        text = str(item or "").strip()
        if text:
            result.append(text)
    return result


def _contains_unclear_marker(text: str) -> bool:
    lower = text.lower()
    return any(marker in lower for marker in UNCLEAR_MARKERS)


def _sanitize_identifier(name: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z_]+", "_", name.strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    if cleaned and cleaned[0].isdigit():
        cleaned = "v_" + cleaned
    return cleaned


def _coerce_float(value: Any) -> float:
    if isinstance(value, bool):
        raise SemiconductorRouteArbitratorError("unsafe_arithmetic")
    if isinstance(value, (int, float)):
        result = float(value)
    elif isinstance(value, str):
        text = value.strip().replace(",", "")
        text = text.replace("$", "").replace("\\,", "")
        text = re.sub(r"\\mathrm\{[^{}]*\}", "", text)
        text = text.replace("%", "")
        text = re.sub(r"\s+", "", text)
        if not NUMBER_PATTERN.fullmatch(text):
            raise SemiconductorRouteArbitratorError("unsafe_arithmetic")
        result = float(text)
    else:
        raise SemiconductorRouteArbitratorError("unsafe_arithmetic")
    if not math.isfinite(result):
        raise SemiconductorRouteArbitratorError("non_finite_value")
    return result


def _truncate(text: str, limit: int) -> str:
    value = str(text or "")
    if len(value) <= limit:
        return value
    return value[:limit].rstrip() + " ..."


def _format_number(value: float) -> str:
    return f"{value:.12g}"


def _fallback_reason(exc: Exception) -> str:
    text = str(exc).strip() or exc.__class__.__name__
    text = re.sub(r"\s+", "_", text)
    return text[:200]
