"""Formula-chunk evidence helper for source-grounded physics formulas."""

from __future__ import annotations

import json
import math
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from numeric_solver import safe_eval_expression
from physics_constants import numeric_namespace


SOLVE_SYSTEM_PROMPT = """You solve a physics problem using only selected formula evidence.
Return exactly one JSON object and no markdown.

Rules:
1. Use only the problem statement, provided symbols, and supplied formula evidence.
2. Every formula, coefficient convention, and material constant must be supported by a source_id from the evidence.
3. Select source_id values only from the supplied evidence and preserve each selected formula_id.
4. If evidence is missing, conflicting, unrelated, or cannot support the target, set confidence="low" and leave final_answer empty.
5. For quantitative results, provide one Python-safe arithmetic expression with no units in the expression. Use ** for powers.
6. The final_answer must include concise <think>...</think> reasoning and one final LaTeX \\boxed{} answer.

JSON schema:
{
  "confidence": "high, medium, or low",
  "target_quantity": "requested target",
  "grounded_source_ids": ["src_1"],
  "formula_slots": [
    {"name": "slot name", "formula": "formula used", "source_id": "src_1", "formula_id": "formula_000001"}
  ],
  "constants_used": [
    {"name": "ascii_identifier", "value": "numeric value if used", "unit": "unit", "source_id": "src_1"}
  ],
  "givens": [
    {"name": "ascii_identifier", "value": 1.23, "unit": "converted unit", "source": "problem or source_id"}
  ],
  "safe_expression": "Python-safe arithmetic expression when a numeric value is computed",
  "expected_unit": "unit of the result when numeric",
  "computed_value": "numeric value if computed",
  "final_answer": "answer string"
}
"""


LOW_CONFIDENCE = {"", "low", "none", "unknown", "unclear", "insufficient"}
UNCLEAR_MARKERS = (
    "cannot determine",
    "cannot be determined",
    "not enough information",
    "insufficient information",
    "missing information",
    "unknown",
    "unclear",
)
SUPPORTED_ANSWER_TYPES = {"expression", "equation", "numeric"}
PROTECTED_ANSWER_TYPES = {"tuple", "interval"}
NUMERIC_FALLBACK_MARKERS = (
    "planner_cannot_compute",
    "planner_low_confidence",
    "missing",
    "unclear",
    "unknown",
    "empty_model_response",
    "invalid_json",
    "expression",
    "unit",
    "verification",
    "non_finite",
    "not_finite",
    "too_complex",
    "unknown_name",
)
FORMULA_CUES = (
    "formula",
    "expression",
    "equation",
    "derive",
    "derivation",
    "calculate",
    "compute",
    "determine",
    "evaluate",
    "estimate",
    "find",
    "obtain",
    "relationship",
    "relation",
    "dependence",
    "coefficient",
    "constant",
    "spectrum",
    "energy level",
    "density",
    "current",
    "capacitance",
    "conductivity",
    "resistivity",
    "mobility",
    "gap",
    "critical",
    "moment",
    "distribution",
    "condition",
    "limit",
    "approximation",
    "\\begin{equation",
    "\\begin{align",
    "\\frac",
)
QUERY_EXPANSIONS = {
    "semiconductor": ["semiconductor", "carrier", "doping", "band", "junction", "pn"],
    "donor": ["ionization", "impurity", "doping"],
    "acceptor": ["ionization", "impurity", "doping"],
    "junction": ["pn", "depletion", "barrier", "capacitance"],
    "capacitance": ["barrier", "depletion", "reverse"],
    "superconduct": ["gap", "meissner", "london", "pippard", "ginzburg", "landau"],
    "qft": ["feynman", "lagrangian", "cross", "section", "amplitude"],
    "higgs": ["qft", "peskin", "lagrangian"],
    "neutrino": ["qft", "deep", "inelastic"],
    "conduct": ["electromagnetic", "dielectric", "landau"],
    "dielectric": ["electromagnetic", "polarization"],
    "thermo": ["statistical", "fluctuation"],
}
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_+./-]+|[\u4e00-\u9fff]+")
NUMBER_PATTERN = re.compile(
    r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:\s*(?:\\times|x|\*)\s*10\^\{?[-+]?\d+\}?|[eE][-+]?\d+)?"
)
JSON_NUMBER_PATTERN = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")
FORMULA_RELATION_MARKERS = (
    "=",
    "\\frac",
    "\\sqrt",
    "\\int",
    "\\sum",
    "\\exp",
    "\\log",
    "\\ln",
    "\\approx",
    "\\sim",
    "\\propto",
    "<",
    ">",
)
STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "from",
    "that",
    "this",
    "into",
    "when",
    "where",
    "what",
    "which",
    "then",
    "than",
    "using",
    "given",
    "find",
    "calculate",
    "determine",
    "derive",
    "expression",
    "equation",
    "formula",
    "unit",
    "value",
    "type",
    "topic",
}
LATEX_COMMAND_SKIP = {
    "begin",
    "end",
    "frac",
    "sqrt",
    "left",
    "right",
    "mathrm",
    "mathbf",
    "boldsymbol",
    "mathcal",
    "mathscr",
    "operatorname",
    "text",
    "tag",
    "cdot",
    "times",
    "exp",
    "ln",
    "log",
    "sin",
    "cos",
    "tan",
    "sinh",
    "cosh",
    "tanh",
    "min",
    "max",
    "mathrm",
    "rm",
    "quad",
    "qquad",
    "begin",
    "end",
}
SYMBOL_WORD_SKIP = STOPWORDS | {
    "equation",
    "align",
    "array",
    "table",
    "text",
    "where",
    "for",
    "if",
    "when",
    "using",
    "given",
}
SINGLE_SYMBOLS = set("abcdefghijklmnopqrstuvwxyz")
TOP_N_EVIDENCE = 8
TOP_POOL = 36
MIN_SYMBOL_OVERLAP = 0.16
MIN_SYMBOL_HITS = 2
MIN_SINGLE_SYMBOL_SCORE = 7.0
_INDEX_LOCK = threading.Lock()
_FORMULA_INDEX_CACHE: dict[str, Any] | None = None


TOPIC_PROFILES = {
    "semiconductor": {
        "doc_ids": (
            "semiconductor_tutorial_problems",
            "huangkun_solid_state_solutions",
            "cas_solid_state_exam_analysis",
        ),
        "keywords": (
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
            "schottky",
            "donor",
            "acceptor",
            "depletion",
            "carrier",
            "mobility",
        ),
    },
    "superconductivity": {
        "doc_ids": (
            "exam_pdf",
            "landau_statphys2_condensed",
            "condensed_matter_field_theory_3ed",
            "altland_many_body",
            "huangkun_solid_state_solutions",
        ),
        "keywords": (
            "superconduct",
            "meissner",
            "london",
            "pippard",
            "ginzburg",
            "landau",
            "gap",
            "coherence",
            "critical temperature",
            "quasiparticle",
        ),
    },
    "electromagnetism": {
        "doc_ids": (
            "landau_continuous_media_ed",
            "exam_pdf",
            "landau_field_theory_vol2",
            "classical_field_theory",
            "huangkun_solid_state_solutions",
        ),
        "keywords": (
            "electric",
            "magnetic",
            "dielectric",
            "conductor",
            "capacitance",
            "polarization",
            "impedance",
            "ellipsoid",
            "sphere",
            "field",
        ),
    },
    "quantum_mechanics": {
        "doc_ids": (
            "qm_selected_problems",
            "practical_quantum_mechanics",
            "landau_qm_vol3",
            "exam_pdf",
        ),
        "keywords": (
            "oscillator",
            "pauli",
            "spin",
            "wave function",
            "potential well",
            "eigenstate",
            "operator",
            "hamiltonian",
        ),
    },
    "qft": {
        "doc_ids": (
            "peskin_schroeder_qft",
            "gelis_qft",
            "coleman_lectures_qft",
            "classical_field_theory",
            "condensed_matter_field_theory_3ed",
        ),
        "keywords": (
            "lagrangian",
            "feynman",
            "qft",
            "higgs",
            "neutrino",
            "quark",
            "gauge",
            "field theory",
            "cross section",
            "amplitude",
        ),
    },
    "statistical": {
        "doc_ids": (
            "landau_statphys1",
            "landau_statphys2_condensed",
            "condensed_matter_field_theory_3ed",
            "altland_many_body",
            "exam_pdf",
        ),
        "keywords": (
            "thermodynamic",
            "fluctuation",
            "partition",
            "specific heat",
            "entropy",
            "free energy",
            "temperature",
            "statistical",
        ),
    },
    "many_body": {
        "doc_ids": (
            "altland_many_body",
            "condensed_matter_field_theory_3ed",
            "landau_statphys2_condensed",
            "exam_pdf",
        ),
        "keywords": (
            "hubbard",
            "green",
            "fermion",
            "many-body",
            "correlated",
            "action",
        ),
    },
}


@dataclass(frozen=True)
class Activation:
    active: bool
    reason: str
    topic_profile: str | None
    query_terms: list[str]


class FormulaEvidenceError(Exception):
    pass


def default_metadata(
    activation_reason: str = "not_activated",
    fallback_reason: str | None = None,
    baseline_path_used: bool = True,
) -> dict[str, Any]:
    return {
        "activated": False,
        "activation_reason": activation_reason,
        "topic_profile": None,
        "query_terms": [],
        "selected_doc_ids": [],
        "selected_formula_ids": [],
        "symbol_overlap": None,
        "evidence_confidence": None,
        "safe_expression": None,
        "computed_value": None,
        "fallback_reason": fallback_reason,
        "baseline_path_used": baseline_path_used,
        "fallback_handled_by": None,
        "helper_used": False,
        "status": "not_activated",
        "top_sources": [],
        "top_formula_ids": [],
        "formula_slots": [],
        "target_quantity": None,
    }


def run_formula_evidence_solver(
    args: Any,
    api_config: dict[str, Any],
    item: dict[str, Any],
    question: str,
    full_input: str,
    numeric_metadata: dict[str, Any] | None,
    chat_callback: Any,
) -> dict[str, Any]:
    activation = should_activate_formula_solver(item, question, numeric_metadata)
    metadata = default_metadata(activation.reason)
    metadata["topic_profile"] = activation.topic_profile
    metadata["query_terms"] = activation.query_terms
    if not activation.active:
        return {"ok": False, "fallback_reason": activation.reason, "metadata": metadata}

    try:
        evidence, retrieval_info = retrieve_formula_evidence(activation, item, question)
        metadata.update(
            {
                "top_sources": [
                    {
                        "source_id": entry["source_id"],
                        "formula_id": entry["formula_id"],
                        "doc_id": entry["doc_id"],
                        "title": entry["title"],
                        "score": entry["score"],
                        "symbol_hits": entry["symbol_hits"],
                        "query_hits": entry["query_hits"],
                    }
                    for entry in evidence
                ],
                "top_formula_ids": [entry["formula_id"] for entry in evidence],
                "symbol_overlap": retrieval_info.get("symbol_overlap"),
            }
        )
        if not evidence:
            raise FormulaEvidenceError("retrieval_empty")
        if not _passes_symbol_gate(retrieval_info):
            raise FormulaEvidenceError("low_symbol_overlap")

        metadata.update({"activated": True, "status": "activated"})
        solve_result = _call_formula_solver(
            args,
            api_config,
            item,
            question,
            full_input,
            activation,
            evidence,
            retrieval_info,
            chat_callback,
        )
        solution_text = _first_answer(solve_result)
        solution = _extract_json_object(solution_text, "solution_json_missing")
        validation = _validate_solution(solution, evidence, item, question)
        final_answer = validation["final_answer"]

        metadata.update(
            {
                "helper_used": True,
                "status": "used",
                "selected_doc_ids": validation["selected_doc_ids"],
                "selected_formula_ids": validation["selected_formula_ids"],
                "formula_slots": validation["formula_slots"],
                "evidence_confidence": validation["confidence"],
                "safe_expression": validation.get("safe_expression"),
                "computed_value": validation.get("computed_value"),
                "target_quantity": validation.get("target_quantity"),
                "fallback_reason": None,
                "baseline_path_used": False,
            }
        )

        answers = [final_answer for _ in range(max(1, int(getattr(args, "k", 1) or 1)))]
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
                        "formula_evidence_solve": solve_result.get("request", {}).get("max_tokens"),
                    },
                    "formula_evidence_solver": True,
                },
                "endpoint": solve_result.get("endpoint"),
                "attempts": solve_result.get("attempts") or 0,
                "errors": solve_result.get("errors") or [],
                "formula_evidence": metadata,
            },
        }
    except Exception as exc:
        reason = _fallback_reason(exc)
        metadata.update(
            {
                "status": "fallback",
                "helper_used": False,
                "fallback_reason": reason,
                "baseline_path_used": True,
            }
        )
        return {"ok": False, "fallback_reason": reason, "metadata": metadata}


def should_activate_formula_solver(
    item: dict[str, Any],
    question: str,
    numeric_metadata: dict[str, Any] | None,
) -> Activation:
    answer_type = str(item.get("answer_type") or "").strip().lower()
    text = _combined_text(item, question)
    topic_profile = choose_topic_profile(str(item.get("topic") or ""), text)
    query_terms = _build_query_terms(item, question, topic_profile)

    if answer_type in PROTECTED_ANSWER_TYPES:
        return Activation(False, "protected_tuple_interval", topic_profile, query_terms)
    if numeric_metadata and numeric_metadata.get("numeric_solver_used"):
        return Activation(False, "numeric_solver_success", topic_profile, query_terms)
    if answer_type not in SUPPORTED_ANSWER_TYPES:
        return Activation(False, "unsupported_answer_type", topic_profile, query_terms)
    if not topic_profile:
        return Activation(False, "unsupported_topic_profile", topic_profile, query_terms)
    if not _has_formula_relation_cue(answer_type, text):
        return Activation(False, "formula_relation_cues_absent", topic_profile, query_terms)

    if answer_type == "numeric":
        fallback_reason = str((numeric_metadata or {}).get("fallback_reason") or "").strip().lower()
        activation_reason = str((numeric_metadata or {}).get("activation_reason") or "").strip().lower()
        if activation_reason == "not_activated" or not fallback_reason:
            return Activation(False, "numeric_solver_not_fallback", topic_profile, query_terms)
        if not any(marker in fallback_reason for marker in NUMERIC_FALLBACK_MARKERS):
            return Activation(False, f"numeric_fallback_not_formula_like:{fallback_reason}", topic_profile, query_terms)
        return Activation(True, f"numeric_solver_fallback:{fallback_reason}", topic_profile, query_terms)

    return Activation(True, f"{answer_type}_formula_relation_cue", topic_profile, query_terms)


def choose_topic_profile(topic: str, text: str) -> str | None:
    topic_lower = topic.strip().lower()
    if topic_lower == "semiconductors":
        return "semiconductor"
    if topic_lower == "superconductivity":
        return "superconductivity"
    if topic_lower == "magnetism":
        return "electromagnetism"
    if topic_lower == "strongly correlated systems":
        return "many_body"

    for profile_name, profile in TOPIC_PROFILES.items():
        if any(keyword in text for keyword in profile["keywords"]):
            return profile_name

    if topic_lower == "theoretical foundations":
        return "quantum_mechanics"
    if topic_lower == "others":
        if any(keyword in text for keyword in ("lagrangian", "feynman", "quark", "higgs", "neutrino", "gauge")):
            return "qft"
        if any(keyword in text for keyword in ("thermodynamic", "fluctuation", "entropy", "specific heat")):
            return "statistical"
        if any(keyword in text for keyword in ("electric", "magnetic", "dielectric", "conductor", "current")):
            return "electromagnetism"
    return None


def retrieve_formula_evidence(
    activation: Activation,
    item: dict[str, Any],
    question: str,
    top_n: int = TOP_N_EVIDENCE,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not activation.topic_profile:
        raise FormulaEvidenceError("topic_profile_missing")
    index = _load_formula_index()
    profile = TOPIC_PROFILES.get(activation.topic_profile)
    if not profile:
        raise FormulaEvidenceError("topic_profile_unknown")

    symbol_terms = _problem_symbol_tokens(item, question)
    if not symbol_terms:
        raise FormulaEvidenceError("symbol_terms_empty")

    records = index["records"]
    doc_indices = index["doc_indices"]
    scored: list[tuple[float, int, int, int, float]] = []
    for doc_id in profile["doc_ids"]:
        for idx in doc_indices.get(doc_id, []):
            record = records[idx]
            score, symbol_hits, query_hits = _score_record(
                record,
                activation.query_terms,
                symbol_terms,
                preferred_doc=doc_id,
            )
            if score <= 0:
                continue
            denominator = max(1, min(len(symbol_terms), 12))
            overlap = symbol_hits / denominator
            scored.append((score, symbol_hits, query_hits, idx, overlap))

    if not scored:
        return [], {"symbol_overlap": 0.0, "symbol_hits": 0, "symbol_count": len(symbol_terms), "top_score": 0.0}

    scored.sort(reverse=True, key=lambda row: (row[0], row[1], row[2]))
    selected = []
    seen_keys: set[str] = set()
    max_overlap = 0.0
    max_hits = 0
    top_score = scored[0][0]
    for score, symbol_hits, query_hits, idx, overlap in scored[:TOP_POOL]:
        record = records[idx]
        key = _dedupe_key(record)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        max_overlap = max(max_overlap, overlap)
        max_hits = max(max_hits, symbol_hits)
        selected.append(
            {
                "source_id": f"src_{len(selected) + 1}",
                "formula_id": record["formula_id"],
                "doc_id": record["doc_id"],
                "title": record["title"],
                "score": round(float(score), 4),
                "symbol_hits": symbol_hits,
                "query_hits": query_hits,
                "symbol_overlap": round(float(overlap), 4),
                "formula": record["formula"],
                "context": record["context"],
            }
        )
        if len(selected) >= top_n:
            break

    return selected, {
        "symbol_overlap": round(float(max_overlap), 4),
        "symbol_hits": max_hits,
        "symbol_count": len(symbol_terms),
        "top_score": round(float(top_score), 4),
    }


def _call_formula_solver(
    args: Any,
    api_config: dict[str, Any],
    item: dict[str, Any],
    question: str,
    full_input: str,
    activation: Activation,
    evidence: list[dict[str, Any]],
    retrieval_info: dict[str, Any],
    chat_callback: Any,
) -> dict[str, Any]:
    user_prompt = {
        "question": _truncate(question, 4200),
        "answer_type": item.get("answer_type"),
        "topic": item.get("topic"),
        "symbols": _truncate(str(item.get("symbol") or ""), 1600),
        "topic_profile": activation.topic_profile,
        "query_terms": activation.query_terms[:80],
        "symbol_overlap": retrieval_info,
        "formula_evidence": [
            {
                "source_id": entry["source_id"],
                "formula_id": entry["formula_id"],
                "doc_id": entry["doc_id"],
                "title": entry["title"],
                "formula": _truncate(entry["formula"], 700),
                "context": _truncate(entry["context"], 950),
            }
            for entry in evidence
        ],
        "full_input_excerpt": _truncate(full_input, 5200),
    }
    messages = [
        {"role": "system", "content": SOLVE_SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(user_prompt, ensure_ascii=False, indent=2)},
    ]
    return chat_callback(args, api_config, messages, max_tokens=4096, temperature=0.0)


def _validate_solution(
    solution: dict[str, Any],
    evidence: list[dict[str, Any]],
    item: dict[str, Any],
    question: str,
) -> dict[str, Any]:
    confidence = str(solution.get("confidence") or "").strip().lower()
    if confidence in LOW_CONFIDENCE:
        raise FormulaEvidenceError("solution_low_confidence")

    source_map = {entry["source_id"]: entry for entry in evidence}
    formula_map = {entry["formula_id"]: entry for entry in evidence}
    grounded_ids = _string_list(solution.get("grounded_source_ids") or solution.get("selected_evidence_ids"))
    if not grounded_ids:
        raise FormulaEvidenceError("solution_missing_source_ids")
    invalid_source_ids = sorted(source_id for source_id in grounded_ids if source_id not in source_map)
    if invalid_source_ids:
        raise FormulaEvidenceError(f"unsupported_source_id:{','.join(invalid_source_ids)}")

    formula_slots = _clean_formula_slots(solution.get("formula_slots"), source_map, formula_map)
    if not formula_slots:
        raise FormulaEvidenceError("missing_formula_slot")
    selected_formula_ids = sorted({slot["formula_id"] for slot in formula_slots})
    selected_doc_ids = sorted({source_map[slot["source_id"]]["doc_id"] for slot in formula_slots})

    final_answer = str(solution.get("final_answer") or "").strip()
    if not final_answer:
        raise FormulaEvidenceError("solution_empty_answer")
    if "\\boxed" not in final_answer:
        raise FormulaEvidenceError("solution_missing_boxed_answer")
    if _contains_unclear_marker(final_answer):
        raise FormulaEvidenceError("solution_answer_unclear")

    target_quantity = str(solution.get("target_quantity") or "").strip()
    if _target_symbol_mismatch(item, question, target_quantity, formula_slots, final_answer):
        raise FormulaEvidenceError("target_symbol_mismatch")

    validation: dict[str, Any] = {
        "confidence": confidence,
        "target_quantity": target_quantity,
        "selected_doc_ids": selected_doc_ids,
        "selected_formula_ids": selected_formula_ids,
        "formula_slots": formula_slots,
        "final_answer": final_answer,
        "safe_expression": None,
        "computed_value": None,
    }

    if _requires_numeric_validation(item, solution):
        computed_value = _validate_numeric_solution(solution)
        validation["safe_expression"] = str(solution.get("safe_expression") or "").strip()
        validation["computed_value"] = _format_number(computed_value)
    else:
        safe_expression = str(solution.get("safe_expression") or "").strip()
        if safe_expression:
            validation["safe_expression"] = safe_expression
    return validation


def _validate_numeric_solution(solution: dict[str, Any]) -> float:
    expression = str(solution.get("safe_expression") or "").strip()
    if not expression:
        raise FormulaEvidenceError("numeric_missing_safe_expression")
    if not str(solution.get("expected_unit") or "").strip():
        raise FormulaEvidenceError("numeric_missing_expected_unit")

    namespace = numeric_namespace()
    for given in solution.get("givens") or []:
        if not isinstance(given, dict):
            continue
        name = _sanitize_identifier(str(given.get("name") or ""))
        if not name:
            continue
        namespace[name] = _coerce_float(given.get("value"))
    for constant in solution.get("constants_used") or []:
        if not isinstance(constant, dict):
            continue
        name = _sanitize_identifier(str(constant.get("name") or ""))
        if not name:
            continue
        value = constant.get("value")
        if value in (None, ""):
            continue
        namespace[name] = _coerce_float(value)

    computed_value, _names_used = safe_eval_expression(expression, namespace)
    if not math.isfinite(computed_value):
        raise FormulaEvidenceError("numeric_non_finite_result")

    claimed = solution.get("computed_value")
    if claimed not in (None, ""):
        claimed_value = _coerce_float(claimed)
        scale = max(1.0, abs(computed_value), abs(claimed_value))
        if abs(computed_value - claimed_value) / scale > 1e-4:
            raise FormulaEvidenceError("arithmetic_mismatch")
    return computed_value


def _load_formula_index() -> dict[str, Any]:
    global _FORMULA_INDEX_CACHE
    if _FORMULA_INDEX_CACHE is not None:
        return _FORMULA_INDEX_CACHE
    with _INDEX_LOCK:
        if _FORMULA_INDEX_CACHE is not None:
            return _FORMULA_INDEX_CACHE
        resources_path = _find_public_resources()
        with resources_path.open(encoding="utf-8") as f:
            resources = json.load(f)
        current_index = (resources.get("rag") or {}).get("current_index")
        if not current_index:
            raise FormulaEvidenceError("resources_missing_current_index")
        repo_root = resources_path.parents[3]
        index_root = (repo_root / current_index).resolve()
        formula_path = index_root / "formula_chunks.jsonl"
        if not formula_path.exists():
            raise FormulaEvidenceError("formula_chunks_missing")

        records: list[dict[str, Any]] = []
        doc_indices: dict[str, list[int]] = {}
        with formula_path.open(encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(payload, dict):
                    continue
                formula = _clean_space(str(payload.get("formula") or ""))
                context = _clean_space(str(payload.get("context") or payload.get("text") or ""))
                doc_id = str(payload.get("doc_id") or "")
                if not doc_id or not _has_formula_relation(formula, context):
                    continue
                compact_context = _truncate(context, 1150)
                compact_formula = _truncate(formula, 850)
                symbol_tokens = _extract_symbol_tokens(" ".join([compact_formula, compact_context[:450]]))
                search_text = " ".join([compact_formula, compact_context]).lower()
                record = {
                    "formula_id": f"formula_{line_no:06d}",
                    "doc_id": doc_id,
                    "title": str(payload.get("title") or ""),
                    "formula": compact_formula,
                    "context": compact_context,
                    "symbol_tokens": symbol_tokens,
                    "search_text": search_text,
                }
                doc_indices.setdefault(doc_id, []).append(len(records))
                records.append(record)
        if not records:
            raise FormulaEvidenceError("formula_index_empty")
        _FORMULA_INDEX_CACHE = {"records": records, "doc_indices": doc_indices}
        return _FORMULA_INDEX_CACHE


def _find_public_resources() -> Path:
    relative = Path("workspace/public_context/current/resources.json")
    starts = [Path.cwd().resolve(), Path(__file__).resolve().parent]
    for start in starts:
        for parent in (start, *start.parents):
            candidate = parent / relative
            if candidate.exists():
                return candidate
    raise FormulaEvidenceError("resources_json_missing")


def _score_record(
    record: dict[str, Any],
    query_terms: list[str],
    symbol_terms: set[str],
    preferred_doc: str,
) -> tuple[float, int, int]:
    record_symbols = record["symbol_tokens"]
    symbol_hits = len(symbol_terms & record_symbols)
    search_text = record["search_text"]
    query_hits = 0
    for term in query_terms[:90]:
        if len(term) < 3 or term in STOPWORDS:
            continue
        if term in search_text:
            query_hits += 1
    formula = record["formula"]
    formula_bonus = 1.5 if any(marker in formula for marker in ("=", "\\frac", "\\sqrt", "\\int", "\\sum")) else 0.0
    doc_bonus = 1.0 if record["doc_id"] == preferred_doc else 0.0
    short_penalty = 1.5 if len(formula) < 20 else 0.0
    score = (4.5 * symbol_hits) + min(query_hits, 14) + formula_bonus + doc_bonus - short_penalty
    if symbol_hits == 0 and query_hits < 4:
        return 0.0, symbol_hits, query_hits
    return score, symbol_hits, query_hits


def _passes_symbol_gate(retrieval_info: dict[str, Any]) -> bool:
    symbol_count = int(retrieval_info.get("symbol_count") or 0)
    symbol_hits = int(retrieval_info.get("symbol_hits") or 0)
    symbol_overlap = float(retrieval_info.get("symbol_overlap") or 0.0)
    top_score = float(retrieval_info.get("top_score") or 0.0)
    if symbol_count <= 1:
        return symbol_hits >= 1 and top_score >= MIN_SINGLE_SYMBOL_SCORE
    return symbol_hits >= MIN_SYMBOL_HITS or symbol_overlap >= MIN_SYMBOL_OVERLAP


def _build_query_terms(item: dict[str, Any], question: str, topic_profile: str | None) -> list[str]:
    pieces = [
        str(item.get("topic") or ""),
        str(item.get("answer_type") or ""),
        question,
        str(item.get("symbol") or ""),
    ]
    terms = _tokenize(" ".join(pieces))
    expanded = list(terms)
    lower_text = " ".join(terms).lower()
    for key, values in QUERY_EXPANSIONS.items():
        if key in lower_text:
            expanded.extend(values)
    if topic_profile and topic_profile in TOPIC_PROFILES:
        expanded.extend(TOPIC_PROFILES[topic_profile]["keywords"])

    result: list[str] = []
    seen: set[str] = set()
    for term in expanded:
        cleaned = str(term).strip().lower()
        if not cleaned or cleaned in STOPWORDS or len(cleaned) < 2:
            continue
        if cleaned in seen:
            continue
        seen.add(cleaned)
        result.append(cleaned)
        if len(result) >= 90:
            break
    return result


def _problem_symbol_tokens(item: dict[str, Any], question: str) -> set[str]:
    symbol_text = str(item.get("symbol") or "")
    tokens = set()
    for source in (symbol_text, question):
        segments = _math_segments(source)
        for segment in segments:
            tokens.update(_extract_symbol_tokens(segment))
    symbol_prefixes = []
    for line in symbol_text.splitlines():
        if ":" in line:
            symbol_prefixes.append(line.split(":", 1)[0])
    query_like = {
        token
        for token in _tokenize(" ".join(symbol_prefixes))
        if len(token) > 1 and token not in STOPWORDS and not token.isdigit()
    }
    tokens.update(query_like)
    return tokens


def _target_symbol_mismatch(
    item: dict[str, Any],
    question: str,
    target_quantity: str,
    formula_slots: list[dict[str, str]],
    final_answer: str,
) -> bool:
    answer_type = str(item.get("answer_type") or "").strip().lower()
    if answer_type == "numeric":
        return False
    targets = _target_symbols(item, question)
    if not targets:
        return False
    solution_text = " ".join(
        [
            target_quantity,
            final_answer,
            " ".join(slot.get("formula", "") for slot in formula_slots),
            " ".join(slot.get("name", "") for slot in formula_slots),
        ]
    )
    solution_symbols = _extract_symbol_tokens(solution_text)
    return not bool(targets & solution_symbols)


def _target_symbols(item: dict[str, Any], question: str) -> set[str]:
    symbol_text = str(item.get("symbol") or "")
    first_symbol = ""
    for line in symbol_text.splitlines():
        if ":" in line:
            first_symbol = line.split(":", 1)[0]
            break
    targets = _extract_symbol_tokens(first_symbol)
    target_phrases = []
    for match in re.finditer(
        r"(?:find|calculate|determine|derive|obtain|express|evaluate)[^.?!;:]{0,160}",
        question,
        flags=re.IGNORECASE,
    ):
        target_phrases.append(match.group(0))
    if target_phrases:
        phrase_symbols: set[str] = set()
        for phrase in target_phrases[:2]:
            if _math_segments(phrase):
                phrase_symbols.update(_extract_symbol_tokens(phrase))
        if phrase_symbols:
            targets = phrase_symbols
    return targets


def _extract_symbol_tokens(text: str) -> set[str]:
    segments = _math_segments(text)
    if not segments:
        segments = [text]
    tokens: set[str] = set()
    for segment in segments:
        cleaned = re.sub(
            r"\\(?:mathrm|mathbf|boldsymbol|mathcal|mathscr|operatorname)\{([^{}]+)\}",
            r"\1",
            segment,
        )
        for command in re.findall(r"\\([A-Za-z]+)", cleaned):
            lowered = command.lower()
            if lowered not in LATEX_COMMAND_SKIP:
                tokens.add(lowered)
        no_commands = re.sub(r"\\[A-Za-z]+", " ", cleaned)
        no_commands = no_commands.replace("{", " ").replace("}", " ")
        for base, sub in re.findall(r"([A-Za-z])\s*_\s*([A-Za-z0-9]+)", no_commands):
            tokens.add(f"{base.lower()}_{sub.lower()}")
        for ident in re.findall(r"[A-Za-z][A-Za-z0-9_]*", no_commands):
            lowered = ident.lower().strip("_")
            if not lowered or lowered in SYMBOL_WORD_SKIP:
                continue
            if len(lowered) == 1 and lowered not in SINGLE_SYMBOLS:
                continue
            tokens.add(lowered)
    return tokens


def _math_segments(text: str) -> list[str]:
    segments = re.findall(r"\$\$?(.*?)\$\$?", text or "", flags=re.DOTALL)
    segments.extend(re.findall(r"\\\[(.*?)\\\]", text or "", flags=re.DOTALL))
    segments.extend(re.findall(r"\\begin\{(?:equation\*?|align\*?|gather\*?)\}(.*?)\\end", text or "", flags=re.DOTALL))
    if segments:
        return segments
    symbol_lines = []
    for line in (text or "").splitlines():
        if ":" in line and ("$" in line or "\\" in line):
            symbol_lines.append(line.split(":", 1)[0])
    return symbol_lines


def _has_formula_relation_cue(answer_type: str, text: str) -> bool:
    if any(cue in text for cue in FORMULA_CUES):
        return True
    return answer_type in {"expression", "equation"} and ("$" in text or "\\" in text)


def _has_formula_relation(formula: str, context: str) -> bool:
    if not formula.strip():
        return False
    if any(marker in formula for marker in FORMULA_RELATION_MARKERS):
        return True
    if len(formula) >= 28 and any(marker in context[:500] for marker in FORMULA_RELATION_MARKERS):
        return True
    return False


def _clean_formula_slots(
    value: Any,
    source_map: dict[str, dict[str, Any]],
    formula_map: dict[str, dict[str, Any]],
) -> list[dict[str, str]]:
    if not isinstance(value, list):
        return []
    result = []
    for slot in value:
        if not isinstance(slot, dict):
            continue
        source_id = str(slot.get("source_id") or "").strip()
        formula = str(slot.get("formula") or "").strip()
        name = str(slot.get("name") or "formula").strip()
        if source_id not in source_map or not formula:
            continue
        formula_id = str(slot.get("formula_id") or source_map[source_id]["formula_id"]).strip()
        if formula_id not in formula_map:
            raise FormulaEvidenceError(f"unsupported_formula_id:{formula_id}")
        source_entry = source_map[source_id]
        formula_entry = formula_map[formula_id]
        if formula_entry.get("source_id") != source_id or formula_id != source_entry["formula_id"]:
            raise FormulaEvidenceError(f"formula_source_mismatch:{formula_id}")
        result.append(
            {
                "name": name,
                "formula": formula,
                "source_id": source_id,
                "formula_id": formula_id,
            }
        )
    return result


def _requires_numeric_validation(item: dict[str, Any], solution: dict[str, Any]) -> bool:
    answer_type = str(item.get("answer_type") or "").strip().lower()
    return answer_type == "numeric" or bool(str(solution.get("safe_expression") or "").strip())


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    result = []
    for item in value:
        text = str(item or "").strip()
        if text:
            result.append(text)
    return result


def _first_answer(result: dict[str, Any]) -> str:
    answers = result.get("answers") or []
    if not answers or not str(answers[0]).strip():
        raise FormulaEvidenceError("empty_model_response")
    return str(answers[0]).strip()


def _extract_json_object(text: str, missing_reason: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    if start < 0:
        raise FormulaEvidenceError(missing_reason)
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
                    raise FormulaEvidenceError(f"malformed_json:{exc.msg}") from exc
                if not isinstance(data, dict):
                    raise FormulaEvidenceError("json_not_object")
                return data
    raise FormulaEvidenceError("json_object_unclosed")


def _coerce_float(value: Any) -> float:
    if isinstance(value, bool):
        raise FormulaEvidenceError("boolean_numeric_value")
    if isinstance(value, (int, float)):
        result = float(value)
    elif isinstance(value, str):
        text = value.strip().replace(",", "")
        text = text.replace("$", "").replace("\\,", "")
        text = re.sub(r"\\mathrm\{[^{}]*\}", "", text)
        text = text.replace("%", "")
        text = re.sub(r"\s+", "", text)
        sci = re.fullmatch(
            r"([-+]?(?:\d+\.\d*|\.\d+|\d+))(?:\\times|x|\*)10\^\{?([-+]?\d+)\}?",
            text,
        )
        if sci:
            result = float(sci.group(1)) * (10 ** int(sci.group(2)))
        else:
            match = JSON_NUMBER_PATTERN.fullmatch(text)
            if not match:
                raise FormulaEvidenceError(f"non_numeric_value:{value}")
            result = float(text)
    else:
        raise FormulaEvidenceError(f"non_numeric_value:{value}")
    if not math.isfinite(result):
        raise FormulaEvidenceError("non_finite_numeric_value")
    return result


def _sanitize_identifier(name: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z_]+", "_", name.strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    if cleaned and cleaned[0].isdigit():
        cleaned = "v_" + cleaned
    return cleaned


def _tokenize(text: str) -> list[str]:
    return [match.group(0).lower() for match in TOKEN_PATTERN.finditer(text or "")]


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


def _contains_unclear_marker(text: str) -> bool:
    lower = text.lower()
    return any(marker in lower for marker in UNCLEAR_MARKERS)


def _dedupe_key(record: dict[str, Any]) -> str:
    return re.sub(r"\s+", " ", record["formula"] + " " + record["context"][:160]).strip().lower()


def _clean_space(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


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
