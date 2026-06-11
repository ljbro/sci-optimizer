"""Source-grounded helper for semiconductor textbook-style items."""

from __future__ import annotations

import json
import math
import pickle
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from numeric_solver import safe_eval_expression
from physics_constants import numeric_namespace


EVIDENCE_SELECTION_SYSTEM_PROMPT = """You select textbook evidence for a semiconductor physics problem.
Return exactly one JSON object and no markdown.

Your task:
1. Decide whether the retrieved snippets contain enough evidence to solve the requested target.
2. Select only source_id values from the snippets supplied by the user.
3. Extract formula slots and constants explicitly supported by those selected sources.
4. If evidence is missing, conflicting, or not semiconductor-specific, set confidence="low" and use empty selected_evidence_ids.

JSON schema:
{
  "confidence": "high, medium, or low",
  "target_quantity": "requested target",
  "selected_evidence_ids": ["src_1"],
  "formula_slots": [{"name": "slot name", "formula": "source-backed formula", "source_id": "src_1"}],
  "constants": [{"name": "constant name", "value": "value if stated", "unit": "unit", "source_id": "src_1"}],
  "requires_numeric": true,
  "unit_notes": "unit system or conversion notes",
  "reason": "brief reason for the selection"
}
"""


SOLVE_SYSTEM_PROMPT = """You solve a semiconductor physics problem using only selected textbook evidence.
Return exactly one JSON object and no markdown.

Rules:
1. Use only the problem statement, provided symbols, and the selected evidence snippets.
2. Every formula or material constant used must be supported by a selected source_id.
3. If the selected evidence does not support the requested target, set confidence="low" and leave final_answer empty.
4. For numeric results, provide a Python-safe arithmetic expression using numeric givens/constants. Use ** for powers and no units in the expression.
5. The final_answer must be a concise solution with <think>...</think> reasoning and a final LaTeX \\boxed{} answer.

JSON schema:
{
  "confidence": "high, medium, or low",
  "grounded_evidence_ids": ["src_1"],
  "formula_slots": [{"name": "slot name", "formula": "formula", "source_id": "src_1"}],
  "constants_used": [{"name": "constant name", "value": "numeric value if used", "unit": "unit", "source_id": "src_1"}],
  "givens": [{"name": "ascii_identifier", "value": 1.23, "unit": "converted unit", "source": "problem or source_id"}],
  "safe_expression": "Python-safe arithmetic expression, required for numeric answers",
  "expected_unit": "unit of the result",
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
    "p+ n",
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
MISSING_DOMAIN_TERMS = (
    "donor ionization",
    "acceptor concentration",
    "ionization energy",
    "mott criterion",
    "adjacent impurity",
    "surface recombination",
    "barrier capacitance",
    "relationship curve",
    "reverse voltage",
    "depletion layer",
    "built-in",
    "weak degeneracy",
    "capture cross-section",
    "thermoelectric power factor",
    "peltier coefficient",
    "long-wavelength acoustic",
    "percentage contribution",
)
CALCULATION_CUES = (
    "calculate",
    "compute",
    "estimate",
    "determine",
    "find",
    "try to find",
    "relationship curve",
    "tabulated",
    "\\begin{tabular",
)
QUERY_EXPANSIONS = {
    "donor": ["施主", "杂质", "电离能"],
    "acceptor": ["受主", "杂质", "电离能"],
    "ionization": ["电离能"],
    "impurity": ["杂质"],
    "mobility": ["迁移率"],
    "resistivity": ["电阻率"],
    "conductivity": ["电导率"],
    "junction": ["pn结", "结"],
    "capacitance": ["势垒电容", "电容"],
    "barrier": ["势垒"],
    "depletion": ["耗尽层", "势垒区"],
    "surface": ["表面"],
    "recombination": ["复合"],
    "thermoelectric": ["热电"],
    "peltier": ["珀耳帖"],
    "seebeck": ["塞贝克"],
    "acoustic": ["声学声子"],
    "phonon": ["声子"],
    "gaas": ["GaAs"],
    "gap": ["GaP"],
    "algaas": ["AlGaAs"],
}
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_+./-]+|[\u4e00-\u9fff]+")
NUMBER_PATTERN = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")
_INDEX_LOCK = threading.Lock()
_INDEX_CACHE: dict[str, Any] | None = None


@dataclass(frozen=True)
class Activation:
    active: bool
    reason: str
    query_terms: list[str]


class SemiconductorEvidenceError(Exception):
    pass


def default_metadata(
    activation_reason: str = "not_activated",
    fallback_reason: str | None = None,
    baseline_path_used: bool = True,
) -> dict[str, Any]:
    return {
        "activated": False,
        "activation_reason": activation_reason,
        "route_reason": activation_reason,
        "helper_used": False,
        "status": "not_activated",
        "query_terms": [],
        "top_sources": [],
        "top_source_ids": [],
        "selected_evidence_ids": [],
        "formula_slots": [],
        "constants": [],
        "evidence_confidence": None,
        "safe_expression": None,
        "computed_value": None,
        "fallback_reason": fallback_reason,
        "baseline_path_used": baseline_path_used,
    }


def run_semiconductor_evidence_solver(
    args: Any,
    api_config: dict[str, Any],
    item: dict[str, Any],
    question: str,
    full_input: str,
    numeric_metadata: dict[str, Any] | None,
    chat_callback: Any,
) -> dict[str, Any]:
    activation = should_activate_semiconductor_solver(item, question, numeric_metadata)
    metadata = default_metadata(activation.reason)
    metadata["query_terms"] = activation.query_terms
    if not activation.active:
        return {"ok": False, "fallback_reason": activation.reason, "metadata": metadata}

    metadata.update(
        {
            "activated": True,
            "status": "activated",
            "route_reason": activation.reason,
        }
    )

    try:
        evidence = retrieve_evidence(activation.query_terms)
        if not evidence:
            raise SemiconductorEvidenceError("retrieval_empty")
        metadata["top_sources"] = [
            {
                "source_id": entry["source_id"],
                "chunk_id": entry["chunk_id"],
                "doc_id": entry["doc_id"],
                "title": entry["title"],
                "score": entry["score"],
            }
            for entry in evidence
        ]
        metadata["top_source_ids"] = [entry["source_id"] for entry in evidence]

        selection_result = _call_evidence_selector(
            args,
            api_config,
            item,
            question,
            full_input,
            evidence,
            chat_callback,
        )
        selection_text = _first_answer(selection_result)
        selection = _extract_json_object(selection_text, "selection_json_missing")
        selected_ids = _validate_selection(selection, evidence)
        metadata.update(
            {
                "selected_evidence_ids": selected_ids,
                "formula_slots": _clean_formula_slots(selection.get("formula_slots"), selected_ids),
                "constants": _clean_constants(selection.get("constants"), selected_ids),
                "evidence_confidence": str(selection.get("confidence") or "").strip().lower(),
            }
        )

        selected_evidence = [entry for entry in evidence if entry["source_id"] in selected_ids]
        solve_result = _call_solver(
            args,
            api_config,
            item,
            question,
            full_input,
            selection,
            selected_evidence,
            chat_callback,
        )
        solve_text = _first_answer(solve_result)
        solution = _extract_json_object(solve_text, "solution_json_missing")
        final_answer = _validate_solution(solution, selected_ids, item)

        numeric_value = None
        safe_expression = str(solution.get("safe_expression") or "").strip()
        if _requires_numeric_validation(item, selection, solution):
            numeric_value = _validate_numeric_solution(solution)
            metadata["computed_value"] = _format_number(numeric_value)
            metadata["safe_expression"] = safe_expression
        elif safe_expression:
            metadata["safe_expression"] = safe_expression

        metadata.update(
            {
                "helper_used": True,
                "status": "used",
                "fallback_reason": None,
                "baseline_path_used": False,
                "formula_slots": _clean_formula_slots(solution.get("formula_slots"), selected_ids)
                or metadata["formula_slots"],
                "constants": _clean_constants(solution.get("constants_used"), selected_ids)
                or metadata["constants"],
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
                "raw_responses": [
                    selection_result.get("raw_response"),
                    solve_result.get("raw_response"),
                ],
                "request": {
                    "model": getattr(args, "model", None),
                    "temperature": 0.0,
                    "top_p": getattr(args, "top_p", None),
                    "max_tokens": {
                        "evidence_selection": selection_result.get("request", {}).get("max_tokens"),
                        "solve": solve_result.get("request", {}).get("max_tokens"),
                    },
                    "semiconductor_evidence_solver": True,
                },
                "endpoint": solve_result.get("endpoint") or selection_result.get("endpoint"),
                "attempts": (selection_result.get("attempts") or 0) + (solve_result.get("attempts") or 0),
                "errors": (selection_result.get("errors") or []) + (solve_result.get("errors") or []),
                "semiconductor_evidence": metadata,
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


def should_activate_semiconductor_solver(
    item: dict[str, Any],
    question: str,
    numeric_metadata: dict[str, Any] | None,
) -> Activation:
    answer_type = str(item.get("answer_type") or "").strip().lower()
    if answer_type in {"tuple", "interval"}:
        return Activation(False, "protected_tuple_interval", [])

    text = _combined_text(item, question)
    topic = str(item.get("topic") or "").strip().lower()
    matched_terms = _matched_terms(text, SEMICONDUCTOR_TERMS)
    matched_strong = _matched_terms(text, STRONG_MATERIAL_OR_DEVICE_TERMS)
    topic_semiconductor = topic == "semiconductors"
    strong_lexicon = bool(matched_strong) and len(matched_terms) >= 2
    if not topic_semiconductor and not strong_lexicon:
        return Activation(False, "not_semiconductor", _build_query_terms(item, question, matched_terms))

    query_terms = _build_query_terms(item, question, matched_terms)
    if answer_type == "numeric":
        if not numeric_metadata:
            return Activation(False, "numeric_metadata_missing", query_terms)
        if numeric_metadata.get("numeric_solver_used"):
            return Activation(False, "numeric_solver_success", query_terms)
        fallback_reason = str(numeric_metadata.get("fallback_reason") or "").strip()
        activation_reason = str(numeric_metadata.get("activation_reason") or "").strip()
        if not fallback_reason or activation_reason == "not_activated":
            return Activation(False, "numeric_solver_not_fallback", query_terms)
        return Activation(True, f"numeric_solver_fallback:{fallback_reason}", query_terms)

    if not _has_missing_domain_evidence_cue(item, text, matched_terms):
        return Activation(False, "missing_domain_cues_absent", query_terms)
    return Activation(True, "nonnumeric_semiconductor_domain_cue", query_terms)


def retrieve_evidence(query_terms: list[str], top_n: int = 8) -> list[dict[str, Any]]:
    index = _load_index()
    bm25 = index["bm25"]
    chunks = index["chunks"]
    domain_indices = index["domain_indices"]
    tokens = _tokenize(" ".join(query_terms))
    if not tokens:
        raise SemiconductorEvidenceError("empty_query")
    scores = bm25.get_scores(tokens)

    ranked_indices = sorted(domain_indices, key=lambda idx: scores[idx], reverse=True)
    selected: list[int] = []
    seen_text: set[str] = set()
    for idx in ranked_indices:
        if float(scores[idx]) <= 0 and selected:
            break
        text_key = _snippet_text(chunks[idx])[:200]
        if text_key in seen_text:
            continue
        seen_text.add(text_key)
        selected.append(idx)
        if len(selected) >= top_n:
            break

    if len(selected) < min(4, top_n):
        all_ranked = sorted(range(len(chunks)), key=lambda idx: scores[idx], reverse=True)
        for idx in all_ranked:
            if idx in selected:
                continue
            chunk = chunks[idx]
            if chunk.get("doc_id") not in DOMAIN_DOC_IDS and float(scores[idx]) < 8.0:
                continue
            selected.append(idx)
            if len(selected) >= top_n:
                break

    evidence = []
    for rank, idx in enumerate(selected, start=1):
        chunk = chunks[idx]
        text = _snippet_text(chunk)
        if not text:
            continue
        evidence.append(
            {
                "source_id": f"src_{rank}",
                "chunk_id": f"{chunk.get('doc_id', 'unknown')}:{chunk.get('type', 'chunk')}:{idx}",
                "doc_id": str(chunk.get("doc_id") or ""),
                "title": str(chunk.get("title") or ""),
                "type": str(chunk.get("type") or ""),
                "score": round(float(scores[idx]), 4),
                "text": text[:1400],
            }
        )
    return evidence


def _call_evidence_selector(
    args: Any,
    api_config: dict[str, Any],
    item: dict[str, Any],
    question: str,
    full_input: str,
    evidence: list[dict[str, Any]],
    chat_callback: Any,
) -> dict[str, Any]:
    user_prompt = {
        "question": question,
        "full_input": full_input,
        "answer_type": item.get("answer_type"),
        "topic": item.get("topic"),
        "symbols": item.get("symbol") or "",
        "retrieved_snippets": [
            {
                "source_id": entry["source_id"],
                "title": entry["title"],
                "chunk_id": entry["chunk_id"],
                "text": entry["text"],
            }
            for entry in evidence
        ],
    }
    messages = [
        {"role": "system", "content": EVIDENCE_SELECTION_SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(user_prompt, ensure_ascii=False, indent=2)},
    ]
    return chat_callback(args, api_config, messages, max_tokens=4096, temperature=0.0)


def _call_solver(
    args: Any,
    api_config: dict[str, Any],
    item: dict[str, Any],
    question: str,
    full_input: str,
    selection: dict[str, Any],
    selected_evidence: list[dict[str, Any]],
    chat_callback: Any,
) -> dict[str, Any]:
    user_prompt = {
        "question": question,
        "full_input": full_input,
        "answer_type": item.get("answer_type"),
        "topic": item.get("topic"),
        "symbols": item.get("symbol") or "",
        "evidence_selection": selection,
        "selected_snippets": [
            {
                "source_id": entry["source_id"],
                "title": entry["title"],
                "chunk_id": entry["chunk_id"],
                "text": entry["text"],
            }
            for entry in selected_evidence
        ],
    }
    messages = [
        {"role": "system", "content": SOLVE_SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(user_prompt, ensure_ascii=False, indent=2)},
    ]
    return chat_callback(args, api_config, messages, max_tokens=4096, temperature=0.0)


def _validate_selection(selection: dict[str, Any], evidence: list[dict[str, Any]]) -> list[str]:
    confidence = str(selection.get("confidence") or "").strip().lower()
    if confidence in LOW_CONFIDENCE:
        raise SemiconductorEvidenceError("selection_low_confidence")
    valid_ids = {entry["source_id"] for entry in evidence}
    selected_ids = _string_list(selection.get("selected_evidence_ids"))
    if not selected_ids:
        raise SemiconductorEvidenceError("selection_missing_source_ids")
    unknown_ids = sorted(source_id for source_id in selected_ids if source_id not in valid_ids)
    if unknown_ids:
        raise SemiconductorEvidenceError(f"selection_unknown_source_ids:{','.join(unknown_ids)}")
    formula_slots = _clean_formula_slots(selection.get("formula_slots"), selected_ids)
    if not formula_slots:
        raise SemiconductorEvidenceError("selection_missing_formula_slots")
    return selected_ids


def _validate_solution(solution: dict[str, Any], selected_ids: list[str], item: dict[str, Any]) -> str:
    confidence = str(solution.get("confidence") or "").strip().lower()
    if confidence in LOW_CONFIDENCE:
        raise SemiconductorEvidenceError("solution_low_confidence")
    grounded_ids = _string_list(solution.get("grounded_evidence_ids"))
    if not grounded_ids:
        raise SemiconductorEvidenceError("solution_missing_grounded_ids")
    invalid_ids = sorted(source_id for source_id in grounded_ids if source_id not in selected_ids)
    if invalid_ids:
        raise SemiconductorEvidenceError(f"solution_ungrounded_ids:{','.join(invalid_ids)}")
    if not _clean_formula_slots(solution.get("formula_slots"), selected_ids):
        raise SemiconductorEvidenceError("solution_missing_formula_slots")
    final_answer = str(solution.get("final_answer") or "").strip()
    if not final_answer:
        raise SemiconductorEvidenceError("solution_empty_answer")
    if "\\boxed" not in final_answer:
        raise SemiconductorEvidenceError("solution_missing_boxed_answer")
    if _contains_unclear_marker(final_answer):
        raise SemiconductorEvidenceError("solution_answer_unclear")
    answer_type = str(item.get("answer_type") or "").strip().lower()
    if answer_type == "numeric" and not NUMBER_PATTERN.search(final_answer):
        raise SemiconductorEvidenceError("numeric_answer_has_no_number")
    return final_answer


def _validate_numeric_solution(solution: dict[str, Any]) -> float:
    expression = str(solution.get("safe_expression") or "").strip()
    if not expression:
        raise SemiconductorEvidenceError("numeric_missing_safe_expression")
    if not str(solution.get("expected_unit") or "").strip():
        raise SemiconductorEvidenceError("numeric_missing_expected_unit")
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
        if not name or name in namespace:
            continue
        value = constant.get("value")
        if value in (None, ""):
            continue
        namespace[name] = _coerce_float(value)
    computed_value, _names_used = safe_eval_expression(expression, namespace)
    if not math.isfinite(computed_value):
        raise SemiconductorEvidenceError("numeric_non_finite_result")
    claimed = solution.get("computed_value")
    if claimed not in (None, ""):
        try:
            claimed_value = _coerce_float(claimed)
        except SemiconductorEvidenceError:
            claimed_value = None
        if claimed_value is not None:
            scale = max(1.0, abs(computed_value), abs(claimed_value))
            if abs(computed_value - claimed_value) / scale > 1e-4:
                raise SemiconductorEvidenceError("numeric_claim_mismatch")
    return computed_value


def _requires_numeric_validation(
    item: dict[str, Any],
    selection: dict[str, Any],
    solution: dict[str, Any],
) -> bool:
    answer_type = str(item.get("answer_type") or "").strip().lower()
    return (
        answer_type == "numeric"
        or selection.get("requires_numeric") is True
        or bool(str(solution.get("safe_expression") or "").strip())
    )


def _load_index() -> dict[str, Any]:
    global _INDEX_CACHE
    if _INDEX_CACHE is not None:
        return _INDEX_CACHE
    with _INDEX_LOCK:
        if _INDEX_CACHE is not None:
            return _INDEX_CACHE
        resources_path = _find_public_resources()
        with resources_path.open(encoding="utf-8") as f:
            resources = json.load(f)
        current_index = (resources.get("rag") or {}).get("current_index")
        if not current_index:
            raise SemiconductorEvidenceError("resources_missing_current_index")
        repo_root = resources_path.parents[3]
        index_root = (repo_root / current_index).resolve()
        bm25_path = index_root / "bm25_corpus.pkl"
        if not bm25_path.exists():
            raise SemiconductorEvidenceError("bm25_corpus_missing")
        with bm25_path.open("rb") as f:
            payload = pickle.load(f)
        bm25 = payload.get("bm25")
        chunks = payload.get("chunks")
        if bm25 is None or not isinstance(chunks, list):
            raise SemiconductorEvidenceError("bm25_payload_invalid")
        domain_indices = [
            index
            for index, chunk in enumerate(chunks)
            if isinstance(chunk, dict) and chunk.get("doc_id") in DOMAIN_DOC_IDS
        ]
        if not domain_indices:
            raise SemiconductorEvidenceError("domain_chunks_missing")
        _INDEX_CACHE = {
            "bm25": bm25,
            "chunks": chunks,
            "domain_indices": domain_indices,
        }
        return _INDEX_CACHE


def _find_public_resources() -> Path:
    relative = Path("workspace/public_context/current/resources.json")
    starts = [Path.cwd().resolve(), Path(__file__).resolve().parent]
    for start in starts:
        for parent in (start, *start.parents):
            candidate = parent / relative
            if candidate.exists():
                return candidate
    raise SemiconductorEvidenceError("resources_json_missing")


def _build_query_terms(item: dict[str, Any], question: str, matched_terms: list[str]) -> list[str]:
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
    expanded.extend(matched_terms)
    expanded.extend(["半导体", "公式"])
    result: list[str] = []
    seen: set[str] = set()
    for term in expanded:
        cleaned = str(term).strip()
        if not cleaned:
            continue
        lowered = cleaned.lower()
        if lowered in seen:
            continue
        seen.add(lowered)
        result.append(cleaned)
        if len(result) >= 80:
            break
    return result


def _has_missing_domain_evidence_cue(
    item: dict[str, Any],
    text: str,
    matched_terms: list[str],
) -> bool:
    symbol_text = str(item.get("symbol") or "").strip()
    if any(term in text for term in MISSING_DOMAIN_TERMS):
        return True
    if "\\begin{tabular" in text or "relationship curve" in text:
        return True
    if len(symbol_text) < 32 and matched_terms:
        return True
    has_calc = any(cue in text for cue in CALCULATION_CUES)
    return has_calc and len(matched_terms) >= 2


def _matched_terms(text: str, terms: tuple[str, ...]) -> list[str]:
    return [term for term in terms if term in text]


def _combined_text(item: dict[str, Any], question: str) -> str:
    return " ".join(
        str(part or "")
        for part in (
            item.get("context"),
            item.get("question"),
            item.get("symbol"),
            item.get("topic"),
            question,
        )
    ).lower()


def _tokenize(text: str) -> list[str]:
    return [match.group(0).lower() for match in TOKEN_PATTERN.finditer(text or "")]


def _snippet_text(chunk: dict[str, Any]) -> str:
    text = chunk.get("text") or chunk.get("context") or ""
    return re.sub(r"\s+", " ", str(text)).strip()


def _first_answer(result: dict[str, Any]) -> str:
    answers = result.get("answers") or []
    if not answers or not str(answers[0]).strip():
        raise SemiconductorEvidenceError("empty_model_response")
    return str(answers[0]).strip()


def _extract_json_object(text: str, missing_reason: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    if start < 0:
        raise SemiconductorEvidenceError(missing_reason)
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
                    raise SemiconductorEvidenceError(f"invalid_json:{exc.msg}") from exc
                if not isinstance(data, dict):
                    raise SemiconductorEvidenceError("json_not_object")
                return data
    raise SemiconductorEvidenceError("json_object_unclosed")


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    result = []
    for item in value:
        text = str(item or "").strip()
        if text:
            result.append(text)
    return result


def _clean_formula_slots(value: Any, allowed_ids: list[str]) -> list[dict[str, str]]:
    if not isinstance(value, list):
        return []
    allowed = set(allowed_ids)
    result = []
    for slot in value:
        if not isinstance(slot, dict):
            continue
        source_id = str(slot.get("source_id") or "").strip()
        formula = str(slot.get("formula") or "").strip()
        name = str(slot.get("name") or "formula").strip()
        if source_id not in allowed or not formula:
            continue
        result.append({"name": name, "formula": formula, "source_id": source_id})
    return result


def _clean_constants(value: Any, allowed_ids: list[str]) -> list[dict[str, str]]:
    if not isinstance(value, list):
        return []
    allowed = set(allowed_ids)
    result = []
    for constant in value:
        if not isinstance(constant, dict):
            continue
        source_id = str(constant.get("source_id") or "").strip()
        name = str(constant.get("name") or "").strip()
        if source_id not in allowed or not name:
            continue
        result.append(
            {
                "name": name,
                "value": str(constant.get("value") or "").strip(),
                "unit": str(constant.get("unit") or "").strip(),
                "source_id": source_id,
            }
        )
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
        raise SemiconductorEvidenceError("boolean_numeric_value")
    if isinstance(value, (int, float)):
        result = float(value)
    elif isinstance(value, str):
        text = value.strip().replace(",", "")
        if not re.fullmatch(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?", text):
            raise SemiconductorEvidenceError(f"non_numeric_value:{value}")
        result = float(text)
    else:
        raise SemiconductorEvidenceError(f"non_numeric_value:{value}")
    if not math.isfinite(result):
        raise SemiconductorEvidenceError("non_finite_value")
    return result


def _format_number(value: float) -> str:
    return f"{value:.12g}"


def _fallback_reason(exc: Exception) -> str:
    text = str(exc).strip() or exc.__class__.__name__
    text = re.sub(r"\s+", "_", text)
    return text[:200]
