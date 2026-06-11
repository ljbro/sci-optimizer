"""Dense formula-chunk backoff for low-confidence formula evidence cases."""

from __future__ import annotations

import heapq
import json
import math
import re
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from formula_evidence_solver import (
    FORMULA_CUES,
    FORMULA_RELATION_MARKERS,
    LOW_CONFIDENCE,
    STOPWORDS,
    TOPIC_PROFILES,
    FormulaEvidenceError,
    _extract_symbol_tokens,
    _has_formula_relation,
    _problem_symbol_tokens,
    _target_symbol_mismatch,
    _truncate,
    _validate_solution,
    choose_topic_profile,
)


SOLVE_SYSTEM_PROMPT = """You solve a physics problem using only dense-retrieved formula evidence.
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


SUPPORTED_ANSWER_TYPES = {"expression", "equation", "numeric"}
PROTECTED_ANSWER_TYPES = {"tuple", "interval"}
DIRECT_FALLBACK_REASONS = {
    "solution_low_confidence",
    "low_symbol_overlap",
    "symbol_terms_empty",
    "unsupported_topic_profile",
    "target_symbol_mismatch",
}
FORMULA_LIKE_FAILURE_MARKERS = (
    "non_numeric_value",
    "unknown_name",
)
NUMERIC_FORMULA_CUES = FORMULA_CUES + (
    "unit",
    "units",
    "ev",
    "cm",
    "calculate",
    "compute",
    "estimate",
    "determine",
    "evaluate",
)
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_+./-]+|[\u4e00-\u9fff]+")
FIND_TARGET_PATTERN = re.compile(
    r"(?:find|calculate|determine|derive|obtain|express|evaluate|estimate|show)[^.?!;:]{0,180}",
    flags=re.IGNORECASE,
)
TOP_LEXICAL_POOL = 360
TOP_DENSE_POOL = 96
TOP_EVIDENCE = 8
MIN_DENSE_SCORE = 0.12

_INDEX_LOCK = threading.Lock()
_MODEL_LOCK = threading.Lock()
_ENCODE_LOCK = threading.Lock()
_FORMULA_INDEX_CACHE: dict[str, Any] | None = None
_MODEL_CACHE: Any | None = None


@dataclass(frozen=True)
class Activation:
    active: bool
    reason: str
    query_terms: list[str]
    topic_profile: str | None


class DenseFormulaBackoffError(Exception):
    pass


def default_metadata(
    activation_reason: str = "not_activated",
    fallback_reason: str | None = None,
    baseline_path_used: bool = True,
) -> dict[str, Any]:
    return {
        "activated": False,
        "activation_reason": activation_reason,
        "retrieval_mode": None,
        "topic_profile": None,
        "query_terms": [],
        "top_formula_ids": [],
        "dense_scores": [],
        "selected_formula_ids": [],
        "symbol_overlap": None,
        "target_quantity": None,
        "evidence_confidence": None,
        "helper_used": False,
        "fallback_reason": fallback_reason,
        "baseline_path_used": baseline_path_used,
        "status": "not_activated",
        "top_sources": [],
        "formula_slots": [],
        "safe_expression": None,
        "computed_value": None,
    }


def run_dense_formula_backoff_solver(
    args: Any,
    api_config: dict[str, Any],
    item: dict[str, Any],
    question: str,
    full_input: str,
    numeric_metadata: dict[str, Any] | None,
    formula_metadata: dict[str, Any] | None,
    chat_callback: Any,
) -> dict[str, Any]:
    activation = should_activate_dense_backoff(item, question, numeric_metadata, formula_metadata)
    metadata = default_metadata(activation.reason)
    metadata["query_terms"] = activation.query_terms
    metadata["topic_profile"] = activation.topic_profile
    if not activation.active:
        metadata["fallback_reason"] = activation.reason
        return {"ok": False, "fallback_reason": activation.reason, "metadata": metadata}

    metadata.update(
        {
            "activated": True,
            "status": "activated",
            "retrieval_mode": "lexical_pool_bge_m3_rerank",
        }
    )

    try:
        evidence, retrieval_info = retrieve_dense_formula_evidence(activation, item, question)
        metadata.update(
            {
                "top_sources": [
                    {
                        "source_id": entry["source_id"],
                        "formula_id": entry["formula_id"],
                        "doc_id": entry["doc_id"],
                        "title": entry["title"],
                        "score": entry["score"],
                        "dense_score": entry["dense_score"],
                        "symbol_hits": entry["symbol_hits"],
                        "query_hits": entry["query_hits"],
                        "target_hits": entry["target_hits"],
                    }
                    for entry in evidence
                ],
                "top_formula_ids": [entry["formula_id"] for entry in evidence],
                "dense_scores": [entry["dense_score"] for entry in evidence],
                "symbol_overlap": retrieval_info.get("symbol_overlap"),
            }
        )
        if not evidence:
            raise DenseFormulaBackoffError("retrieval_empty")
        _validate_retrieval_support(retrieval_info)

        solve_result = _call_dense_solver(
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
        solution = _extract_json_object(solution_text)
        validation = _validate_solution(solution, evidence, item, question)
        final_answer = validation["final_answer"]

        metadata.update(
            {
                "helper_used": True,
                "status": "used",
                "selected_formula_ids": validation["selected_formula_ids"],
                "formula_slots": validation["formula_slots"],
                "evidence_confidence": validation["confidence"],
                "target_quantity": validation.get("target_quantity"),
                "safe_expression": validation.get("safe_expression"),
                "computed_value": validation.get("computed_value"),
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
                        "dense_formula_backoff_solve": solve_result.get("request", {}).get("max_tokens"),
                    },
                    "dense_formula_backoff_solver": True,
                },
                "endpoint": solve_result.get("endpoint"),
                "attempts": solve_result.get("attempts") or 0,
                "errors": solve_result.get("errors") or [],
                "dense_formula_backoff": metadata,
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


def should_activate_dense_backoff(
    item: dict[str, Any],
    question: str,
    numeric_metadata: dict[str, Any] | None,
    formula_metadata: dict[str, Any] | None,
) -> Activation:
    answer_type = str(item.get("answer_type") or "").strip().lower()
    text = _combined_text(item, question)
    topic_profile = choose_topic_profile(str(item.get("topic") or ""), text)
    query_terms = _build_query_terms(item, question, formula_metadata, topic_profile)

    if answer_type in PROTECTED_ANSWER_TYPES:
        return Activation(False, "protected_tuple_interval", query_terms, topic_profile)
    if answer_type not in SUPPORTED_ANSWER_TYPES:
        return Activation(False, "unsupported_answer_type", query_terms, topic_profile)
    if numeric_metadata and numeric_metadata.get("numeric_solver_used"):
        return Activation(False, "numeric_solver_success", query_terms, topic_profile)
    if formula_metadata and formula_metadata.get("helper_used"):
        return Activation(False, "formula_evidence_success", query_terms, topic_profile)

    fallback_reason = str((formula_metadata or {}).get("fallback_reason") or "").strip().lower()
    status = str((formula_metadata or {}).get("status") or "").strip().lower()
    if not fallback_reason:
        return Activation(False, "formula_fallback_reason_missing", query_terms, topic_profile)
    if status not in {"fallback", "not_activated"}:
        return Activation(False, f"formula_status_not_fallback:{status}", query_terms, topic_profile)

    if fallback_reason in DIRECT_FALLBACK_REASONS:
        if answer_type == "numeric" and not _is_formula_like_numeric(text, formula_metadata):
            return Activation(False, "numeric_not_formula_like", query_terms, topic_profile)
        return Activation(True, f"formula_fallback:{fallback_reason}", query_terms, topic_profile)

    if any(marker in fallback_reason for marker in FORMULA_LIKE_FAILURE_MARKERS):
        if answer_type == "numeric" and not _is_formula_like_numeric(text, formula_metadata):
            return Activation(False, "numeric_not_formula_like", query_terms, topic_profile)
        return Activation(True, f"formula_like_failure:{fallback_reason}", query_terms, topic_profile)

    return Activation(False, f"unsupported_formula_fallback:{fallback_reason}", query_terms, topic_profile)


def retrieve_dense_formula_evidence(
    activation: Activation,
    item: dict[str, Any],
    question: str,
    top_n: int = TOP_EVIDENCE,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    index = _load_formula_index()
    model = _load_bge_model()
    records = index["records"]
    symbol_terms = _problem_symbol_tokens(item, question)
    target_terms = _target_terms(item, question)
    preferred_docs = _preferred_docs(activation.topic_profile)

    lexical_pool = _lexical_pool(records, activation.query_terms, symbol_terms, target_terms, preferred_docs)
    if not lexical_pool:
        raise DenseFormulaBackoffError("lexical_pool_empty")

    query_text = _dense_query_text(item, question, activation.query_terms)
    pool_records = [records[idx] for _score, idx, _symbol_hits, _query_hits, _target_hits in lexical_pool[:TOP_DENSE_POOL]]
    dense_scores = _dense_scores(model, query_text, pool_records)
    if len(dense_scores) != len(pool_records):
        raise DenseFormulaBackoffError("dense_score_count_mismatch")

    reranked: list[tuple[float, float, int, int, int, int]] = []
    for dense_score, row in zip(dense_scores, lexical_pool[:TOP_DENSE_POOL]):
        lexical_score, idx, symbol_hits, query_hits, target_hits = row
        record = records[idx]
        doc_bonus = 1.5 if record["doc_id"] in preferred_docs else 0.0
        relation_bonus = 0.75 if any(marker in record["formula"] for marker in FORMULA_RELATION_MARKERS) else 0.0
        final_score = (20.0 * dense_score) + lexical_score + doc_bonus + relation_bonus
        reranked.append((final_score, dense_score, idx, symbol_hits, query_hits, target_hits))
    reranked.sort(reverse=True, key=lambda row: (row[0], row[1], row[3], row[4], row[5]))

    selected = []
    seen: set[str] = set()
    max_symbol_hits = 0
    max_target_hits = 0
    max_symbol_overlap = 0.0
    top_dense_score = float(reranked[0][1]) if reranked else 0.0
    for final_score, dense_score, idx, symbol_hits, query_hits, target_hits in reranked:
        record = records[idx]
        key = _dedupe_key(record)
        if key in seen:
            continue
        seen.add(key)
        denominator = max(1, min(len(symbol_terms), 12))
        overlap = symbol_hits / denominator if symbol_terms else 0.0
        max_symbol_hits = max(max_symbol_hits, symbol_hits)
        max_target_hits = max(max_target_hits, target_hits)
        max_symbol_overlap = max(max_symbol_overlap, overlap)
        selected.append(
            {
                "source_id": f"src_{len(selected) + 1}",
                "formula_id": record["formula_id"],
                "doc_id": record["doc_id"],
                "title": record["title"],
                "score": round(float(final_score), 4),
                "dense_score": round(float(dense_score), 4),
                "symbol_hits": symbol_hits,
                "query_hits": query_hits,
                "target_hits": target_hits,
                "symbol_overlap": round(float(overlap), 4),
                "formula": record["formula"],
                "context": record["context"],
            }
        )
        if len(selected) >= top_n:
            break

    return selected, {
        "symbol_overlap": round(float(max_symbol_overlap), 4),
        "symbol_hits": max_symbol_hits,
        "symbol_count": len(symbol_terms),
        "target_hits": max_target_hits,
        "target_count": len(target_terms),
        "top_dense_score": round(float(top_dense_score), 4),
        "lexical_pool_size": len(lexical_pool),
    }


def _load_formula_index() -> dict[str, Any]:
    global _FORMULA_INDEX_CACHE
    if _FORMULA_INDEX_CACHE is not None:
        return _FORMULA_INDEX_CACHE
    with _INDEX_LOCK:
        if _FORMULA_INDEX_CACHE is not None:
            return _FORMULA_INDEX_CACHE
        resources_path = _find_public_resources()
        resources = _load_resources(resources_path)
        current_index = (resources.get("rag") or {}).get("current_index")
        if not current_index:
            raise DenseFormulaBackoffError("resources_missing_current_index")
        repo_root = resources_path.parents[3]
        formula_path = (repo_root / current_index / "formula_chunks.jsonl").resolve()
        if not formula_path.exists():
            raise DenseFormulaBackoffError("formula_chunks_missing")

        records: list[dict[str, Any]] = []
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
                doc_id = str(payload.get("doc_id") or "").strip()
                if not doc_id or not _has_formula_relation(formula, context):
                    continue
                formula = _truncate(formula, 850)
                context = _truncate(context, 1150)
                search_text = " ".join([formula, context, str(payload.get("title") or "")]).lower()
                records.append(
                    {
                        "formula_id": f"formula_{line_no:06d}",
                        "doc_id": doc_id,
                        "title": str(payload.get("title") or ""),
                        "formula": formula,
                        "context": context,
                        "search_text": search_text,
                        "symbol_tokens": _extract_symbol_tokens(" ".join([formula, context[:450]])),
                    }
                )
        if not records:
            raise DenseFormulaBackoffError("formula_index_empty")
        _FORMULA_INDEX_CACHE = {"records": records}
        return _FORMULA_INDEX_CACHE


def _load_bge_model() -> Any:
    global _MODEL_CACHE
    if _MODEL_CACHE is not None:
        return _MODEL_CACHE
    with _MODEL_LOCK:
        if _MODEL_CACHE is not None:
            return _MODEL_CACHE
        resources_path = _find_public_resources()
        resources = _load_resources(resources_path)
        model_dir = (resources.get("dense_retrieval") or {}).get("local_bge_m3_dir")
        if not model_dir:
            raise DenseFormulaBackoffError("resources_missing_bge_dir")
        repo_root = resources_path.parents[3]
        model_path = (repo_root / model_dir).resolve()
        if not model_path.exists():
            raise DenseFormulaBackoffError("bge_model_dir_missing")
        _add_declared_site_packages(repo_root, resources)
        try:
            from sentence_transformers import SentenceTransformer
        except Exception as exc:
            raise DenseFormulaBackoffError(f"bge_import_failed:{exc}") from exc
        try:
            _MODEL_CACHE = SentenceTransformer(str(model_path), local_files_only=True)
        except TypeError:
            _MODEL_CACHE = SentenceTransformer(str(model_path))
        except Exception as exc:
            raise DenseFormulaBackoffError(f"bge_model_load_failed:{exc}") from exc
        return _MODEL_CACHE


def _add_declared_site_packages(repo_root: Path, resources: dict[str, Any]) -> None:
    supported_python = (resources.get("dense_retrieval") or {}).get("supported_python")
    if not supported_python:
        return
    declared_python = repo_root / supported_python
    roots: list[Path] = []
    for python_path in (declared_python, declared_python.resolve()):
        if len(python_path.parents) <= 1:
            continue
        env_root = python_path.parents[1]
        if env_root not in roots:
            roots.append(env_root)
    for env_root in roots:
        if not env_root.exists():
            continue
        lib_root = env_root / "lib"
        if not lib_root.exists():
            continue
        for site_path in sorted(lib_root.glob("python*/site-packages")):
            site_text = str(site_path)
            if site_path.exists() and site_text not in sys.path:
                sys.path.insert(0, site_text)


def _find_public_resources() -> Path:
    relative = Path("workspace/public_context/current/resources.json")
    starts = [Path.cwd().resolve(), Path(__file__).resolve().parent]
    for start in starts:
        for parent in (start, *start.parents):
            candidate = parent / relative
            if candidate.exists():
                return candidate
    raise DenseFormulaBackoffError("resources_json_missing")


def _load_resources(path: Path) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as f:
            data = json.load(f)
    except Exception as exc:
        raise DenseFormulaBackoffError(f"resources_load_failed:{exc}") from exc
    if not isinstance(data, dict):
        raise DenseFormulaBackoffError("resources_invalid")
    return data


def _lexical_pool(
    records: list[dict[str, Any]],
    query_terms: list[str],
    symbol_terms: set[str],
    target_terms: set[str],
    preferred_docs: set[str],
) -> list[tuple[float, int, int, int, int]]:
    heap: list[tuple[float, int, int, int, int]] = []
    filtered_terms = [
        term
        for term in query_terms[:100]
        if len(term) >= 3 and term not in STOPWORDS and not term.isdigit()
    ]
    for idx, record in enumerate(records):
        search_text = record["search_text"]
        symbol_hits = len(symbol_terms & record["symbol_tokens"])
        query_hits = 0
        for term in filtered_terms:
            if term in search_text:
                query_hits += 1
        target_hits = 0
        for term in target_terms:
            if term in search_text:
                target_hits += 1
        if symbol_hits == 0 and target_hits == 0 and query_hits < 3:
            continue
        doc_bonus = 1.25 if record["doc_id"] in preferred_docs else 0.0
        relation_bonus = 1.0 if any(marker in record["formula"] for marker in FORMULA_RELATION_MARKERS) else 0.0
        short_penalty = 1.5 if len(record["formula"]) < 18 else 0.0
        lexical_score = (
            (4.0 * symbol_hits)
            + min(query_hits, 16)
            + (2.25 * target_hits)
            + doc_bonus
            + relation_bonus
            - short_penalty
        )
        if lexical_score <= 0:
            continue
        row = (float(lexical_score), idx, symbol_hits, query_hits, target_hits)
        if len(heap) < TOP_LEXICAL_POOL:
            heapq.heappush(heap, row)
        elif row[0] > heap[0][0]:
            heapq.heapreplace(heap, row)
    return sorted(heap, reverse=True, key=lambda row: (row[0], row[2], row[3], row[4]))


def _dense_scores(model: Any, query_text: str, records: list[dict[str, Any]]) -> list[float]:
    texts = [query_text]
    texts.extend(
        _truncate(" ".join([record["title"], record["formula"], record["context"]]), 1350)
        for record in records
    )
    try:
        with _ENCODE_LOCK:
            embeddings = model.encode(
                texts,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
    except Exception as exc:
        raise DenseFormulaBackoffError(f"dense_embedding_failed:{exc}") from exc
    if len(embeddings) != len(texts):
        raise DenseFormulaBackoffError("dense_embedding_count_mismatch")
    query_vec = embeddings[0]
    return [_dot(query_vec, embeddings[index]) for index in range(1, len(embeddings))]


def _dot(left: Any, right: Any) -> float:
    try:
        value = left.dot(right)
    except AttributeError:
        value = sum(float(a) * float(b) for a, b in zip(left, right))
    result = float(value)
    if not math.isfinite(result):
        raise DenseFormulaBackoffError("dense_score_non_finite")
    return result


def _call_dense_solver(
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
        "activation_reason": activation.reason,
        "topic_profile": activation.topic_profile,
        "query_terms": activation.query_terms[:90],
        "retrieval_info": retrieval_info,
        "formula_evidence": [
            {
                "source_id": entry["source_id"],
                "formula_id": entry["formula_id"],
                "doc_id": entry["doc_id"],
                "title": entry["title"],
                "dense_score": entry["dense_score"],
                "symbol_hits": entry["symbol_hits"],
                "target_hits": entry["target_hits"],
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


def _validate_retrieval_support(retrieval_info: dict[str, Any]) -> None:
    top_dense_score = float(retrieval_info.get("top_dense_score") or 0.0)
    if top_dense_score < MIN_DENSE_SCORE:
        raise DenseFormulaBackoffError("weak_dense_score")
    symbol_count = int(retrieval_info.get("symbol_count") or 0)
    symbol_hits = int(retrieval_info.get("symbol_hits") or 0)
    target_hits = int(retrieval_info.get("target_hits") or 0)
    symbol_overlap = float(retrieval_info.get("symbol_overlap") or 0.0)
    if symbol_count > 0 and symbol_hits == 0 and target_hits == 0:
        raise DenseFormulaBackoffError("weak_symbol_target_support")
    if symbol_count >= 3 and symbol_overlap < 0.08 and target_hits == 0:
        raise DenseFormulaBackoffError("weak_symbol_overlap")
    if symbol_count == 0 and target_hits == 0:
        raise DenseFormulaBackoffError("weak_target_support")


def _extract_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    if start < 0:
        raise DenseFormulaBackoffError("solution_json_missing")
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
                try:
                    data = json.loads(cleaned[start : index + 1])
                except json.JSONDecodeError as exc:
                    raise DenseFormulaBackoffError(f"invalid_json:{exc.msg}") from exc
                if not isinstance(data, dict):
                    raise DenseFormulaBackoffError("json_not_object")
                return data
    raise DenseFormulaBackoffError("json_object_unclosed")


def _first_answer(result: dict[str, Any]) -> str:
    answers = result.get("answers") or []
    if not answers or not str(answers[0]).strip():
        raise DenseFormulaBackoffError("empty_model_response")
    return str(answers[0]).strip()


def _is_formula_like_numeric(text: str, formula_metadata: dict[str, Any] | None) -> bool:
    if any(cue in text for cue in NUMERIC_FORMULA_CUES):
        return True
    if "$" in text or "\\" in text or "=" in text:
        return True
    activation_reason = str((formula_metadata or {}).get("activation_reason") or "").lower()
    return activation_reason.startswith("numeric_solver_fallback")


def _build_query_terms(
    item: dict[str, Any],
    question: str,
    formula_metadata: dict[str, Any] | None,
    topic_profile: str | None,
) -> list[str]:
    pieces = [
        str(item.get("topic") or ""),
        str(item.get("answer_type") or ""),
        question,
        str(item.get("symbol") or ""),
        str((formula_metadata or {}).get("fallback_reason") or ""),
    ]
    terms = _tokenize(" ".join(pieces))
    expanded = list(terms)
    for term in (formula_metadata or {}).get("query_terms") or []:
        expanded.append(str(term))
    if topic_profile and topic_profile in TOPIC_PROFILES:
        expanded.extend(TOPIC_PROFILES[topic_profile]["keywords"])
    for term in _target_terms(item, question):
        expanded.append(term)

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
        if len(result) >= 110:
            break
    return result


def _target_terms(item: dict[str, Any], question: str) -> set[str]:
    symbol_text = str(item.get("symbol") or "")
    targets: set[str] = set()
    for line in symbol_text.splitlines():
        if ":" not in line:
            continue
        targets.update(_tokenize(line.split(":", 1)[0]))
        break
    for match in FIND_TARGET_PATTERN.finditer(question or ""):
        for token in _tokenize(match.group(0)):
            if len(token) >= 3 and token not in STOPWORDS and not token.isdigit():
                targets.add(token)
    return targets


def _preferred_docs(topic_profile: str | None) -> set[str]:
    if not topic_profile or topic_profile not in TOPIC_PROFILES:
        return set()
    return {str(doc_id) for doc_id in TOPIC_PROFILES[topic_profile]["doc_ids"]}


def _dense_query_text(item: dict[str, Any], question: str, query_terms: list[str]) -> str:
    return _truncate(
        "\n".join(
            [
                str(item.get("topic") or ""),
                str(item.get("answer_type") or ""),
                question,
                str(item.get("symbol") or ""),
                " ".join(query_terms[:80]),
            ]
        ),
        4200,
    )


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


def _tokenize(text: str) -> list[str]:
    return [match.group(0).lower() for match in TOKEN_PATTERN.finditer(text or "")]


def _dedupe_key(record: dict[str, Any]) -> str:
    formula = re.sub(r"\s+", " ", record.get("formula", "")).strip().lower()
    context = re.sub(r"\s+", " ", record.get("context", "")).strip().lower()
    return "|".join([record.get("doc_id", ""), formula[:160], context[:180]])


def _clean_space(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _fallback_reason(exc: Exception) -> str:
    if isinstance(exc, FormulaEvidenceError):
        text = str(exc).strip() or exc.__class__.__name__
    else:
        text = str(exc).strip() or exc.__class__.__name__
    text = re.sub(r"\s+", "_", text)
    return text[:200]
