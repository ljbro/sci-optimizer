"""Calculator-backed helper for numeric-style CMPhysBench items."""

from __future__ import annotations

import ast
import json
import math
import re
from dataclasses import dataclass
from typing import Any

from physics_constants import constant_descriptions, known_constant_names, numeric_namespace


PLANNING_SYSTEM_PROMPT = """You are a numeric physics calculation planner.
Return exactly one JSON object and no markdown.

Your job:
1. Decide whether the question can be computed from the problem data plus the allowed standard constants.
2. Extract givens, target quantity, formula, unit system, and one Python arithmetic expression.
3. Use only numeric literals, variables from the givens list, allowed constants, and allowed functions in the expression.
4. Convert all quantities before writing the expression; never include units or LaTeX in the expression.
5. If the required formula, units, material constants, or assumptions are unclear, set can_compute=false and confidence="low".

JSON schema:
{
  "can_compute": true,
  "target_quantity": "short target name",
  "givens": [{"name": "ascii_identifier", "value": 1.23, "unit": "unit after conversion", "source": "problem or standard constant"}],
  "formula": "plain-text physics formula",
  "unit_system": "SI, cgs, cm-semiconductor, eV, or dimensionless",
  "expression": "Python-safe arithmetic expression",
  "expected_unit": "unit of the computed value",
  "constants_used": ["allowed_constant_name"],
  "assumptions": ["only necessary assumptions"],
  "unit_notes": "brief unit-conversion notes",
  "confidence": "high or medium"
}

Allowed functions: sqrt, log, log10, exp, sin, cos, tan, asin, acos, atan, sinh, cosh, tanh, abs, min, max.
Use ** for powers. Do not use imports, attributes, subscripts, comprehensions, assignments, or function definitions.
"""


VERIFICATION_SYSTEM_PROMPT = """You verify a numeric physics calculation.
Return exactly one JSON object and no markdown.

Check whether the formula, assumptions, units, and arithmetic transcript are coherent for the question.
If any required assumption or unit is unclear, set confidence="low" and leave final_answer empty.
If the calculation is acceptable, write final_answer as a concise solution with <think>...</think> reasoning and a final LaTeX \\boxed{} answer.

JSON schema:
{
  "confidence": "high, medium, or low",
  "unit_check_status": "ok, warning, unclear, or fail",
  "issues": ["brief issue strings"],
  "final_answer": "answer string"
}
"""


ALLOWED_FUNCTIONS = {
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "sinh": math.sinh,
    "cosh": math.cosh,
    "tanh": math.tanh,
    "abs": abs,
    "min": min,
    "max": max,
}

LOW_CONFIDENCE = {"low", "none", "unknown", "unclear", "insufficient"}
BAD_UNIT_STATUSES = {"low", "fail", "failed", "invalid", "unclear", "unknown", "insufficient"}
UNCLEAR_MARKERS = (
    "cannot determine",
    "cannot be determined",
    "not enough information",
    "insufficient information",
    "missing information",
    "unknown",
    "unclear",
)
CALCULATION_VERBS = (
    "calculate",
    "compute",
    "estimate",
    "determine",
    "evaluate",
    "find the value",
    "find value",
)
TABLE_CURVE_VERBS = CALCULATION_VERBS + ("find", "plot")
NUMERIC_PHRASES = (
    "numeric",
    "numerical",
    "approximate value",
    "approximate",
    "estimate",
    "what is the value",
    "value in",
    "percentage",
    "percent contribution",
    "relationship curve",
    "versus",
    "tabulated",
)
UNIT_HINT_PATTERN = re.compile(
    r"(\\mathrm|\\Omega|ohm|eV|K\b|kelvin|cm|m\^|/cm|pF|F/cm|S/cm|V\b|Wb|Tesla|s\^{-1}|seconds|kg|J\b|C\b)"
)
NUMBER_PATTERN = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:\s*(?:\\times|x|\*)\s*10\^\{?[-+]?\d+\}?|[eE][-+]?\d+)?")


@dataclass(frozen=True)
class Activation:
    active: bool
    reason: str


class NumericSolverError(Exception):
    pass


def should_activate_numeric_solver(item: dict[str, Any], question: str) -> Activation:
    answer_type = str(item.get("answer_type") or "").strip().lower()
    if answer_type == "numeric":
        return Activation(True, "answer_type_numeric")

    text = " ".join(
        str(part or "")
        for part in (
            item.get("context"),
            item.get("question"),
            item.get("symbol"),
            question,
        )
    ).lower()
    has_number = bool(NUMBER_PATTERN.search(text))
    has_unit_hint = bool(UNIT_HINT_PATTERN.search(text))
    has_calc_verb = any(verb in text for verb in CALCULATION_VERBS)
    has_numeric_phrase = any(phrase in text for phrase in NUMERIC_PHRASES)
    has_table_or_curve = "\\begin{tabular" in text or "relationship curve" in text or "versus" in text

    if has_table_or_curve and any(verb in text for verb in TABLE_CURVE_VERBS):
        return Activation(True, "tabulated_or_curve_numeric_request")
    if has_number and has_numeric_phrase and (has_calc_verb or has_unit_hint):
        return Activation(True, "explicit_numeric_cue")
    if has_number and has_unit_hint and has_calc_verb and "equation" not in answer_type:
        return Activation(True, "numeric_units_and_calculation_verb")
    return Activation(False, "not_activated")


def default_metadata(activation_reason: str = "not_activated") -> dict[str, Any]:
    return {
        "numeric_solver_used": False,
        "activation_reason": activation_reason,
        "extracted_target": None,
        "constants_used": [],
        "safe_expression": None,
        "computed_value": None,
        "unit_check_status": None,
        "verification_confidence": None,
        "fallback_reason": None,
        "baseline_path_used": False,
    }


def run_numeric_solver(
    args: Any,
    api_config: dict[str, Any],
    item: dict[str, Any],
    question: str,
    full_input: str,
    chat_callback: Any,
) -> dict[str, Any]:
    activation = should_activate_numeric_solver(item, question)
    metadata = default_metadata(activation.reason)
    if not activation.active:
        return {"ok": False, "fallback_reason": activation.reason, "metadata": metadata}

    try:
        planning_result = _call_planner(args, api_config, item, question, full_input, chat_callback)
        plan_text = _first_answer(planning_result)
        plan = _extract_json_object(plan_text)
        unit_check_status = _initial_unit_check(plan)
        if unit_check_status != "ok":
            raise NumericSolverError(unit_check_status)

        namespace, given_names = _namespace_from_plan(plan)
        expression = _required_text(plan, "expression")
        computed_value, names_used = safe_eval_expression(expression, namespace)
        constants_used = sorted(name for name in names_used if name in known_constant_names())
        unknown_names = sorted(name for name in names_used if name not in namespace and name not in ALLOWED_FUNCTIONS)
        if unknown_names:
            raise NumericSolverError(f"unknown_names:{','.join(unknown_names)}")

        metadata.update(
            {
                "extracted_target": _required_text(plan, "target_quantity"),
                "constants_used": constants_used,
                "safe_expression": expression,
                "computed_value": _format_number(computed_value),
                "unit_check_status": "ok",
                "verification_confidence": None,
                "given_names": sorted(given_names),
            }
        )

        verification_result = _call_verifier(
            args,
            api_config,
            item,
            question,
            plan,
            expression,
            computed_value,
            constants_used,
            chat_callback,
        )
        verification_text = _first_answer(verification_result)
        verification = _extract_json_object(verification_text)
        final_answer = _verify_final_answer(verification)
        verification_confidence = str(verification.get("confidence") or "").strip().lower()
        verification_unit_status = str(verification.get("unit_check_status") or "").strip().lower()

        metadata.update(
            {
                "numeric_solver_used": True,
                "unit_check_status": verification_unit_status or "ok",
                "verification_confidence": verification_confidence,
                "fallback_reason": None,
                "baseline_path_used": False,
                "verification_issues": verification.get("issues") if isinstance(verification.get("issues"), list) else [],
            }
        )

        answers = [final_answer for _ in range(max(1, int(getattr(args, "k", 1) or 1)))]
        return {
            "ok": True,
            "answers": answers,
            "metadata": metadata,
            "api_result": {
                "answers": answers,
                "raw_response": verification_result.get("raw_response"),
                "raw_responses": [
                    planning_result.get("raw_response"),
                    verification_result.get("raw_response"),
                ],
                "request": {
                    "model": getattr(args, "model", None),
                    "temperature": 0.0,
                    "top_p": getattr(args, "top_p", None),
                    "max_tokens": {
                        "planning": planning_result.get("request", {}).get("max_tokens"),
                        "verification": verification_result.get("request", {}).get("max_tokens"),
                    },
                    "numeric_solver": True,
                },
                "endpoint": verification_result.get("endpoint") or planning_result.get("endpoint"),
                "attempts": (planning_result.get("attempts") or 0) + (verification_result.get("attempts") or 0),
                "errors": (planning_result.get("errors") or []) + (verification_result.get("errors") or []),
                "numeric_solver": metadata,
            },
        }
    except Exception as exc:
        reason = _fallback_reason(exc)
        metadata.update({"fallback_reason": reason, "baseline_path_used": True})
        return {"ok": False, "fallback_reason": reason, "metadata": metadata}


def _call_planner(
    args: Any,
    api_config: dict[str, Any],
    item: dict[str, Any],
    question: str,
    full_input: str,
    chat_callback: Any,
) -> dict[str, Any]:
    user_prompt = "\n".join(
        [
            "Question:",
            question,
            "",
            "Answer type:",
            str(item.get("answer_type") or ""),
            "",
            "Topic:",
            str(item.get("topic") or ""),
            "",
            "Relevant symbols from dataset:",
            str(item.get("symbol") or "(none provided)"),
            "",
            "Full input:",
            full_input,
            "",
            "Allowed standard constants and conversions:",
            constant_descriptions(),
        ]
    )
    messages = [
        {"role": "system", "content": PLANNING_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    return chat_callback(args, api_config, messages, max_tokens=4096, temperature=0.0)


def _call_verifier(
    args: Any,
    api_config: dict[str, Any],
    item: dict[str, Any],
    question: str,
    plan: dict[str, Any],
    expression: str,
    computed_value: float,
    constants_used: list[str],
    chat_callback: Any,
) -> dict[str, Any]:
    transcript = {
        "question": question,
        "answer_type": item.get("answer_type"),
        "topic": item.get("topic"),
        "symbol": item.get("symbol") or "",
        "plan": plan,
        "safe_expression": expression,
        "computed_value": _format_number(computed_value),
        "computed_value_raw": computed_value,
        "constants_used": constants_used,
    }
    messages = [
        {"role": "system", "content": VERIFICATION_SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(transcript, ensure_ascii=False, indent=2)},
    ]
    return chat_callback(args, api_config, messages, max_tokens=4096, temperature=0.0)


def _first_answer(result: dict[str, Any]) -> str:
    answers = result.get("answers") or []
    if not answers or not str(answers[0]).strip():
        raise NumericSolverError("empty_model_response")
    return str(answers[0]).strip()


def _extract_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    start = cleaned.find("{")
    if start < 0:
        raise NumericSolverError("planning_json_missing")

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
                    raise NumericSolverError(f"invalid_json:{exc.msg}") from exc
                if not isinstance(data, dict):
                    raise NumericSolverError("json_not_object")
                return data
    raise NumericSolverError("json_object_unclosed")


def _initial_unit_check(plan: dict[str, Any]) -> str:
    if plan.get("can_compute") is not True:
        return "planner_cannot_compute"
    confidence = str(plan.get("confidence") or "").strip().lower()
    if confidence in LOW_CONFIDENCE:
        return "planner_low_confidence"
    for field in ("target_quantity", "formula", "unit_system", "expression", "expected_unit"):
        value = str(plan.get(field) or "").strip()
        if not value:
            return f"missing_{field}"
        if _contains_unclear_marker(value):
            return f"unclear_{field}"
    assumptions = plan.get("assumptions")
    if isinstance(assumptions, list):
        assumption_text = " ".join(str(item) for item in assumptions)
        if _contains_unclear_marker(assumption_text):
            return "unclear_assumptions"
    elif assumptions not in (None, ""):
        if _contains_unclear_marker(str(assumptions)):
            return "unclear_assumptions"
    return "ok"


def _verify_final_answer(verification: dict[str, Any]) -> str:
    confidence = str(verification.get("confidence") or "").strip().lower()
    if confidence in LOW_CONFIDENCE or not confidence:
        raise NumericSolverError("verification_low_confidence")
    unit_status = str(verification.get("unit_check_status") or "").strip().lower()
    if unit_status in BAD_UNIT_STATUSES or not unit_status:
        raise NumericSolverError("verification_unit_check_failed")
    final_answer = str(verification.get("final_answer") or "").strip()
    if not final_answer:
        raise NumericSolverError("verification_empty_answer")
    if "\\boxed" not in final_answer:
        raise NumericSolverError("verification_missing_boxed_answer")
    if _contains_unclear_marker(final_answer):
        raise NumericSolverError("verification_answer_unclear")
    return final_answer


def _namespace_from_plan(plan: dict[str, Any]) -> tuple[dict[str, float], set[str]]:
    namespace = numeric_namespace()
    given_names: set[str] = set()
    givens = plan.get("givens") or []
    if not isinstance(givens, list):
        raise NumericSolverError("givens_not_list")
    for given in givens:
        if not isinstance(given, dict):
            continue
        name = _sanitize_identifier(str(given.get("name") or ""))
        if not name:
            continue
        value = _coerce_float(given.get("value"))
        namespace[name] = value
        given_names.add(name)
    return namespace, given_names


def _sanitize_identifier(name: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z_]+", "_", name.strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    if cleaned and cleaned[0].isdigit():
        cleaned = "v_" + cleaned
    if cleaned in ALLOWED_FUNCTIONS:
        cleaned = cleaned + "_value"
    return cleaned


def _coerce_float(value: Any) -> float:
    if isinstance(value, bool):
        raise NumericSolverError("boolean_numeric_value")
    if isinstance(value, (int, float)):
        result = float(value)
    elif isinstance(value, str):
        text = value.strip().replace(",", "")
        if not re.fullmatch(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?", text):
            raise NumericSolverError(f"non_numeric_given:{value}")
        result = float(text)
    else:
        raise NumericSolverError(f"non_numeric_given:{value}")
    if not math.isfinite(result):
        raise NumericSolverError("non_finite_given")
    return result


def safe_eval_expression(expression: str, namespace: dict[str, float]) -> tuple[float, set[str]]:
    if not isinstance(expression, str) or not expression.strip():
        raise NumericSolverError("empty_expression")
    if len(expression) > 1000:
        raise NumericSolverError("expression_too_long")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise NumericSolverError(f"expression_syntax:{exc.msg}") from exc

    node_count = sum(1 for _node in ast.walk(tree))
    if node_count > 150:
        raise NumericSolverError("expression_too_complex")

    names_used: set[str] = set()
    result = _eval_node(tree.body, namespace, names_used)
    if not isinstance(result, (int, float)) or not math.isfinite(float(result)):
        raise NumericSolverError("computed_value_not_finite")
    return float(result), names_used


def _eval_node(node: ast.AST, namespace: dict[str, float], names_used: set[str]) -> float:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise NumericSolverError("invalid_constant")
        return float(node.value)
    if isinstance(node, ast.Name):
        names_used.add(node.id)
        if node.id in namespace:
            return float(namespace[node.id])
        raise NumericSolverError(f"unknown_name:{node.id}")
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _eval_node(node.operand, namespace, names_used)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left, namespace, names_used)
        right = _eval_node(node.right, namespace, names_used)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            if right == 0:
                raise NumericSolverError("division_by_zero")
            return left / right
        if isinstance(node.op, ast.Pow):
            return left**right
        raise NumericSolverError("operator_not_allowed")
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in ALLOWED_FUNCTIONS:
            raise NumericSolverError("function_not_allowed")
        if node.keywords:
            raise NumericSolverError("keyword_arguments_not_allowed")
        args = [_eval_node(arg, namespace, names_used) for arg in node.args]
        if len(args) > 4:
            raise NumericSolverError("too_many_function_arguments")
        return float(ALLOWED_FUNCTIONS[node.func.id](*args))
    raise NumericSolverError(f"ast_node_not_allowed:{type(node).__name__}")


def _required_text(container: dict[str, Any], key: str) -> str:
    value = str(container.get(key) or "").strip()
    if not value:
        raise NumericSolverError(f"missing_{key}")
    return value


def _contains_unclear_marker(text: str) -> bool:
    lower = text.lower()
    return any(marker in lower for marker in UNCLEAR_MARKERS)


def _format_number(value: float) -> str:
    return f"{value:.12g}"


def _fallback_reason(exc: Exception) -> str:
    text = str(exc).strip() or exc.__class__.__name__
    text = re.sub(r"\s+", "_", text)
    return text[:200]
