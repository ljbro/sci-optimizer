import json
import os
import sys
import time
import logging
import argparse
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from tqdm import tqdm


MAX_TOKEN = 16384
DEFAULT_MODEL = "gpt-5.5"
MODEL_ALIASES = {
    "gpt5.5": "gpt-5.5",
}

SYSTEM_PROMPT = (
    "You are a condensed matter physics expert. Please read the following question and provide a step-by-step solution "
    "using only the given symbols. Do not introduce any new symbols that are not provided in the problem statement. "
    "Please place your reasoning inside <think>...</think> tags. "
    "Your final answer must be presented as a readable LaTeX formula, enclosed in a \\boxed{} environment."
)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def load_api_config(api_key_file):
    """Load an OpenAI-compatible API config without logging secrets."""
    path = Path(api_key_file)
    if not path.exists():
        raise FileNotFoundError(f"API key file not found: {path}")

    with path.open(encoding="utf-8") as f:
        config = json.load(f)

    api_key = (
        config.get("api_key")
        or config.get("key")
        or config.get("OPENAI_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
    )
    if not api_key:
        raise ValueError(f"No API key found in {path}; expected 'key' or 'api_key'.")

    base_url = (
        config.get("base_url")
        or config.get("url")
        or os.environ.get("OPENAI_BASE_URL")
        or "https://api.openai.com/v1"
    )
    model = config.get("model")
    return {"api_key": api_key, "base_url": base_url.rstrip("/"), "model": model}


def chat_completions_endpoint(base_url):
    """Normalize a base URL or full endpoint to /v1/chat/completions."""
    if base_url.endswith("/chat/completions"):
        return base_url
    if base_url.endswith("/v1"):
        return f"{base_url}/chat/completions"
    return f"{base_url}/v1/chat/completions"


def normalize_model_name(model):
    return MODEL_ALIASES.get(model, model)


def load_cmphysbench_dataset(data_path):
    """Load CMPhysBench from the local JSON file."""
    path = Path(data_path)
    if path.is_dir():
        path = path / "CMPhysBench.json"
    if not path.exists():
        raise FileNotFoundError(f"CMPhysBench data file not found: {path}")

    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected a list of records in {path}")
    return data


def build_user_input(item):
    question = (item.get("context", "") or "") + (item.get("question", "") or "")
    symbol_dict = item.get("symbol", "")
    symbol_prompt = "Here are the relevant symbols:\n" + symbol_dict
    return question, question + "\n" + symbol_prompt


def build_messages(full_input):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": full_input},
    ]


def extract_message_content(message):
    content = message.get("content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict):
                text = part.get("text") or part.get("content")
                if text:
                    parts.append(str(text))
            else:
                parts.append(str(part))
        return "\n".join(parts).strip()
    return str(content).strip()


def sanitized_payload(payload):
    return {
        key: value
        for key, value in payload.items()
        if key not in {"messages"}
    }


def post_json(url, payload, api_key, timeout):
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"API request failed with HTTP {e.code}: {body[:1000]}") from e


def call_chat_messages_once(
    args,
    api_config,
    messages,
    n=1,
    max_tokens=None,
    temperature=None,
    top_p=None,
):
    payload = {
        "model": args.model,
        "messages": messages,
        "temperature": args.temperature if temperature is None else temperature,
        "top_p": args.top_p if top_p is None else top_p,
        "max_tokens": args.max_tokens if max_tokens is None else max_tokens,
    }
    if n > 1:
        payload["n"] = n

    endpoint = chat_completions_endpoint(api_config["base_url"])
    last_error = None
    errors = []
    for attempt in range(1, args.max_retries + 1):
        try:
            data = post_json(endpoint, payload, api_config["api_key"], args.request_timeout)
            choices = data.get("choices", [])
            answers = [
                extract_message_content(choice.get("message", {}))
                for choice in choices
            ]
            if answers:
                return {
                    "answers": answers,
                    "raw_response": data,
                    "request": sanitized_payload(payload),
                    "endpoint": endpoint,
                    "attempts": attempt,
                    "errors": errors,
                }
            last_error = RuntimeError(f"API response contained no choices: {data}")
        except Exception as e:
            last_error = e
            errors.append(str(e))

        if attempt < args.max_retries:
            sleep_seconds = min(2 ** (attempt - 1), 30)
            logging.warning(
                "API call failed on attempt %s/%s: %s; retrying in %ss",
                attempt,
                args.max_retries,
                last_error,
                sleep_seconds,
            )
            time.sleep(sleep_seconds)

    raise last_error


def call_chat_completions_once(args, api_config, full_input, n=1):
    return call_chat_messages_once(
        args,
        api_config,
        build_messages(full_input),
        n=n,
    )


def call_chat_completions(args, api_config, full_input):
    if args.k <= 1:
        result = call_chat_completions_once(args, api_config, full_input, n=1)
        result["answers"] = result["answers"][:1]
        return result

    answers = []
    raw_responses = []
    errors = []
    endpoint = chat_completions_endpoint(api_config["base_url"])
    request = {
        "model": args.model,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
        "n": args.k,
    }
    attempts = 0
    try:
        result = call_chat_completions_once(args, api_config, full_input, n=args.k)
        answers = result["answers"]
        raw_responses.append(result["raw_response"])
        errors.extend(result.get("errors", []))
        attempts += result.get("attempts", 1)
    except Exception as e:
        errors.append(str(e))
        logging.warning(
            "Multi-sample API call failed; falling back to one request per sample: %s",
            e,
        )

    while len(answers) < args.k:
        result = call_chat_completions_once(args, api_config, full_input, n=1)
        answers.extend(result["answers"][:1])
        raw_responses.append(result["raw_response"])
        errors.extend(result.get("errors", []))
        attempts += result.get("attempts", 1)

    return {
        "answers": answers[:args.k],
        "raw_responses": raw_responses,
        "request": request,
        "endpoint": endpoint,
        "attempts": attempts,
        "errors": errors,
    }


def write_records(path, records):
    sorted_records = sorted(records.values(), key=lambda r: r["index"])
    with open(path, "w", encoding="utf-8") as f:
        for record in sorted_records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def default_numeric_trace(
    activation_reason="not_activated",
    fallback_reason=None,
    baseline_path_used=True,
):
    return {
        "numeric_solver_used": False,
        "activation_reason": activation_reason,
        "extracted_target": None,
        "constants_used": [],
        "safe_expression": None,
        "computed_value": None,
        "unit_check_status": None,
        "verification_confidence": None,
        "fallback_reason": fallback_reason,
        "baseline_path_used": baseline_path_used,
    }


def default_semiconductor_trace(
    activation_reason="not_activated",
    fallback_reason=None,
    baseline_path_used=True,
):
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


def default_formula_trace(
    activation_reason="not_activated",
    fallback_reason=None,
    baseline_path_used=True,
):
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


def default_dense_formula_backoff_trace(
    activation_reason="not_activated",
    fallback_reason=None,
    baseline_path_used=True,
):
    return {
        "activated": False,
        "activation_reason": activation_reason,
        "retrieval_mode": None,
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
        "query_terms": [],
        "top_sources": [],
        "formula_slots": [],
        "safe_expression": None,
        "computed_value": None,
    }


def default_semiconductor_route_arbitrator_trace(
    activation_reason="not_activated",
    fallback_reason=None,
    baseline_route=None,
    baseline_path_used=True,
):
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
        "baseline_path_used": baseline_path_used,
    }


def write_trace(
    traces_dir,
    run_id,
    item,
    question,
    full_input,
    api_result,
    prediction_record,
    started_at,
    finished_at,
    latency_seconds,
    error=None,
):
    if not traces_dir:
        return

    path = Path(traces_dir)
    path.mkdir(parents=True, exist_ok=True)
    item_id = int(item.get("id", prediction_record["index"]))
    trace_path = path / f"item_{item_id:06d}.json"
    trace = {
        "run_id": run_id,
        "index": item_id,
        "dataset_record": item,
        "messages": build_messages(full_input),
        "api_request": {
            "endpoint": api_result.get("endpoint"),
            **api_result.get("request", {}),
        },
        "api_response": {
            "answers": api_result.get("answers", []),
            "raw": api_result.get("raw_response"),
            "raw_responses": api_result.get("raw_responses", []),
            "errors": api_result.get("errors", []),
        },
        "prediction_record": prediction_record,
        "numeric_solver": api_result.get(
            "numeric_solver",
            default_numeric_trace(),
        ),
        "formula_evidence": api_result.get(
            "formula_evidence",
            default_formula_trace(),
        ),
        "dense_formula_backoff": api_result.get(
            "dense_formula_backoff",
            default_dense_formula_backoff_trace(),
        ),
        "semiconductor_evidence": api_result.get(
            "semiconductor_evidence",
            default_semiconductor_trace(),
        ),
        "semiconductor_route_arbitrator": api_result.get(
            "semiconductor_route_arbitrator",
            default_semiconductor_route_arbitrator_trace(),
        ),
        "runtime": {
            "started_at": started_at,
            "finished_at": finished_at,
            "latency_seconds": latency_seconds,
            "attempts": api_result.get("attempts"),
            "error": error,
        },
    }
    with trace_path.open("w", encoding="utf-8") as f:
        json.dump(trace, f, ensure_ascii=False, indent=2)


def error_api_result(args, api_config, error):
    return {
        "answers": [],
        "raw_response": None,
        "raw_responses": [],
        "request": {
            "model": args.model,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_tokens": args.max_tokens,
            "n": args.k,
        },
        "endpoint": chat_completions_endpoint(api_config["base_url"]),
        "attempts": args.max_retries,
        "errors": [str(error)],
    }


def prediction_record(item, question, answers):
    return {
        "index": item["id"],
        "question": question,
        "gt_answer": item.get("final_answer"),
        "llm_answer": answers,
        "topic": item.get("topic"),
        "answer_type": item.get("answer_type"),
    }


def try_numeric_solver(args, api_config, item, question, full_input):
    try:
        from numeric_solver import run_numeric_solver
    except Exception as exc:
        metadata = default_numeric_trace(
            activation_reason="helper_import_failed",
            fallback_reason=f"helper_import_failed:{exc}",
            baseline_path_used=True,
        )
        return None, metadata

    try:
        result = run_numeric_solver(
            args,
            api_config,
            item,
            question,
            full_input,
            call_chat_messages_once,
        )
    except Exception as exc:
        metadata = default_numeric_trace(
            activation_reason="helper_exception",
            fallback_reason=f"helper_exception:{exc}",
            baseline_path_used=True,
        )
        return None, metadata

    metadata = result.get("metadata") or default_numeric_trace()
    if result.get("ok") and result.get("api_result"):
        api_result = result["api_result"]
        api_result["numeric_solver"] = metadata
        return api_result, metadata

    metadata["baseline_path_used"] = True
    fallback_reason = result.get("fallback_reason")
    if fallback_reason and fallback_reason != "not_activated":
        metadata["fallback_reason"] = fallback_reason
    return None, metadata


def try_formula_evidence_solver(
    args,
    api_config,
    item,
    question,
    full_input,
    numeric_trace,
):
    try:
        from formula_evidence_solver import run_formula_evidence_solver
    except Exception as exc:
        metadata = default_formula_trace(
            activation_reason="helper_import_failed",
            fallback_reason=f"helper_import_failed:{exc}",
            baseline_path_used=True,
        )
        return None, metadata

    try:
        result = run_formula_evidence_solver(
            args,
            api_config,
            item,
            question,
            full_input,
            numeric_trace,
            call_chat_messages_once,
        )
    except Exception as exc:
        metadata = default_formula_trace(
            activation_reason="helper_exception",
            fallback_reason=f"helper_exception:{exc}",
            baseline_path_used=True,
        )
        return None, metadata

    metadata = result.get("metadata") or default_formula_trace()
    if result.get("ok") and result.get("api_result"):
        api_result = result["api_result"]
        api_result["formula_evidence"] = metadata
        return api_result, metadata

    metadata["baseline_path_used"] = True
    fallback_reason = result.get("fallback_reason")
    if fallback_reason and fallback_reason != "not_activated":
        metadata["fallback_reason"] = fallback_reason
    return None, metadata


def try_dense_formula_backoff_solver(
    args,
    api_config,
    item,
    question,
    full_input,
    numeric_trace,
    formula_trace,
):
    try:
        from dense_formula_backoff_solver import run_dense_formula_backoff_solver
    except Exception as exc:
        metadata = default_dense_formula_backoff_trace(
            activation_reason="helper_import_failed",
            fallback_reason=f"helper_import_failed:{exc}",
            baseline_path_used=True,
        )
        return None, metadata

    try:
        result = run_dense_formula_backoff_solver(
            args,
            api_config,
            item,
            question,
            full_input,
            numeric_trace,
            formula_trace,
            call_chat_messages_once,
        )
    except Exception as exc:
        metadata = default_dense_formula_backoff_trace(
            activation_reason="helper_exception",
            fallback_reason=f"helper_exception:{exc}",
            baseline_path_used=True,
        )
        return None, metadata

    metadata = result.get("metadata") or default_dense_formula_backoff_trace()
    if result.get("ok") and result.get("api_result"):
        api_result = result["api_result"]
        api_result["dense_formula_backoff"] = metadata
        return api_result, metadata

    metadata["baseline_path_used"] = True
    fallback_reason = result.get("fallback_reason")
    if fallback_reason and fallback_reason != "not_activated":
        metadata["fallback_reason"] = fallback_reason
    return None, metadata


def try_semiconductor_evidence_solver(
    args,
    api_config,
    item,
    question,
    full_input,
    numeric_trace,
):
    try:
        from semiconductor_evidence_solver import run_semiconductor_evidence_solver
    except Exception as exc:
        metadata = default_semiconductor_trace(
            activation_reason="helper_import_failed",
            fallback_reason=f"helper_import_failed:{exc}",
            baseline_path_used=True,
        )
        return None, metadata

    try:
        result = run_semiconductor_evidence_solver(
            args,
            api_config,
            item,
            question,
            full_input,
            numeric_trace,
            call_chat_messages_once,
        )
    except Exception as exc:
        metadata = default_semiconductor_trace(
            activation_reason="helper_exception",
            fallback_reason=f"helper_exception:{exc}",
            baseline_path_used=True,
        )
        return None, metadata

    metadata = result.get("metadata") or default_semiconductor_trace()
    if result.get("ok") and result.get("api_result"):
        api_result = result["api_result"]
        api_result["semiconductor_evidence"] = metadata
        return api_result, metadata

    metadata["baseline_path_used"] = True
    fallback_reason = result.get("fallback_reason")
    if fallback_reason and fallback_reason != "not_activated":
        metadata["fallback_reason"] = fallback_reason
    return None, metadata


def try_semiconductor_route_arbitrator(
    args,
    api_config,
    item,
    question,
    full_input,
    numeric_trace,
    formula_trace,
    baseline_api_result,
    baseline_route,
):
    try:
        from semiconductor_route_arbitrator import run_semiconductor_route_arbitrator
    except Exception as exc:
        metadata = default_semiconductor_route_arbitrator_trace(
            activation_reason="helper_import_failed",
            fallback_reason=f"helper_import_failed:{exc}",
            baseline_route=baseline_route,
            baseline_path_used=True,
        )
        return None, metadata

    try:
        result = run_semiconductor_route_arbitrator(
            args,
            api_config,
            item,
            question,
            full_input,
            numeric_trace,
            formula_trace,
            baseline_api_result,
            baseline_route,
            call_chat_messages_once,
        )
    except Exception as exc:
        metadata = default_semiconductor_route_arbitrator_trace(
            activation_reason="helper_exception",
            fallback_reason=f"helper_exception:{exc}",
            baseline_route=baseline_route,
            baseline_path_used=True,
        )
        return None, metadata

    metadata = result.get("metadata") or default_semiconductor_route_arbitrator_trace(
        baseline_route=baseline_route
    )
    if result.get("ok") and result.get("api_result"):
        api_result = result["api_result"]
        api_result["semiconductor_route_arbitrator"] = metadata
        return api_result, metadata

    metadata["baseline_path_used"] = True
    fallback_reason = result.get("fallback_reason")
    if fallback_reason and fallback_reason != "not_activated":
        metadata["fallback_reason"] = fallback_reason
    return None, metadata


def process_item(args, api_config, item):
    started_at = utc_now()
    started_monotonic = time.monotonic()
    question, full_input = build_user_input(item)
    error = None
    numeric_trace = default_numeric_trace()
    formula_trace = default_formula_trace()
    dense_formula_trace = default_dense_formula_backoff_trace()
    semiconductor_trace = default_semiconductor_trace()
    semiconductor_route_trace = default_semiconductor_route_arbitrator_trace()
    try:
        api_result, numeric_trace = try_numeric_solver(
            args,
            api_config,
            item,
            question,
            full_input,
        )
        if api_result is None:
            api_result, formula_trace = try_formula_evidence_solver(
                args,
                api_config,
                item,
                question,
                full_input,
                numeric_trace,
            )
            if api_result is None:
                api_result, dense_formula_trace = try_dense_formula_backoff_solver(
                    args,
                    api_config,
                    item,
                    question,
                    full_input,
                    numeric_trace,
                    formula_trace,
                )
                if api_result is None:
                    api_result, semiconductor_trace = try_semiconductor_evidence_solver(
                        args,
                        api_config,
                        item,
                        question,
                        full_input,
                        numeric_trace,
                    )
                    if api_result is None:
                        api_result = call_chat_completions(args, api_config, full_input)
                        numeric_trace["baseline_path_used"] = True
                        formula_trace["baseline_path_used"] = True
                        formula_trace["fallback_handled_by"] = "direct_chat"
                        dense_formula_trace["baseline_path_used"] = True
                        semiconductor_trace["baseline_path_used"] = True
                    else:
                        formula_trace["fallback_handled_by"] = "semiconductor_evidence"
                        dense_formula_trace["baseline_path_used"] = True
                else:
                    formula_trace["fallback_handled_by"] = "dense_formula_backoff"
                    semiconductor_trace = default_semiconductor_trace(
                        activation_reason="not_considered_dense_formula_backoff_success",
                        baseline_path_used=False,
                    )
            else:
                replacement_api_result, semiconductor_route_trace = try_semiconductor_route_arbitrator(
                    args,
                    api_config,
                    item,
                    question,
                    full_input,
                    numeric_trace,
                    formula_trace,
                    api_result,
                    "formula_evidence",
                )
                if replacement_api_result is not None:
                    api_result = replacement_api_result
                semiconductor_trace = default_semiconductor_trace(
                    activation_reason="not_considered_formula_evidence_success",
                    baseline_path_used=False,
                )
                dense_formula_trace = default_dense_formula_backoff_trace(
                    activation_reason="not_considered_formula_evidence_success",
                    baseline_path_used=False,
                )
        else:
            formula_trace = default_formula_trace(
                activation_reason="not_considered_numeric_solver_success",
                baseline_path_used=False,
            )
            dense_formula_trace = default_dense_formula_backoff_trace(
                activation_reason="not_considered_numeric_solver_success",
                baseline_path_used=False,
            )
            semiconductor_trace = default_semiconductor_trace(
                activation_reason="not_considered_numeric_solver_success",
                baseline_path_used=False,
            )
        api_result["numeric_solver"] = numeric_trace
        api_result["formula_evidence"] = formula_trace
        api_result["dense_formula_backoff"] = dense_formula_trace
        api_result["semiconductor_evidence"] = semiconductor_trace
        api_result["semiconductor_route_arbitrator"] = semiconductor_route_trace
        answers = api_result["answers"]
    except Exception as exc:
        error = str(exc)
        logging.exception("API inference failed for item %s", item.get("id"))
        api_result = error_api_result(args, api_config, exc)
        numeric_trace["baseline_path_used"] = True
        if not numeric_trace.get("fallback_reason"):
            numeric_trace["fallback_reason"] = "api_inference_failed"
        api_result["numeric_solver"] = numeric_trace
        formula_trace["baseline_path_used"] = True
        if not formula_trace.get("fallback_reason"):
            formula_trace["fallback_reason"] = "api_inference_failed"
        api_result["formula_evidence"] = formula_trace
        dense_formula_trace["baseline_path_used"] = True
        if not dense_formula_trace.get("fallback_reason"):
            dense_formula_trace["fallback_reason"] = "api_inference_failed"
        api_result["dense_formula_backoff"] = dense_formula_trace
        semiconductor_trace["baseline_path_used"] = True
        if not semiconductor_trace.get("fallback_reason"):
            semiconductor_trace["fallback_reason"] = "api_inference_failed"
        api_result["semiconductor_evidence"] = semiconductor_trace
        semiconductor_route_trace["baseline_path_used"] = True
        if not semiconductor_route_trace.get("fallback_reason"):
            semiconductor_route_trace["fallback_reason"] = "api_inference_failed"
        api_result["semiconductor_route_arbitrator"] = semiconductor_route_trace
        answers = []

    finished_at = utc_now()
    latency_seconds = time.monotonic() - started_monotonic
    record = prediction_record(item, question, answers)
    write_trace(
        args.traces_dir,
        args.run_id,
        item,
        question,
        full_input,
        api_result,
        record,
        started_at,
        finished_at,
        latency_seconds,
        error=error,
    )
    return item["id"], record, error


def run_inference(args, dataset, inference_output_path):
    """
    Performs inference on the dataset using an OpenAI-compatible API.
    """
    api_config = load_api_config(args.api_key_file)
    if api_config.get("model") and args.model == DEFAULT_MODEL:
        args.model = api_config["model"]
    args.model = normalize_model_name(args.model)

    print(f"## Model: {args.model}")
    print(f"## Inference rounds (pass@k): k={args.k}")
    print(f"## Parallel workers: {args.workers}")
    print(f"## API endpoint: {chat_completions_endpoint(api_config['base_url'])}")

    completed_records = {}
    if os.path.exists(inference_output_path):
        with open(inference_output_path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    data = json.loads(line)
                    idx = data.get("index")
                    llm_answer = data.get("llm_answer", [])
                    if idx is not None and isinstance(llm_answer, list) and len(llm_answer) == args.k:
                        completed_records[idx] = data
                except json.JSONDecodeError:
                    logging.warning(f"Skipping malformed line in existing file: {line.strip()}")
    
    tasks = [item for item in dataset if item.get("id") not in completed_records]
    
    print(f"# Total items in dataset: {len(dataset)}")

    if not tasks:
        write_records(inference_output_path, completed_records)
        print(f"## Results written to: {inference_output_path}")
        return inference_output_path

    print("## Starting API inference...")
    if args.workers == 1:
        for item in tqdm(tasks, desc="API Inference"):
            item_id, record, error = process_item(args, api_config, item)
            completed_records[item_id] = record
            write_records(inference_output_path, completed_records)
            if error and args.fail_fast:
                raise RuntimeError(f"Item {item_id} failed: {error}")
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(process_item, args, api_config, item) for item in tasks]
            for future in tqdm(as_completed(futures), total=len(futures), desc="API Inference"):
                item_id, record, error = future.result()
                completed_records[item_id] = record
                write_records(inference_output_path, completed_records)
                if error and args.fail_fast:
                    raise RuntimeError(f"Item {item_id} failed: {error}")

    print(f"## Results written to: {inference_output_path}")
    print(f"# Inference complete!")
    return inference_output_path


def format_duration(seconds):
    """Formats seconds into a readable M:S or H:M:S string."""
    if seconds < 60:
        return f"{seconds:.2f}s"
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours > 0:
        return f"{int(hours)}h {int(minutes)}m {int(seconds)}s"
    return f"{int(minutes)}m {int(seconds)}s"

        
def main():
    parser = argparse.ArgumentParser(description="Inference-only pipeline for CMPhysBench.")
    parser.add_argument('--model', type=str, default=DEFAULT_MODEL, help=f"API model name (default: {DEFAULT_MODEL}).")
    parser.add_argument('--api-key-file', type=str, default="api_key.json", help="Path to API key config JSON.")
    parser.add_argument('--k', type=int, default=1, help="Number of inference rounds (for pass@k).")
    parser.add_argument('--temperature', type=float, default=0.0, help="Sampling temperature.")
    parser.add_argument('--top-p', type=float, default=0.95, help="Nucleus sampling top_p.")
    parser.add_argument('--max-tokens', type=int, default=MAX_TOKEN, help="Maximum completion tokens.")
    parser.add_argument('--request-timeout', type=int, default=600, help="API request timeout in seconds.")
    parser.add_argument('--max-retries', type=int, default=3, help="Maximum retries per API request.")
    parser.add_argument('--workers', type=int, default=1, help="Number of concurrent API requests.")
    parser.add_argument('--fail-fast', action='store_true', help="Abort the run after the first item-level API failure.")
    parser.add_argument('--data-path', type=str, default="./CMPhysBench/CMPhysBench.json", help="Path to CMPhysBench JSON data.")
    parser.add_argument('--output-dir', type=str, default="./output", help="Root directory to store inference outputs and logs.")
    parser.add_argument('--predictions-path', type=str, default=None, help="Exact path for the predictions JSONL file.")
    parser.add_argument('--traces-dir', type=str, default=None, help="Directory to write one trace JSON file per item.")
    parser.add_argument('--run-id', type=str, default=None, help="Run id to store in trace files.")
    parser.add_argument('--log-file', type=str, default=None, help="Exact path for the evaluation log file.")
    args = parser.parse_args()
    if args.workers < 1:
        raise ValueError("--workers must be >= 1")

    model_name = args.model.replace("/", "_")
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    if args.predictions_path:
        inference_output_file = args.predictions_path
        output_folder = os.path.dirname(inference_output_file) or "."
    else:
        output_folder = os.path.join(args.output_dir, f"{model_name}_pass@{args.k}_{timestamp}")
        inference_output_file = os.path.join(output_folder, f"{model_name}-pass@{args.k}.jsonl")
    os.makedirs(output_folder, exist_ok=True)
    
    log_file_path = args.log_file or os.path.join(output_folder, "run.log")
    os.makedirs(os.path.dirname(log_file_path) or ".", exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        filename=log_file_path,
        filemode='w' 
    )
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))

    script_start_time = time.monotonic()
    
    print(f"# All outputs will be saved in: {output_folder}")
    logging.info(f"Script started with args: {vars(args)}")

    try:
        dataset = load_cmphysbench_dataset(args.data_path)
        print(f"Final record count for processing: {len(dataset)}.")

    except Exception as e:
        print(f"Failed to load or download the dataset: {e}")
        logging.error(f"A critical error occurred during dataset loading: {e}")
        return 1
    
    try:
        run_inference(args, dataset, inference_output_file)
    except Exception as e:
        print(f"A fatal error occurred during inference: {e}")
        logging.critical(f"Inference failed catastrophically: {e}", exc_info=True)
        return 1

    script_duration = time.monotonic() - script_start_time
    total_time_msg = f"Inference complete. Total execution time: {format_duration(script_duration)}"
    print(f"\n{total_time_msg}")
    logging.info(f"Total execution time: {format_duration(script_duration)}")
    return 0
    
    
if __name__ == "__main__":
    raise SystemExit(main())
