import json
import os
import sys
import time
import logging
import argparse
import urllib.error
import urllib.request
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


def call_chat_completions_once(args, api_config, full_input, n=1):
    payload = {
        "model": args.model,
        "messages": build_messages(full_input),
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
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
    for item in tqdm(tasks, desc="API Inference"):
        started_at = utc_now()
        started_monotonic = time.monotonic()
        question, full_input = build_user_input(item)
        try:
            api_result = call_chat_completions(args, api_config, full_input)
        except Exception as e:
            finished_at = utc_now()
            latency_seconds = time.monotonic() - started_monotonic
            api_result = {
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
                "errors": [str(e)],
            }
            record = {
                "index": item["id"],
                "question": question,
                "gt_answer": item.get("final_answer"),
                "llm_answer": [],
                "topic": item.get("topic"),
                "answer_type": item.get("answer_type"),
            }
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
                error=str(e),
            )
            raise
        answers = api_result["answers"]
        finished_at = utc_now()
        latency_seconds = time.monotonic() - started_monotonic
        record = {
            "index": item["id"],
            "question": question,
            "gt_answer": item.get("final_answer"),
            "llm_answer": answers,
            "topic": item.get("topic"),
            "answer_type": item.get("answer_type"),
        }
        completed_records[item["id"]] = record
        write_records(inference_output_path, completed_records)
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
        )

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
    parser.add_argument('--temperature', type=float, default=0.6, help="Sampling temperature.")
    parser.add_argument('--top-p', type=float, default=0.95, help="Nucleus sampling top_p.")
    parser.add_argument('--max-tokens', type=int, default=MAX_TOKEN, help="Maximum completion tokens.")
    parser.add_argument('--request-timeout', type=int, default=600, help="API request timeout in seconds.")
    parser.add_argument('--max-retries', type=int, default=3, help="Maximum retries per API request.")
    parser.add_argument('--data-path', type=str, default="./CMPhysBench/CMPhysBench.json", help="Path to CMPhysBench JSON data.")
    parser.add_argument('--output-dir', type=str, default="./output", help="Root directory to store inference outputs and logs.")
    parser.add_argument('--predictions-path', type=str, default=None, help="Exact path for the predictions JSONL file.")
    parser.add_argument('--traces-dir', type=str, default=None, help="Directory to write one trace JSON file per item.")
    parser.add_argument('--run-id', type=str, default=None, help="Run id to store in trace files.")
    parser.add_argument('--log-file', type=str, default=None, help="Exact path for the evaluation log file.")
    args = parser.parse_args()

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
        initial_dataset = load_cmphysbench_dataset(args.data_path)
        original_count = len(initial_dataset)

        # Filter out records where 'final_answer' is missing or an empty list
        dataset = [item for item in initial_dataset if item.get("final_answer")]
        
        cleaned_count = len(dataset)
        removed_count = original_count - cleaned_count
        
        if removed_count > 0:
            print(f"Cleaned dataset: Removed {removed_count} records with an empty 'final_answer' field.")
        print(f"Final record count for processing: {cleaned_count}.")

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
