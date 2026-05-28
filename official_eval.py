#!/usr/bin/env python3
"""
Offline evaluation using the official CMPhysBench evaluation API.

Endpoint extracted from: https://cmpdc.iphy.ac.cn/benchmarks/detail/8/evaluation

API details:
  - Evaluation: POST https://cmpdc.iphy.ac.cn/models-api/cmphysbench/evaluate
  - Auth: Bearer token header required (any non-empty value accepted)
  - Input: multipart/form-data with .jsonl file (max 30MB)
  - Output: ZIP archive with scored results + reference model comparison

The .jsonl file should contain one JSON object per line with fields:
  - index: int (question id)
  - question: str
  - gt_answer: list[str] (ground truth)
  - llm_answer: list[str] (model outputs, length = k)
  - topic: str
  - answer_type: str

Usage:
    python official_eval.py --jsonl output/model_pass@1.jsonl
    python official_eval.py --jsonl output/model_pass@1.jsonl --no-leaderboard
"""

import argparse
import json
import os
import re
import sys
import zipfile
from io import BytesIO
from pathlib import Path

import requests

# ── Official endpoints (extracted from cmpdc.iphy.ac.cn frontend JS) ─────────
EVAL_URL = "https://cmpdc.iphy.ac.cn/models-api/cmphysbench/evaluate"
BENCHMARK_ID = 8


def evaluate(jsonl_path: str, add_to_leaderboard: bool = False,
             user_id: int = 0, output_dir: str = None) -> Path:
    """Submit JSONL to official evaluation API and save results."""
    jsonl_path = Path(jsonl_path)
    if not jsonl_path.exists():
        raise FileNotFoundError(f"JSONL file not found: {jsonl_path}")

    if output_dir is None:
        output_dir = jsonl_path.parent
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    file_size_mb = jsonl_path.stat().st_size / (1024 * 1024)
    print(f"Submitting {jsonl_path.name} ({file_size_mb:.1f} MB) to official CMPhysBench API...")
    print(f"  Endpoint: {EVAL_URL}")
    print(f"  Add to leaderboard: {add_to_leaderboard}")

    with open(jsonl_path, "rb") as f:
        files = {"file": (jsonl_path.name, f, "application/octet-stream")}
        data = {
            "addToLeaderboard": str(add_to_leaderboard).lower(),
            "userId": str(user_id),
            "benchmarkId": str(BENCHMARK_ID),
        }
        headers = {"Authorization": "Bearer cmphysbench-eval"}

        resp = requests.post(EVAL_URL, files=files, data=data,
                             headers=headers, timeout=600)

    if resp.status_code != 200:
        try:
            err = resp.json()
            raise RuntimeError(f"Evaluation failed ({resp.status_code}): {err}")
        except (json.JSONDecodeError, ValueError):
            raise RuntimeError(f"Evaluation failed ({resp.status_code}): {resp.text[:500]}")

    # Extract filename from Content-Disposition
    cd = resp.headers.get("content-disposition", "")
    filename = f"{jsonl_path.stem}_official_results.zip"
    if cd:
        match = re.search(r'filename="?([^"]+)"?', cd)
        if match:
            filename = match.group(1)

    zip_path = output_dir / filename
    with open(zip_path, "wb") as f:
        f.write(resp.content)
    print(f"\nResults ZIP saved to: {zip_path}")

    # Extract and display results
    try:
        with zipfile.ZipFile(BytesIO(resp.content)) as zf:
            print(f"ZIP contents: {zf.namelist()}")

            # Show results.log summary
            for name in zf.namelist():
                if name.endswith(".log") or name == "results.log":
                    content = zf.read(name).decode("utf-8", errors="replace")
                    print(f"\n{content}")

            # Extract all files
            extract_dir = output_dir / f"{jsonl_path.stem}_official_eval"
            extract_dir.mkdir(parents=True, exist_ok=True)
            zf.extractall(extract_dir)
            print(f"Extracted to: {extract_dir}")
    except zipfile.BadZipFile:
        print("WARNING: Response is not a valid ZIP. Raw content saved.")

    return zip_path


def main():
    parser = argparse.ArgumentParser(
        description="Submit results to official CMPhysBench evaluation API")
    parser.add_argument("--jsonl", required=True,
                        help="Path to .jsonl file with model outputs")
    parser.add_argument("--user-id", type=int, default=0,
                        help="User ID for leaderboard attribution")
    parser.add_argument("--no-leaderboard", action="store_true", default=True,
                        help="Don't add results to the public leaderboard (default)")
    parser.add_argument("--add-to-leaderboard", action="store_true",
                        help="Add results to the public leaderboard")
    parser.add_argument("--output-dir", default=None,
                        help="Directory to save results (default: same as jsonl)")
    args = parser.parse_args()

    add_to_lb = args.add_to_leaderboard and not args.no_leaderboard

    evaluate(
        jsonl_path=args.jsonl,
        add_to_leaderboard=add_to_lb,
        user_id=args.user_id,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
