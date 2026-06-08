from __future__ import annotations

import heapq
import json
import math
import os
import pickle
import re
import threading
import time
from pathlib import Path


FORMULA_ANSWER_TYPES = {"expression", "equation", "numeric", "tuple", "interval"}
DEFAULT_MAX_CHUNKS = 4
DEFAULT_MAX_EVIDENCE_CHARS = 4200
DEFAULT_TIME_BUDGET_SECONDS = 12.0
MAX_EXCERPT_CHARS = 900
MAX_DENSE_CANDIDATES = 16
MAX_BM25_CANDIDATES = 80
MAX_LEXICAL_CANDIDATES = 80
STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "that",
    "this",
    "from",
    "into",
    "find",
    "try",
    "calculate",
    "determine",
    "expression",
    "equation",
    "answer",
    "where",
    "given",
    "using",
    "should",
    "return",
    "unit",
    "units",
}
TOPIC_DOC_HINTS = {
    "semiconductors": ("semiconductor",),
    "superconductivity": (
        "superconduct",
        "condensed_matter",
        "many_body",
        "statphys2",
    ),
    "magnetism": (
        "continuous_media",
        "classical_field",
        "landau",
        "solid_state",
        "condensed",
    ),
    "strongly correlated systems": (
        "hubbard",
        "many_body",
        "strong",
        "condensed",
    ),
}

_TOKEN_RE = re.compile(r"[A-Za-z0-9_\\]+|[\u4e00-\u9fff]+")
_GROUNDERS: dict[tuple[str, str], "RagGrounder"] = {}
_GROUNDERS_LOCK = threading.Lock()


def default_retrieval_trace(fallback_reason: str = "not_attempted") -> dict:
    return {
        "retrieval_enabled": False,
        "retrieval_used": False,
        "retriever_modes": [],
        "top_doc_ids": [],
        "top_scores": [],
        "selected_chunk_types": [],
        "evidence_char_count": 0,
        "fallback_reason": fallback_reason,
    }


def build_grounded_input(
    item: dict,
    baseline_full_input: str,
    *,
    index_dir: str | None = None,
    bge_dir: str | None = None,
    max_chunks: int = DEFAULT_MAX_CHUNKS,
    max_evidence_chars: int = DEFAULT_MAX_EVIDENCE_CHARS,
    time_budget_seconds: float = DEFAULT_TIME_BUDGET_SECONDS,
) -> tuple[str, dict]:
    if os.environ.get("CMRAG_DISABLE", "").strip().lower() in {"1", "true", "yes"}:
        return baseline_full_input, default_retrieval_trace("disabled_by_env")

    try:
        repo_root = find_repo_root()
        resolved_index = Path(index_dir) if index_dir else repo_root / "rag" / "index_17books"
        resolved_bge = Path(bge_dir) if bge_dir else repo_root / "bge-m3"
        grounder = get_grounder(resolved_index, resolved_bge)
        result = grounder.retrieve(
            item,
            max_chunks=max(1, max_chunks),
            max_evidence_chars=max(800, max_evidence_chars),
            time_budget_seconds=max(1.0, time_budget_seconds),
        )
    except Exception as exc:
        trace = default_retrieval_trace(f"retrieval_exception:{type(exc).__name__}")
        return baseline_full_input, trace

    trace = result["trace"]
    evidence_block = result.get("evidence_block") or ""
    if not trace.get("retrieval_used") or not evidence_block:
        return baseline_full_input, trace

    grounded_input = (
        baseline_full_input.rstrip()
        + "\n\n"
        + evidence_block.strip()
    )
    trace["prompt_char_count"] = len(grounded_input)
    return grounded_input, trace


def get_grounder(index_dir: Path, bge_dir: Path) -> "RagGrounder":
    key = (str(index_dir.resolve()), str(bge_dir.resolve()))
    with _GROUNDERS_LOCK:
        grounder = _GROUNDERS.get(key)
        if grounder is None:
            grounder = RagGrounder(index_dir=index_dir, bge_dir=bge_dir)
            _GROUNDERS[key] = grounder
        return grounder


def find_repo_root() -> Path:
    candidates = [Path.cwd(), Path(__file__).resolve()]
    candidates.extend(Path(__file__).resolve().parents)
    for candidate in candidates:
        root = candidate if candidate.is_dir() else candidate.parent
        if (root / "rag" / "index_17books").exists():
            return root
    return Path.cwd()


def tokenize(text: str) -> list[str]:
    tokens = []
    for token in _TOKEN_RE.findall((text or "").lower()):
        token = token.strip("\\")
        if len(token) < 2 or token in STOPWORDS:
            continue
        tokens.append(token)
    return tokens


def unique_tokens(text: str) -> set[str]:
    return set(tokenize(text))


def safe_text(value: object, limit: int | None = None) -> str:
    text = str(value or "").replace("\x00", " ")
    text = re.sub(r"\s+", " ", text).strip()
    if limit and len(text) > limit:
        return text[: limit - 3].rstrip() + "..."
    return text


def item_question(item: dict) -> str:
    return ((item.get("context", "") or "") + (item.get("question", "") or "")).strip()


def retrieval_query(item: dict) -> str:
    parts = [
        str(item.get("topic") or ""),
        str(item.get("answer_type") or ""),
        item_question(item),
        str(item.get("symbol") or ""),
    ]
    return "\n".join(part for part in parts if part.strip())


class RagGrounder:
    def __init__(self, *, index_dir: Path, bge_dir: Path) -> None:
        self.index_dir = index_dir
        self.bge_dir = bge_dir
        self._load_lock = threading.Lock()
        self._dense_lock = threading.Lock()
        self._loaded = False
        self._load_error: str | None = None
        self._bm25 = None
        self._chunks: list[dict] = []
        self._dense_model = None
        self._dense_error: str | None = None

    def retrieve(
        self,
        item: dict,
        *,
        max_chunks: int,
        max_evidence_chars: int,
        time_budget_seconds: float,
    ) -> dict:
        trace = default_retrieval_trace()
        trace["retrieval_enabled"] = True
        start = time.monotonic()
        deadline = start + time_budget_seconds

        self._ensure_loaded(trace)
        if self._load_error:
            trace["fallback_reason"] = self._load_error
            return {"trace": trace, "evidence_block": ""}
        if not self._chunks:
            trace["fallback_reason"] = "no_valid_chunks"
            return {"trace": trace, "evidence_block": ""}
        if time.monotonic() > deadline:
            trace["fallback_reason"] = "retrieval_timeout_after_load"
            return {"trace": trace, "evidence_block": ""}

        query = retrieval_query(item)
        query_tokens = tokenize(query)
        if not query_tokens:
            trace["fallback_reason"] = "empty_retrieval_query"
            return {"trace": trace, "evidence_block": ""}

        try:
            candidates, modes = self._initial_candidates(query_tokens, trace, deadline)
            trace["retriever_modes"] = modes
            if not candidates:
                trace["fallback_reason"] = "no_retrieval_candidates"
                return {"trace": trace, "evidence_block": ""}
            ranked = self._rerank_candidates(item, query, query_tokens, candidates, trace, deadline)
            if not ranked:
                trace["fallback_reason"] = "no_ranked_candidates"
                return {"trace": trace, "evidence_block": ""}

            selected, gate_reason = self._select_for_injection(item, ranked, max_chunks)
            trace["top_doc_ids"] = [entry["chunk"]["doc_id"] for entry in ranked[:5]]
            trace["top_scores"] = [round(float(entry["final_score"]), 4) for entry in ranked[:5]]
            if not selected:
                trace["fallback_reason"] = gate_reason
                return {"trace": trace, "evidence_block": ""}

            evidence_block = self._format_evidence_block(selected, max_evidence_chars)
            if not evidence_block:
                trace["fallback_reason"] = "empty_evidence_after_format"
                return {"trace": trace, "evidence_block": ""}

            trace["retrieval_used"] = True
            trace["fallback_reason"] = ""
            trace["selected_chunk_types"] = [entry["chunk"]["type"] for entry in selected]
            trace["evidence_char_count"] = len(evidence_block)
            return {"trace": trace, "evidence_block": evidence_block}
        except Exception as exc:
            trace["retrieval_used"] = False
            trace["fallback_reason"] = f"retrieval_exception:{type(exc).__name__}"
            return {"trace": trace, "evidence_block": ""}

    def _ensure_loaded(self, trace: dict) -> None:
        if self._loaded:
            return
        with self._load_lock:
            if self._loaded:
                return
            required = [
                self.index_dir / "passage_chunks.jsonl",
                self.index_dir / "formula_chunks.jsonl",
            ]
            if not self.index_dir.exists() or any(not path.exists() for path in required):
                self._load_error = "missing_index_files"
                self._loaded = True
                return

            bm25_path = self.index_dir / "bm25_corpus.pkl"
            if bm25_path.exists():
                try:
                    with bm25_path.open("rb") as f:
                        payload = pickle.load(f)
                    if isinstance(payload, dict) and payload.get("bm25") is not None:
                        chunks = payload.get("chunks") or []
                        self._bm25 = payload["bm25"]
                        self._chunks = [
                            normalize_chunk(raw, idx)
                            for idx, raw in enumerate(chunks)
                            if isinstance(raw, dict)
                        ]
                        trace.setdefault("retriever_modes", []).append("bm25_pickle")
                except Exception as exc:
                    self._bm25 = None
                    trace.setdefault("load_errors", []).append(
                        f"bm25_unavailable:{type(exc).__name__}"
                    )

            if not self._chunks:
                self._chunks = load_jsonl_chunks(self.index_dir, trace)
                if self._chunks:
                    trace.setdefault("retriever_modes", []).append("jsonl_chunks")

            if not self._chunks:
                self._load_error = "no_valid_chunks"
            self._loaded = True

    def _initial_candidates(
        self,
        query_tokens: list[str],
        trace: dict,
        deadline: float,
    ) -> tuple[list[dict], list[str]]:
        modes = []
        if self._bm25 is not None:
            try:
                scores = self._bm25.get_scores(query_tokens)
                top_indices = heapq.nlargest(
                    min(MAX_BM25_CANDIDATES, len(scores)),
                    range(len(scores)),
                    key=scores.__getitem__,
                )
                max_score = max(float(scores[idx]) for idx in top_indices) if top_indices else 0.0
                candidates = []
                for idx in top_indices:
                    raw_score = float(scores[idx])
                    if raw_score <= 0:
                        continue
                    candidates.append(
                        {
                            "chunk": self._chunks[idx],
                            "raw_score": raw_score,
                            "base_score": raw_score / (raw_score + 12.0),
                            "rank_norm": raw_score / max_score if max_score > 0 else 0.0,
                        }
                    )
                modes.append("bm25")
                return candidates, modes
            except Exception as exc:
                trace.setdefault("load_errors", []).append(
                    f"bm25_search_failed:{type(exc).__name__}"
                )

        if time.monotonic() > deadline:
            return [], modes
        modes.append("lexical_fallback")
        return self._lexical_candidates(query_tokens, deadline), modes

    def _lexical_candidates(self, query_tokens: list[str], deadline: float) -> list[dict]:
        weighted_terms = [token for token in dict.fromkeys(query_tokens) if len(token) >= 3]
        weighted_terms = weighted_terms[:18]
        if not weighted_terms:
            return []
        heap: list[tuple[float, int]] = []
        for idx, chunk in enumerate(self._chunks):
            if idx % 2000 == 0 and time.monotonic() > deadline:
                break
            haystack = (
                f"{chunk.get('doc_id', '')} {chunk.get('title', '')} "
                f"{chunk_search_text(chunk)}"
            ).lower()
            score = 0.0
            for token in weighted_terms:
                if token in haystack:
                    score += 2.0 if token.startswith("\\") else 1.0
            if score <= 0:
                continue
            if chunk["type"] == "formula":
                score += 0.25
            if len(heap) < MAX_LEXICAL_CANDIDATES:
                heapq.heappush(heap, (score, idx))
            elif score > heap[0][0]:
                heapq.heapreplace(heap, (score, idx))
        if not heap:
            return []
        max_score = max(score for score, _ in heap)
        candidates = []
        for score, idx in sorted(heap, reverse=True):
            candidates.append(
                {
                    "chunk": self._chunks[idx],
                    "raw_score": score,
                    "base_score": min(1.0, score / 12.0),
                    "rank_norm": score / max_score if max_score > 0 else 0.0,
                }
            )
        return candidates

    def _rerank_candidates(
        self,
        item: dict,
        query: str,
        query_tokens: list[str],
        candidates: list[dict],
        trace: dict,
        deadline: float,
    ) -> list[dict]:
        query_set = set(query_tokens)
        symbol_set = unique_tokens(str(item.get("symbol") or ""))
        answer_type = str(item.get("answer_type") or "").strip().lower()
        topic = str(item.get("topic") or "").strip().lower()
        dense_scores = self._dense_scores(query, candidates, trace, deadline)

        ranked = []
        for pos, candidate in enumerate(candidates):
            chunk = candidate["chunk"]
            chunk_tokens = unique_tokens(chunk_search_text(chunk)[:2200])
            overlap = len(query_set & chunk_tokens) / max(1, min(len(query_set), 24))
            symbol_overlap = 0.0
            if symbol_set:
                symbol_overlap = len(symbol_set & chunk_tokens) / max(1, min(len(symbol_set), 12))
            formula_boost = 0.12 if answer_type in FORMULA_ANSWER_TYPES and chunk["type"] == "formula" else 0.0
            topic_boost = 0.10 if topic_doc_match(topic, chunk) else 0.0
            dense_score = dense_scores.get(pos)
            dense_component = 0.0 if dense_score is None else dense_score
            final_score = (
                0.34 * float(candidate.get("base_score", 0.0))
                + 0.20 * float(candidate.get("rank_norm", 0.0))
                + 0.20 * overlap
                + 0.10 * symbol_overlap
                + 0.16 * dense_component
                + formula_boost
                + topic_boost
            )
            ranked.append(
                {
                    **candidate,
                    "final_score": min(1.0, final_score),
                    "overlap": overlap,
                    "symbol_overlap": symbol_overlap,
                    "topic_doc_match": topic_doc_match(topic, chunk),
                    "dense_score": dense_score,
                }
            )
        ranked.sort(key=lambda entry: entry["final_score"], reverse=True)
        return ranked

    def _dense_scores(
        self,
        query: str,
        candidates: list[dict],
        trace: dict,
        deadline: float,
    ) -> dict[int, float]:
        if os.environ.get("CMRAG_DISABLE_DENSE", "").strip().lower() in {"1", "true", "yes"}:
            trace.setdefault("dense_status", "disabled_by_env")
            return {}
        if time.monotonic() > deadline or not self.bge_dir.exists():
            trace.setdefault("dense_status", "skipped")
            return {}
        try:
            with self._dense_lock:
                if self._dense_error:
                    trace.setdefault("dense_status", self._dense_error)
                    return {}
                if self._dense_model is None:
                    from sentence_transformers import SentenceTransformer

                    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
                    self._dense_model = SentenceTransformer(str(self.bge_dir))
                texts = [
                    chunk_search_text(candidate["chunk"])[:900]
                    for candidate in candidates[:MAX_DENSE_CANDIDATES]
                ]
                embeddings = self._dense_model.encode(
                    [query[:1200], *texts],
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
            query_embedding = embeddings[0]
            result = {}
            for idx, embedding in enumerate(embeddings[1:]):
                score = float(sum(float(a) * float(b) for a, b in zip(query_embedding, embedding)))
                result[idx] = max(0.0, min(1.0, (score + 1.0) / 2.0))
            if result:
                modes = trace.setdefault("retriever_modes", [])
                if "dense_bge_m3" not in modes:
                    modes.append("dense_bge_m3")
                trace["dense_status"] = "used"
            return result
        except Exception as exc:
            self._dense_error = f"dense_unavailable:{type(exc).__name__}"
            trace["dense_status"] = self._dense_error
            return {}

    def _select_for_injection(
        self,
        item: dict,
        ranked: list[dict],
        max_chunks: int,
    ) -> tuple[list[dict], str]:
        top = ranked[0]
        top_score = float(top["final_score"])
        second_score = float(ranked[1]["final_score"]) if len(ranked) > 1 else 0.0
        margin = top_score - second_score
        answer_type = str(item.get("answer_type") or "").strip().lower()
        question = item_question(item)
        symbol_text = str(item.get("symbol") or "")
        topic = str(item.get("topic") or "").strip().lower()
        weak_context = len(question) < 700 or not symbol_text.strip()
        formula_heavy = answer_type in FORMULA_ANSWER_TYPES or has_formula_request(question)
        hints = TOPIC_DOC_HINTS.get(topic)
        domain_ok = True
        if hints:
            domain_ok = any(entry["topic_doc_match"] for entry in ranked[: min(6, len(ranked))])
        if not domain_ok:
            return [], "low_confidence_domain_mismatch"
        if (
            topic == "theoretical foundations"
            and len(question) < 500
            and symbol_text.strip()
            and top_score < 0.68
        ):
            return [], "protected_concise_theory_item"

        high_confidence = top_score >= 0.58 and (margin >= 0.035 or top.get("symbol_overlap", 0.0) >= 0.18)
        weak_formula_case = weak_context and formula_heavy and top_score >= 0.48
        if not (high_confidence or weak_formula_case):
            return [], "low_confidence"

        selected = []
        seen = set()
        for entry in ranked:
            chunk = entry["chunk"]
            dedupe_key = (chunk["doc_id"], chunk["type"], chunk.get("formula") or chunk_search_text(chunk)[:80])
            if dedupe_key in seen:
                continue
            if float(entry["final_score"]) < max(0.38, top_score - 0.22):
                continue
            selected.append(entry)
            seen.add(dedupe_key)
            if len(selected) >= max_chunks:
                break
        if not selected:
            return [], "no_selected_chunks"
        return selected, ""

    def _format_evidence_block(self, selected: list[dict], max_evidence_chars: int) -> str:
        header = (
            "Retrieved evidence from the public physics corpus. Use it only if it is relevant to the problem; "
            "if it conflicts with the problem statement or is unrelated, ignore it and solve from the question.\n"
        )
        blocks = [header]
        remaining = max_evidence_chars - len(header)
        for idx, entry in enumerate(selected, start=1):
            if remaining <= 200:
                break
            chunk = entry["chunk"]
            title = safe_text(chunk.get("title"), 120)
            doc_id = safe_text(chunk.get("doc_id"), 80)
            formula = safe_text(chunk.get("formula"), 260)
            excerpt = safe_text(chunk_search_text(chunk), MAX_EXCERPT_CHARS)
            if formula and formula not in excerpt:
                body = f"Formula: {formula}\nContext: {excerpt}"
            else:
                body = f"Context: {excerpt}"
            block = (
                f"[{idx}] {title} ({doc_id}, {chunk.get('type')}, score={float(entry['final_score']):.3f})\n"
                f"{body}\n"
            )
            if len(block) > remaining:
                block = block[: remaining - 3].rstrip() + "...\n"
            blocks.append(block)
            remaining -= len(block)
        text = "\n".join(blocks).strip()
        return text[:max_evidence_chars].rstrip()


def load_jsonl_chunks(index_dir: Path, trace: dict) -> list[dict]:
    chunks = []
    for filename in ("passage_chunks.jsonl", "formula_chunks.jsonl"):
        path = index_dir / filename
        try:
            with path.open(encoding="utf-8") as f:
                for line in f:
                    try:
                        raw = json.loads(line)
                        if isinstance(raw, dict):
                            chunks.append(normalize_chunk(raw, len(chunks)))
                    except Exception:
                        continue
        except Exception as exc:
            trace.setdefault("load_errors", []).append(
                f"{filename}_failed:{type(exc).__name__}"
            )
    return chunks


def normalize_chunk(raw: dict, idx: int) -> dict:
    chunk_type = str(raw.get("type") or "").strip().lower() or "passage"
    if chunk_type not in {"passage", "formula"}:
        chunk_type = "formula" if raw.get("formula") else "passage"
    return {
        "idx": idx,
        "type": chunk_type,
        "doc_id": safe_text(raw.get("doc_id"), 120),
        "title": safe_text(raw.get("title"), 160),
        "formula": safe_text(raw.get("formula"), 500),
        "text": safe_text(raw.get("text") or raw.get("context"), 2600),
    }


def chunk_search_text(chunk: dict) -> str:
    formula = chunk.get("formula") or ""
    text = chunk.get("text") or ""
    if formula and formula not in text:
        return f"{formula}\n{text}"
    return text or formula


def topic_doc_match(topic: str, chunk: dict) -> bool:
    hints = TOPIC_DOC_HINTS.get((topic or "").strip().lower())
    if not hints:
        return False
    haystack = f"{chunk.get('doc_id', '')} {chunk.get('title', '')}".lower()
    return any(hint in haystack for hint in hints)


def has_formula_request(question: str) -> bool:
    text = (question or "").lower()
    markers = (
        "formula",
        "expression",
        "equation",
        "energy level",
        "spectrum",
        "commutation",
        "derive",
        "calculate",
    )
    return any(marker in text for marker in markers)
