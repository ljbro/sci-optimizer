# RAG Environment

This directory is a read-only knowledge resource for fair CMPhysBench harness experiments. It is not benchmark answer data and must not be edited by autonomous optimization steps.

## Runtime

Use the existing local environment; do not download models or Python packages during Codex edit steps.

```text
RAG Python: /inspire/qb-ilm/project/cq-scientific-cooperation-zone/chenjia-CZXS25210233/CMPhysBench/.rag_env_system/bin/python
Embedding model: /inspire/qb-ilm/project/cq-scientific-cooperation-zone/chenjia-CZXS25210233/CMPhysBench/bge-m3
```

The iteration controller also sets:

```text
CMPHYSBENCH_RAG_PYTHON=/inspire/qb-ilm/project/cq-scientific-cooperation-zone/chenjia-CZXS25210233/CMPhysBench/.rag_env_system/bin/python
CMPHYSBENCH_BGE_M3_PATH=/inspire/qb-ilm/project/cq-scientific-cooperation-zone/chenjia-CZXS25210233/CMPhysBench/bge-m3
HF_HUB_OFFLINE=1
TRANSFORMERS_OFFLINE=1
```

Installed capabilities include `rank-bm25`, `scikit-learn`, `sentence-transformers`, `transformers`, CPU `torch`, `numpy`, and `scipy`.

## Quick Checks

BM25 indexes are already serialized as `bm25_corpus.pkl` in each index directory.

```bash
"$CMPHYSBENCH_RAG_PYTHON" -c "import pickle; data=pickle.load(open('rag/index_17books/bm25_corpus.pkl','rb')); print(type(data['bm25']).__name__, len(data['chunks']))"
```

Load the local embedding model offline:

```bash
"$CMPHYSBENCH_RAG_PYTHON" -c "import os; from sentence_transformers import SentenceTransformer; m=SentenceTransformer(os.environ['CMPHYSBENCH_BGE_M3_PATH'], device='cpu'); e=m.encode(['BCS gap equation'], normalize_embeddings=True); print(e.shape)"
```

Dense embeddings for the RAG corpus are not precomputed in this resource. If dense retrieval is useful, prefer BM25 shortlisting followed by local `bge-m3` reranking of a small candidate set. Avoid full-corpus embedding generation inside a Codex edit step unless the harness adds explicit cache management and audit metadata.

## Indexes

Recommended broad default: `index_17books`.

| Directory | Formula chunks | Passage chunks | Intended use |
| --- | ---: | ---: | --- |
| `index` | 32936 | 1995 | Original 3-book index; smallest broad index. |
| `index_11books` | 125747 | 6552 | Original chunking over 11 books. |
| `index_17books` | 154943 | 7884 | Original chunking over 17 books; best broad default. |
| `index_section_3books` | 32905 | 1688 | Section-aware 3-book index. |
| `index_section_11books` | 125600 | 5460 | Section-aware 11-book index. |
| `index_theorem_3books` | 7019 | 1324 | Theorem/equation-block 3-book index. |
| `index_theorem_11books` | 29901 | 4356 | Theorem/equation-block 11-book index. |

Each index may contain:

- `passage_chunks.jsonl`: textbook passage chunks.
- `formula_chunks.jsonl`: formula, theorem, worked-example, or equation-oriented chunks.
- `bm25_corpus.pkl`: serialized BM25 object and chunk records.

## Fair Use

Allowed inputs for runtime retrieval or prompt conditioning are `question`, `symbol`, and `topic`. `topic` is non-label metadata and may be used for routing, retrieval, or prompt conditioning.

Never use `answer`, `final_answer`, validation/test outputs, validation/test labels, official evaluator internals, or item-ID lookup rules in runtime retrieval or prompts. Training labels may be inspected only in the declared training feedback for general error analysis; they must not be copied into prompts, retrieval corpora, cache rows, or per-ID rules.
