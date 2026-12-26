# 02 | Hybrid page-level RAG

A small, reproducible retrieval-augmented QA experiment over an **authored fictional** community makerspace operations handbook. The goal is to demonstrate retrieval evaluation and traceable answers, not to claim production-quality semantic search or real policy advice.

## Architecture

```mermaid
flowchart LR
    D["18 authored pages (stable page IDs)"] --> B["BM25 index"]
    D --> V["Dense vector index"]
    Q["Question"] --> B
    Q --> V
    B --> F["Reciprocal rank fusion"]
    V --> F
    F --> R["Top-10 feature rerank"]
    R --> K["Top-k evidence pages"]
    K --> E["Default: verbatim cited excerpt"]
    K --> G["Optional: local Ollama generation"]
    G --> C["Validate cited page IDs"]
    J["30 frozen gold page judgments"] --> M["Recall@k and MRR"]
    B --> M
    V --> M
    F --> M
    R --> M
```

- **Corpus:** `data/pages.json` contains 18 short pages with IDs OPS-01 through OPS-18. Each page is a retrieval unit; no fake PDF pagination or external data. Three pages are distractors with no designated gold question.
- **Judgments:** `data/gold.json` contains 30 unique, manually written questions, two per target page (15 distinct gold pages). Questions and labels were written before implementing or running retrieval. They include lexical queries and paraphrases. The set was not changed after seeing scores.
- **Sparse:** BM25 with k1=1.2, b=0.75, corpus document frequencies, and English token filtering. Zero-score pages are omitted.
- **Dense:** L2-normalized, signed 2,048-dimensional hashed word and within-word character n-gram features, with cosine similarity. Uses stable BLAKE2 hashes, not Python's randomized hash. This is an offline lexical feature baseline, **not a trained semantic embedding**. Optional Ollama replaces it with actual learned vectors.
- **Fusion:** RRF sums 1/(8 + rank) for each positive-score list where a page appears. It avoids mixing incomparable BM25 and cosine scales.
- **Reranking:** for the first 10 fused candidates, score = 0.85 * normalized RRF + 0.15 * IDF-weighted exact query-term coverage. The remaining order is preserved. This is an inspectable heuristic, not a cross-encoder.
- **Answer:** default returns the highest-ranked page verbatim plus its page citation; retrieved IDs/titles are printed separately. Offline abstention occurs for an empty query or no exact term overlap. Optional generation uses the top-k pages in a prompt and rejects answers with missing or unknown bracketed page IDs (except the exact abstention response). Citation validation is not claim-level verification.

## Setup and run (Windows PowerShell)

From this project directory, Python 3.14.6 was used. No packages, keys, servers, or network are needed for the default workflow. No requirements file is needed.

```powershell
python --version
python -B rag.py ask "What do I do if the laser airflow indicator turns amber?"
python -B rag.py eval
python -B -m unittest discover -s tests -v
```

Optional: local Ollama integration (not required for offline setup). Install Ollama separately if needed; start its loopback service (e.g. `ollama serve` in another terminal if not running). Model pulls need internet and disk space; explicitly choose whether to download these models.

```powershell
ollama pull nomic-embed-text
python -B rag.py --embed-model nomic-embed-text eval
python -B rag.py --embed-model nomic-embed-text ask "How do I store opened nylon filament?"

ollama pull llama3.2:1b
python -B rag.py --embed-model nomic-embed-text ask "How do I store opened nylon filament?" --answer-model llama3.2:1b
```

Uses stdlib HTTP to 127.0.0.1:11434 (/api/embed, /api/generate) only, with no proxy. No silent fallback: a connection/model/citation error exits nonzero. The backend reports its name. Model availability and output depend on the local Ollama installation.

## Actual offline evaluation (Python 3.14.6)

Executed `python -B rag.py eval` on the 18 pages and all 30 frozen questions:

| Method | Recall@1 | Recall@3 | Recall@5 | MRR |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 0.733 (22/30) | 0.767 (23/30) | 0.800 (24/30) | 0.758 |
| Dense hash baseline | 0.600 (18/30) | 0.800 (24/30) | 0.833 (25/30) | 0.721 |
| RRF | 0.733 (22/30) | 0.800 (24/30) | 0.833 (25/30) | 0.786 |
| RRF + feature rerank | 0.733 (22/30) | 0.800 (24/30) | 0.833 (25/30) | 0.786 |

Recall@k = fraction of questions whose single gold page appears within the first k results. MRR = average reciprocal position of the gold page over the entire returned ranking; missing pages contribute zero. All four methods use identical pages and questions.

Interpretation: RRF improves MRR by ~0.028 and R@3 by one question compared with BM25. The feature reranker did **not** improve these aggregate metrics. Dense alone loses top-1 accuracy. Six questions miss the gold page in the reranked top three. For example, "Where do I put equipment when I bring it back from a loan?" targets OPS-05 (tool lending) but the top three are OPS-07, OPS-17, OPS-09; lexical features miss the borrow/loan paraphrase. This is a tiny authored development benchmark, not an independent held-out evaluation; improvements may not generalize.

## Test and demo evidence

Executed `python -B -m unittest discover -s tests -v`: **13 tests passed** (0.802 s in one captured run). Tests cover fixture integrity, tokenization, vector normalization/repeatability, BM25, deterministic ranking, fusion and reranking candidates, excerpts and citations, abstention, exact metric math, CLI, and optional transport/citation contracts with explicitly mocked responses. No real model was invoked. Ollama executable was found on the host, but its loopback port was not reachable; no model downloads or service startup were attempted.

Captured demo output from the amber airflow question:

```text
Embedding: hash-word-char (offline lexical baseline)
Top retrieved excerpt (not generated): Before firing the laser, turn on the fume extractor and confirm that the airflow indicator is green. If the indicator changes to amber during a cut, press pause and notify the floor steward. The exhaust filter is changed by maintenance staff, not by machine users. [OPS-03]
Retrieved pages:
  OPS-03: Laser cutter ventilation
  OPS-12: Dust collection maintenance
  OPS-18: Training room computer accounts
```

`python -B rag.py ask "zzunrelatedqq"` returned "No matching evidence found. Try a more specific question." with no retrieved pages.

## Cost, tradeoffs and limitations

- Offline: $0 API cost, CPU-only, no dependency installs. Optional local models have $0 external inference API cost but nonzero download, CPU/GPU, RAM, disk, electricity and latency costs; not benchmarked here. The generation model is optional because extractive mode is deterministic and cheap.
- The in-memory index stores N x d vector coordinates and token counts; per-question exact cosine scan is O(Nd), ranking O(N log N). At 18 pages this is simple and inspectable. Python float/list memory is larger than packed float arrays. A large corpus would need persisted embeddings, batching, profiling, and possibly ANN or a vector database. Each CLI invocation rebuilds the index.
- Hash collisions, shared substrings and stopword filtering cause false positives; the dense backend is not semantic understanding. Similarity and fusion scores are not calibrated probabilities. The no-overlap rule can reject valid paraphrases; unrelated queries sharing a word may still return a wrong page.
- Single gold page per question and authored corpus omit multi-page answers, adversarial and overlapping judgments, long-document chunking, and real user query distribution. No answer-quality labels, automated factual entailment, citation completeness, or security benchmark. A page citation can point to a real page yet fail to support a claim.
- Local LLM prompting is not a security boundary. Use trusted public/personal sample documents only; production would need instruction isolation, evaluation, access control, privacy review, and a separate held-out dataset. No production latency or cost claim is made.

## 30-second interview demo

1. Run the amber airflow `ask` command above: point to OPS-03 and open its text in `data/pages.json`.
2. Run `eval`: show 30 prewritten gold judgments and the four baseline/fusion metric rows.
3. Explain: RRF blends rankings without score calibration; heuristic reranking did not help. The real embedding/generation paths are optional local inference, while offline uses a clearly named lexical baseline. Next: test paraphrases with learned embeddings on independent relevance judgments.

Files: `rag.py` (pipeline and CLI), `data/pages.json`, `data/gold.json`, `tests/test_rag.py`, and this README. Standalone; no shared code or employer data.
