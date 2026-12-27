# Hybrid RAG with page-level citations

Ask a question of a set of documents and get a short answer that names the page it came from,
or an explicit "I could not find supporting evidence". Everything runs locally: BM25 and MiniLM
retrieval, a cross-encoder reranker and `qwen3:4b` through Ollama.

**Use case:** a handbook or policy manual where an unsupported answer is worse than no answer.

```mermaid
flowchart LR
    D["PDF / MD / TXT / JSON"] --> C["Page-aware chunking"]
    C --> B["BM25"]
    C --> V["all-MiniLM-L6-v2"]
    Q["Question"] --> B
    Q --> V
    B --> F["Reciprocal rank fusion"]
    V --> F
    F --> R["Cross-encoder rerank of top 10"]
    R -- "top 3 pages" --> L["qwen3:4b, JSON: supported, answer, citations with quotes"]
    L -- "not supported" --> X["Refuse"]
    L --> K{"Cited pages retrieved and a quote found on the page?"}
    K -- no --> X
    K -- yes --> A["Answer with page citations"]
```

## Setup

Python 3.11. Models download from Hugging Face on first use (or point `RAG_EMBED_MODEL` and
`RAG_RERANK_MODEL` at local copies). Generated answers need [Ollama](https://ollama.com) with
`ollama pull qwen3:4b`; 4096 context tokens are requested.

```bash
pip install -r requirements.txt
python pipeline.py ask "What should I do if the laser airflow indicator turns amber?"
python pipeline.py search "Where do I put borrowed equipment when I bring it back?"
python pipeline.py ask "How should nylon be stored?" --docs path/to/your.pdf
streamlit run app.py
```

No downloads at all: add `--backend offline` (or `RAG_APP_BACKEND=offline`). That mode uses
**hashed lexical vectors, which are not semantic embeddings**, a heuristic reranker, and quotes
the best passage instead of generating an answer.

## Data and splits

- Corpus: `data/pages.json`, 18 short pages from the handbook of a **fictional** makerspace.
- `data/gold.json`: 30 questions with one gold page each, written for the first version and left unedited.
- `data/unanswerable.json`: 15 questions the handbook does not answer (12 near-topic, 3 off-topic).
- `data/dev_questions.json`: 24 separate questions (12 answerable, 12 not), used only to choose
  the optional rerank-gate threshold. No model parameter or prompt was tuned: BM25 `k1=1.2, b=0.75` and RRF `k=8` date
  from the first version (before any learned model), rerank depth is 10, top 3 pages go to the model.

## Retrieval results

`python evaluate.py retrieval` writes [results/retrieval.json](results/retrieval.json). 30 questions.

| Method | Recall@1 | Recall@3 | Recall@5 | MRR |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 0.733 | 0.767 | 0.800 | 0.758 |
| Dense (MiniLM) | 0.900 | 1.000 | 1.000 | 0.944 |
| Hybrid (RRF) | 0.800 | 0.867 | 0.933 | 0.852 |
| **Hybrid + cross-encoder rerank** | **0.967** | **1.000** | **1.000** | **0.983** |
| Lexical baseline: hashed dense | 0.600 | 0.800 | 0.833 | 0.721 |
| Lexical baseline: hybrid + heuristic rerank | 0.733 | 0.800 | 0.833 | 0.786 |

- **Plain fusion was worse than dense alone.** Equal-weight RRF lets BM25's misses on paraphrased
  questions pull good dense results down. The reranker recovers this. I did not reweight the
  fusion after seeing the numbers.
- One question is one 0.033 step, so the gap between dense and reranked (two questions at rank 1) is small.
- Median per query, one torch thread on a busy laptop: BM25 0.24 ms, dense 65 ms, reranking 10
  candidates 864 ms. The reranker is the expensive stage.

## Grounding and refusal

`python evaluate.py answers` runs `qwen3:4b` on all three question files and writes
[results/answers.json](results/answers.json) with every model output;
`python evaluate.py summarise` recomputes the tables from it.

**How an answer is scored.** A question counts as *refused* if nothing is returned: the model says
the evidence does not support an answer, it cites a page that was not retrieved, or none of its
quotes occurs word for word on the cited page (a quote of the page title alone does not count).
*Grounded* below means exactly that every cited page was retrieved and at least one quote was found
on its page; in the recorded run every quote was. It does not mean the sentence is logically
entailed by the quote.

**Refusal policies** (test sets; 30 answerable, 15 unanswerable):

| Policy | Unanswerable refused | Answerable wrongly refused |
| --- | ---: | ---: |
| Cross-encoder score gate only | 12/15 | **23/30** |
| **LLM + citation check (default)** | **13/15** | **0/30** |
| Gate, then LLM + citation check | 15/15 | 23/30 |

**The planned design did not work.** The plan was to refuse cheaply when the best cross-encoder
score fell below a threshold calibrated on the dev split. On dev the cut (0.75) was perfect:
12/12 and 12/12. On the test questions it refused 23 of 30 answerable ones. The dev questions were
worded much closer to the pages (answerable scores from 2.0 to 8.1) than the original 30
(-10.7 to 6.3), which overlap the unanswerable range, so no cut separates them. The gate is
therefore off by default (`--min-rerank-score` enables it). **That default was chosen after seeing
these test results**, so the 0/30 and 13/15 figures are not an independent estimate for it.

**The 30 answers under the default policy:**

- 30/30 answered; 30/30 cite the gold page and only the gold page; 30/30 quotes found verbatim.
- 28/30 are correct when read against the page ([results/manual_review.json](results/manual_review.json),
  reviewed by the AI assistant that built this and re-checked by a second AI pass, not by a human).
- The two wrong ones show the limit of citation checking: each cites a real sentence from the right
  page. Asked "Will a design I left in Downloads still be there tomorrow morning?", the model
  answered **"Yes"** and quoted the sentence saying Downloads is cleared nightly. Asked how to recover
  credit for **tomorrow's** class, it gave the rule for cancelling more than 48 hours ahead instead of
  the waiting-list rule that applies inside that window.
- The two unanswerable questions that were answered: how often the exhaust filter is replaced
  (it replied with *who* replaces it) and whether cryptocurrency is accepted (it inferred "No").

Time per question was 8 s median, 17 s maximum, on a laptop with an RTX 3050 (4 GB) that was busy
with other work.

## Tests

```bash
python -m pytest -q
```

CI installs `requirements-ci.txt` (no torch) and uses fake encoder, reranker and LLM fixtures.
Real-model tests run only when the model directories are set (`RAG_TEST_OLLAMA=1` adds the LLM one).

## Trade-offs and limitations

- **The corpus is tiny and authored.** 18 pages of one or two hundred characters, questions written
  by the same AI-assisted process as the pages, one gold page each. High scores here show the
  pipeline works; they do not predict quality on real manuals. With one chunk per page, chunking has
  no effect on these numbers (it is covered by unit tests only).
- Citation checking proves that a quoted sentence exists on a retrieved page, **not** that the answer
  follows from it. There is no entailment check.
- Refusal depends on the small LLM judging support. The optional score gate needs calibration on
  questions that are worded like real ones; see above for what happens otherwise.
- Retrieved text is placed in the prompt. The system prompt says to treat it as data, which is not a
  security boundary against hostile documents.
- PDF support is text extraction only: no OCR, tables or layout handling.
- The index is rebuilt in memory on each start and searched exhaustively. A larger corpus needs
  persisted vectors and an ANN index.

## Files

`rag.py` (BM25, fusion, reranking, metrics; still runs alone with the standard library),
`ingest.py`, `models.py`, `pipeline.py` (CLI and grounded answering), `llm.py` (Ollama client;
writes metadata-only events to `runs/llm_events.jsonl`), `evaluate.py`, `app.py`.
