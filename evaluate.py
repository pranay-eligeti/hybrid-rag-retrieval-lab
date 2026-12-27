"""Reproducible evaluation with the real models.

    python evaluate.py retrieval   -> results/retrieval.json
    python evaluate.py answers     -> results/answers.json   (needs Ollama)
    python evaluate.py summarise   -> recompute summaries from the stored outputs

Splits: data/dev_questions.json is used to pick the rerank-gate threshold.
data/gold.json (30 answerable) and data/unanswerable.json (15) are test sets;
no model parameter or prompt was tuned on them. Which policy ships as the default
was decided after seeing their results (see shipped_default in the output).
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
import platform
from pathlib import Path
import statistics
import time

from pipeline import DEFAULT_MIN_RERANK_SCORE, DEFAULT_TOP_K, build_pipeline
from rag import DATA, RERANK_DEPTH, RRF_K, Retriever, evaluate, load_pages

RESULTS = Path(__file__).resolve().parent / "results"
POLICIES = ("rerank_gate_only", "llm_and_citation_check", "combined")
LABELS = {"bm25": "BM25", "dense": "dense", "rrf": "hybrid (RRF)", "reranked": "hybrid + rerank"}


def read(name: str) -> list[dict]:
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def environment() -> dict:
    from importlib.metadata import version

    return {"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "python": platform.python_version(), "os": platform.system(), "cpu_count": os.cpu_count(),
            "torch_threads": os.getenv("RAG_TORCH_THREADS") or "torch default",
            "packages": {p: version(p) for p in ("torch", "transformers", "sentence-transformers")},
            "note": "Developer laptop that was also running other work; latencies are indicative only."}


def write(name: str, payload: dict) -> None:
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / name).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")


def table(rows: dict[str, dict]) -> None:
    print(f"{'method':<34} {'R@1':>6} {'R@3':>6} {'R@5':>6} {'MRR':>6}")
    for name, m in rows.items():
        print(f"{name:<34} {m['recall@1']:6.3f} {m['recall@3']:6.3f} {m['recall@5']:6.3f} {m['mrr']:6.3f}")


def stage_latency(rag, questions: list[str]) -> dict:
    retriever = rag.retriever
    stages: dict[str, list[float]] = {"bm25": [], "dense": [], "rerank_top10": []}
    from rag import cosine, tokens

    for question in questions:
        start = time.perf_counter()
        retriever.ranked(retriever.bm25_scores(tokens(question)))
        stages["bm25"].append(time.perf_counter() - start)
        start = time.perf_counter()
        vector = retriever.embedding.encode([question])[0]
        retriever.ranked({p: cosine(vector, v) for p, v in retriever.vectors.items()})
        stages["dense"].append(time.perf_counter() - start)
        candidates = [retriever.pages[p].searchable for p in list(retriever.pages)[:RERANK_DEPTH]]
        start = time.perf_counter()
        retriever.reranker.score(question, candidates)
        stages["rerank_top10"].append(time.perf_counter() - start)
    return {name: {"median_ms": round(statistics.median(v) * 1000, 2), "max_ms": round(max(v) * 1000, 2)}
            for name, v in stages.items()}


def run_retrieval() -> None:
    rag = build_pipeline(backend="models")
    gold = read("gold.json")
    learned = evaluate(rag, gold)
    baseline = evaluate(Retriever(load_pages()), gold)
    rows = {LABELS[m]: learned[m] for m in LABELS}
    rows.update({"lexical baseline: hashed dense": baseline["dense"],
                 "lexical baseline: hybrid (RRF)": baseline["rrf"],
                 "lexical baseline: heuristic rerank": baseline["reranked"]})
    per_question = []
    for row in gold:
        ranks = rag.rankings(row["question"])
        per_question.append({**row, "gold_rank": {
            LABELS[m]: (r.index(row["gold_page"]) + 1 if row["gold_page"] in r else None) for m, r in ranks.items()}})
    latency = stage_latency(rag, [r["question"] for r in gold])
    write("retrieval.json", {
        "command": "python evaluate.py retrieval", "environment": environment(),
        "models": {"embedding": rag.retriever.embedding.name, "reranker": rag.reranker.name},
        "parameters": {"rrf_k": RRF_K, "rerank_depth": RERANK_DEPTH, "bm25_k1": 1.2, "bm25_b": 0.75,
                       "tuned_on_test": False},
        "corpus": {"pages": len(rag.pages), "chunks": len(rag.chunks), "questions": len(gold),
                   "authored_fictional": True},
        "metrics": rows, "latency_per_query": latency, "per_question": per_question})
    table(rows)
    print("latency:", latency)


def choose_threshold(scored: list[tuple[float, bool]]) -> tuple[float, float]:
    """Cut maximising balanced accuracy on dev (refuse if score < cut); ties -> lowest cut."""
    values = sorted({s for s, _ in scored})
    cuts = [values[0] - 1] + [(a + b) / 2 for a, b in zip(values, values[1:])] + [values[-1] + 1]
    positives = sum(y for _, y in scored)
    negatives = len(scored) - positives

    def balanced(cut: float) -> float:
        return (sum(y and s >= cut for s, y in scored) / positives
                + sum(not y and s < cut for s, y in scored) / negatives) / 2

    best = max(cuts, key=lambda c: (balanced(c), -c))
    return round(best, 2), balanced(best)


def collect(rag, rows: list[dict]) -> list[dict]:
    records = []
    for row in rows:
        start = time.perf_counter()
        result = rag.answer(row["question"], DEFAULT_TOP_K)
        records.append({**row, "seconds": round(time.perf_counter() - start, 2), "reason": result.reason,
                        "answer": None if result.refused else result.text, "citations": result.citations,
                        "retrieved": result.retrieved, "top_rerank_score": round(result.top_score, 3),
                        "model_output": result.raw})
    return records


def refused(record: dict, policy: str, cut: float) -> bool:
    gated = record["top_rerank_score"] < cut
    model = record["reason"] != "answered"
    return {"rerank_gate_only": gated, "llm_and_citation_check": model, "combined": gated or model}[policy]


def grounding(answered: list[dict]) -> dict:
    return {
        "answered": len(answered),
        "all_cited_pages_were_retrieved": sum(all(c["page_id"] in r["retrieved"] for c in r["citations"])
                                              for r in answered),
        "gold_page_cited": sum(any(c["page_id"] == r["gold_page"] for c in r["citations"]) for r in answered),
        "gold_page_cited_with_verbatim_quote": sum(
            any(c["page_id"] == r["gold_page"] and c["quote_verified"] for c in r["citations"]) for r in answered),
        "every_quote_verbatim": sum(all(c["quote_verified"] for c in r["citations"]) for r in answered),
        "cites_a_non_gold_page": sum(any(c["page_id"] != r["gold_page"] for c in r["citations"]) for r in answered)}


def summarise(answerable: list[dict], unanswerable: list[dict], cut: float) -> dict:
    summary = {}
    for policy in POLICIES:
        entry = {"unanswerable_refused": sum(refused(r, policy, cut) for r in unanswerable),
                 "unanswerable_total": len(unanswerable),
                 "answerable_wrongly_refused": sum(refused(r, policy, cut) for r in answerable),
                 "answerable_total": len(answerable)}
        entry["unanswerable_refused_by_category"] = {
            category: f"{sum(refused(r, policy, cut) for r in unanswerable if r['category'] == category)}/{n}"
            for category, n in Counter(r["category"] for r in unanswerable).items()}
        entry["grounding_of_answered_answerable"] = grounding(
            [r for r in answerable if not refused(r, policy, cut)])
        summary[policy] = entry
    summary["llm_outcomes_on_answerable"] = dict(Counter(r["reason"] for r in answerable))
    summary["llm_outcomes_on_unanswerable"] = dict(Counter(r["reason"] for r in unanswerable))
    return summary


def finalise(payload: dict) -> None:
    """(Re)compute every summary from the stored model outputs and save them."""
    cut = payload["threshold"]["min_rerank_score"]
    dev = payload["dev_records"]
    payload["threshold"].pop("default_in_code", None)
    payload["shipped_default"] = {
        "policy": "llm_and_citation_check", "min_rerank_score": DEFAULT_MIN_RERANK_SCORE,
        "selected_after_seeing_test_results": True,
        "reason": "The pre-planned dev-calibrated gate did not transfer to the test questions."}
    payload["dev_summary"] = summarise([r for r in dev if r["gold_page"]],
                                       [{**r, "category": "dev"} for r in dev if not r["gold_page"]], cut)
    payload["test_summary"] = summarise(payload["answerable_records"], payload["unanswerable_records"], cut)
    write("answers.json", payload)
    print(json.dumps({"threshold": payload["threshold"], "test": payload["test_summary"],
                      "seconds_per_question": payload["seconds_per_question"]}, indent=2))


def run_answers() -> None:
    from llm import DEFAULT_MODEL, NUM_CTX

    rag = build_pipeline(backend="models", min_rerank_score=None)  # policies are scored offline
    dev = collect(rag, read("dev_questions.json"))
    cut, dev_accuracy = choose_threshold([(r["top_rerank_score"], r["gold_page"] is not None) for r in dev])
    answerable = collect(rag, read("gold.json"))
    unanswerable = collect(rag, read("unanswerable.json"))
    seconds = [r["seconds"] for r in answerable + unanswerable]
    finalise({
        "command": "python evaluate.py answers", "environment": environment(),
        "models": {"llm": os.getenv("RAG_LLM_MODEL") or DEFAULT_MODEL, "num_ctx": NUM_CTX,
                   "embedding": rag.retriever.embedding.name, "reranker": rag.reranker.name},
        "top_k": DEFAULT_TOP_K,
        "threshold": {"min_rerank_score": cut, "chosen_on": "data/dev_questions.json",
                      "dev_balanced_accuracy_gate_only": round(dev_accuracy, 3)},
        "scoring": {
            "refused": "no answer returned (rerank score below threshold, model says unsupported, or citations rejected)",
            "citation_check": "every cited page ID must be among the retrieved pages and at least one quote "
                              "must occur word for word in the cited page",
            "not_measured": "whether the answer sentence is logically entailed by its quote"},
        "seconds_per_question": {"median": statistics.median(seconds), "max": max(seconds)},
        "dev_records": dev, "answerable_records": answerable, "unanswerable_records": unanswerable})


def run_summarise() -> None:
    payload = json.loads((RESULTS / "answers.json").read_text(encoding="utf-8"))
    if "llm_stage_seconds" in payload:  # field name used by the first run
        payload["seconds_per_question"] = payload.pop("llm_stage_seconds")
    finalise(payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["retrieval", "answers", "summarise"])
    {"retrieval": run_retrieval, "answers": run_answers, "summarise": run_summarise}[parser.parse_args().what]()
