"""Learned models: MiniLM bi-encoder and MS MARCO cross-encoder (CPU).

Set RAG_EMBED_MODEL / RAG_RERANK_MODEL to a local directory to avoid a hub
download. Defaults are the public Hugging Face model IDs.
"""
from __future__ import annotations

import os
from pathlib import Path

EMBED_ID = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_ID = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def limit_threads() -> None:
    """Optional RAG_TORCH_THREADS cap; helps a lot on an already busy CPU."""
    if os.getenv("RAG_TORCH_THREADS"):
        import torch

        torch.set_num_threads(int(os.environ["RAG_TORCH_THREADS"]))


def public_name(source: str, hub_id: str) -> str:
    """Name recorded in outputs: never expose a local filesystem path."""
    return hub_id if Path(source).exists() else source


class MiniLMEmbedding:
    """Learned sentence embeddings, L2-normalised."""

    def __init__(self, model: str | None = None):
        from sentence_transformers import SentenceTransformer

        limit_threads()
        source = model or os.getenv("RAG_EMBED_MODEL") or EMBED_ID
        self.model = SentenceTransformer(source, device="cpu")
        self.name = f"{public_name(source, EMBED_ID)} (learned embeddings)"

    def encode(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()


class CrossEncoderReranker:
    """Scores (query, passage) pairs jointly. Scores are raw logits, not probabilities."""

    def __init__(self, model: str | None = None):
        import torch
        from sentence_transformers import CrossEncoder

        limit_threads()
        source = model or os.getenv("RAG_RERANK_MODEL") or RERANK_ID
        self.model = CrossEncoder(source, device="cpu")
        self.identity = torch.nn.Identity()
        self.name = f"{public_name(source, RERANK_ID)} (cross-encoder)"

    def score(self, query: str, passages: list[str]) -> list[float]:
        scores = self.model.predict([(query, p) for p in passages],
                                    activation_fn=self.identity, show_progress_bar=False)
        return [float(s) for s in scores]
