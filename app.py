"""Streamlit demo: streamlit run app.py

RAG_APP_BACKEND=offline runs without model downloads or Ollama.
"""
from __future__ import annotations

import os
from pathlib import Path
import tempfile

import streamlit as st

from ingest import load_documents
from pipeline import DEFAULT_TOP_K, RagPipeline, build_pipeline

METHOD_LABELS = {"bm25": "BM25", "dense": "Dense", "rrf": "Hybrid (RRF)", "reranked": "Hybrid + rerank"}


@st.cache_resource(show_spinner="Loading models and indexing...")
def bundled(backend: str) -> RagPipeline:
    return build_pipeline(backend=backend)


@st.cache_resource(show_spinner="Indexing uploaded documents...")
def uploaded(backend: str, files: tuple[tuple[str, bytes], ...]) -> RagPipeline:
    with tempfile.TemporaryDirectory() as directory:
        for name, content in files:
            (Path(directory) / Path(name).name).write_bytes(content)
        pages = load_documents(Path(directory))
    base = bundled(backend)  # reuse the already loaded models
    return RagPipeline(pages, base.retriever.embedding if backend == "models" else None,
                       base.reranker, base.llm)


st.set_page_config(page_title="Hybrid RAG with page citations", layout="wide")
st.title("Hybrid RAG with page-level citations")

default = os.getenv("RAG_APP_BACKEND", "models")
backend = st.sidebar.radio("Backend", ["models", "offline"], index=["models", "offline"].index(default),
                           help="offline = hashed lexical vectors and extractive excerpts, no learned models")
top_k = st.sidebar.slider("Pages given to the answerer", 1, 5, DEFAULT_TOP_K)
files = st.sidebar.file_uploader("Your own PDF / Markdown / text (optional)", type=["pdf", "md", "txt"],
                                 accept_multiple_files=True)
if not files:
    st.sidebar.caption("Using the bundled 18-page handbook of a fictional makerspace.")

question = st.text_input("Question", "What should I do when the airflow light goes amber during a laser cut?")

if st.button("Ask", type="primary"):
    try:
        rag = uploaded(backend, tuple((f.name, f.getvalue()) for f in files)) if files else bundled(backend)
        with st.spinner("Retrieving and answering..."):
            result = rag.answer(question, top_k)
            hits = rag.search(question, top_k)
            rankings = rag.rankings(question)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        st.error(str(exc))
        st.stop()

    if result.refused:
        st.warning(f"{result.text} (reason: {result.reason})")
    elif rag.llm is None:
        st.info("Extractive mode: best passage quoted verbatim, not a generated answer.")
        st.write(result.text)
    else:
        st.success(result.text)
    for citation in result.citations:
        mark = "quote found on page" if citation["quote_verified"] else "quote NOT found on page"
        st.markdown(f"**[{citation['page_id']}]** ({mark})")
        st.caption(citation["quote"])

    st.subheader("Retrieved evidence")
    if not hits:
        st.write("Nothing retrieved.")
    for hit in hits:
        score = "" if hit.score is None else f" | cross-encoder score {hit.score:.2f}"
        with st.expander(f"{hit.page_id} - {hit.title}{score}"):
            st.write(hit.text)

    st.subheader("Top 5 pages by retrieval method")
    st.table({METHOD_LABELS[m]: (r[:5] + [""] * 5)[:5] for m, r in rankings.items()})
