# 30-second demo

Start the app beforehand (`streamlit run app.py`) with Ollama running, and ask one question so the
models are loaded.

1. Ask: *What should I do when the airflow light goes amber during a laser cut?*
   Point at the answer, the `OPS-03` citation and the quoted sentence found on that page.
2. Ask: *Where do I put equipment when I bring it back from a loan?*
   Open the method table: BM25 misses the page, reranking puts `OPS-05` first.
3. Ask: *How much money is the replacement fee for a lost entry badge?*
   The handbook does not say, so the app refuses and shows the reason.

Terminal fallback without any model:
`python pipeline.py ask "Which identifier do I register for Cedar-Devices?" --backend offline`
