# Advanced RAG with LangGraph

- `1_CRAG.py` Corrective RAG, `2_SRAG.py` Self RAG.

## Setup
1. Create a `.env` with `GROQ_API_KEY`, `MISTRAL_API_KEY`, `TAVILY_API_KEY`.
2. Put your PDF at `documents/Intro_to_ML.pdf` (or set `PDF_PATH` in `.env`).
3. Run `python 1_CRAG.py`. The Chroma index is built on first run and saved to `chroma_db/`.

Delete `chroma_db/` to rebuild the index after changing the PDF.

## Tests
`pytest test_1_CRAG.py` (offline). `RUN_LIVE=1 pytest -m live -s` calls the real APIs.
