# Atlas RAG Studio — Multi-Modal RAG

A no-login document intelligence application built to demonstrate a complete retrieval-augmented generation workflow: ingestion, chunking, dense + sparse indexing, hybrid retrieval, source-grounded answers, and retrieval evaluation.

## What it does

- Upload PDF, DOCX, PPTX, TXT, Markdown, CSV, XLSX and JSON files.
- Extract content by page / slide / paragraph / table row.
- Split large documents into configurable overlapping chunks.
- Generate dense embeddings using SentenceTransformers and index with FAISS (NumPy exact-search fallback).
- Build a BM25 sparse index for exact terms, names, identifiers and domain vocabulary.
- Combine ranked lists with weighted Reciprocal Rank Fusion (RRF), reducing score-scale mismatch.
- Inspect retrieval ranks, individual chunks, dense scores and lexical scores.
- Ask questions with visible source passages and citations.
- Optionally generate grounded answers with Gemini, OpenAI-compatible APIs or Ollama. Retrieval works without an API key.
- Run a simple user-judged NDCG@k evaluation workflow.

## Run locally

Python 3.10+ recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit. There is no login or account setup.

The default embedding model is `sentence-transformers/all-MiniLM-L6-v2`; it is downloaded on first use and cached by Streamlit. Set `EMBEDDING_MODEL` to use another SentenceTransformers-compatible model.

## Optional answer generation

| Provider | Configuration |
|---|---|
| Gemini | Enter a Gemini API key in the sidebar; default model `gemini-2.5-flash` |
| OpenAI-compatible | Enter API key and model name |
| Ollama | Run Ollama locally, pull a model, and configure `OLLAMA_BASE_URL` if needed |
| Retrieval only | No credentials; retrieve and inspect cited passages |

Keys are entered per session and are not persisted by the application.

## Retrieval architecture

1. **Parsing:** file-specific extractors preserve page, slide, sheet and row provenance.
2. **Chunking:** word-budget chunking with overlap keeps context boundaries and chunk IDs inspectable.
3. **Dense retrieval:** normalized sentence embeddings; FAISS inner-product search is equivalent to cosine ranking for normalized vectors.
4. **Sparse retrieval:** BM25Okapi token-level ranking handles exact terms and rare identifiers.
5. **Fusion:** weighted reciprocal rank fusion combines the two ranked candidate sets.
6. **Evidence:** returned passages retain source name, location and chunk identifiers for citation.
7. **Evaluation:** user-judged relevance grades produce NDCG@k for a query.

## Important scope

This starter currently handles text-bearing documents and extracts text/tables/slides. It does **not** yet embed images, run OCR on scanned PDFs, or perform visual similarity search. The name “Multi-Modal RAG” is the intended direction; image OCR and image embeddings are clear extensions and are not claimed as already implemented. The app is session-scoped; content is not durably stored across restarts and should not be treated as secure private document storage.

## Deploy

The repository includes a Streamlit Cloud-compatible entry point. Deploy by selecting this GitHub repository and setting the main file path to `app.py`. For Render, use:

- Build command: `pip install -r requirements.txt`
- Start command: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`

The embedding model download can take time on first boot. A persistent disk / external vector store is recommended for larger production deployments.

## Project goals

The point is not to claim a fabricated accuracy score. The app exposes the retrieval pipeline so it can be tested on real documents and judged query sets. Report NDCG, Recall@k, latency and indexing cost on a documented benchmark before presenting model performance numbers.
