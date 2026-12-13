from __future__ import annotations

import io
import json
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from pypdf import PdfReader
from docx import Document as DocxDocument
from pptx import Presentation
from rank_bm25 import BM25Okapi
from fastembed import TextEmbedding
from sklearn.metrics import ndcg_score

try:
    import faiss
except ImportError:
    faiss = None

st.set_page_config(page_title="Atlas RAG Studio", page_icon="🔎", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
h1,h2,h3{font-family:'Space Grotesk',sans-serif;letter-spacing:-.035em}
.stApp{background:linear-gradient(135deg,#f7f9ff 0%,#f4f7fb 55%,#f8fbff 100%)}
.block-container{padding-top:2rem;max-width:1500px}
.hero{padding:2rem 2.2rem;border:1px solid #dfe7fb;border-radius:24px;background:linear-gradient(110deg,#101d3c,#1c3970 62%,#315caa);color:white;margin-bottom:1.6rem}
.hero h1{color:white;font-size:2.7rem;margin:.2rem 0}
.hero p{color:#d9e5ff;font-size:1.05rem;max-width:880px}
.kpi{background:white;border:1px solid #e5eaf3;border-radius:18px;padding:1rem 1.2rem}
.kpi .value{font-size:1.8rem;font-weight:700;color:#17264a}
.kpi .label{font-size:.82rem;color:#6b7893}
.source{border:1px solid #e4eaf5;background:white;padding:1rem 1.2rem;border-radius:14px;margin:.7rem 0}
.source small{color:#61718f}
.pill{display:inline-block;padding:.2rem .55rem;border-radius:99px;background:#eaf1ff;color:#2853a0;font-size:.75rem;margin-right:.3rem}
</style>
<div class="hero">
 <div style="font-size:.78rem;letter-spacing:.16em;text-transform:uppercase;color:#a9c4ff;font-weight:700">Research-grade retrieval workspace</div>
 <h1>Atlas RAG Studio</h1>
 <p>Drop in a folder of documents, build a searchable knowledge base, and ask questions grounded in source passages. Hybrid BM25 + FAISS retrieval, transparent citations, chunk inspection and evaluation — no account required.</p>
</div>
""", unsafe_allow_html=True)

DEFAULT_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
MAX_FILE_MB = int(os.getenv("MAX_FILE_MB", "20"))
MAX_TOTAL_UPLOAD_MB = int(os.getenv("MAX_TOTAL_UPLOAD_MB", "40"))
MAX_CHUNKS = int(os.getenv("MAX_CHUNKS", "5000"))
SUPPORTED = {".pdf", ".docx", ".pptx", ".txt", ".md", ".csv", ".xlsx", ".json"}

def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def extract_file(name: str, data: bytes) -> list[dict[str, Any]]:
    ext = Path(name).suffix.lower()
    out: list[dict[str, Any]] = []
    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(data))
        for i, page in enumerate(reader.pages):
            txt = page.extract_text() or ""
            if txt.strip():
                out.append({"text": txt, "page": i + 1, "kind": "page"})
    elif ext == ".docx":
        doc = DocxDocument(io.BytesIO(data))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        for i, p in enumerate(paragraphs):
            out.append({"text": p, "page": i + 1, "kind": "paragraph"})
        for ti, table in enumerate(doc.tables, start=1):
            for ri, row in enumerate(table.rows, start=1):
                cells = [c.text.strip() for c in row.cells]
                if any(cells):
                    out.append({"text": " | ".join(cells), "page": f"table {ti}, row {ri}", "kind": "table"})
    elif ext == ".pptx":
        pres = Presentation(io.BytesIO(data))
        for i, slide in enumerate(pres.slides, start=1):
            chunks = []
            for shape in slide.shapes:
                if hasattr(shape, "text") and shape.text.strip():
                    chunks.append(shape.text)
                if shape.has_table:
                    for row in shape.table.rows:
                        chunks.append(" | ".join(cell.text for cell in row.cells))
            if chunks:
                out.append({"text": "\n".join(chunks), "page": i, "kind": "slide"})
    elif ext in {".txt", ".md"}:
        out.append({"text": data.decode("utf-8", errors="replace"), "page": 1, "kind": "text"})
    elif ext == ".csv":
        df = pd.read_csv(io.BytesIO(data)).fillna("")
        # Row records preserve table structure for retrieval over large tabular files.
        for i, row in df.iterrows():
            out.append({"text": " | ".join(f"{c}: {row[c]}" for c in df.columns), "page": int(i) + 1, "kind": "csv row"})
    elif ext == ".xlsx":
        book = pd.ExcelFile(io.BytesIO(data))
        for sheet in book.sheet_names:
            df = pd.read_excel(book, sheet_name=sheet).fillna("")
            for i, row in df.iterrows():
                out.append({"text": f"Sheet: {sheet}. " + " | ".join(f"{c}: {row[c]}" for c in df.columns), "page": f"{sheet}, row {i + 1}", "kind": "spreadsheet row"})
    elif ext == ".json":
        obj = json.loads(data.decode("utf-8", errors="replace"))
        flat = json.dumps(obj, ensure_ascii=False, indent=2)
        out.append({"text": flat, "page": 1, "kind": "json"})
    else:
        raise ValueError(f"Unsupported format: {ext}")
    return out

def make_chunks(records: list[dict[str, Any]], filename: str, chunk_size: int, overlap: int) -> list[dict[str, Any]]:
    chunks = []
    for rec in records:
        text = clean_text(str(rec["text"]))
        if not text:
            continue
        # Sentence-aware segmentation with token/word budget and overlap.
        sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
        current: list[str] = []
        count = 0
        chunk_no = 0
        for sentence in sentences:
            words = sentence.split()
            if not words:
                continue
            cursor = 0
            while cursor < len(words):
                take = words[cursor:cursor + chunk_size]
                if count + len(take) > chunk_size and current:
                    body = " ".join(current).strip()
                    chunk_no += 1
                    chunks.append({"text": body, "source": filename, "location": rec.get("page", 1), "kind": rec.get("kind", "text"), "chunk_id": chunk_no, "word_count": len(body.split())})
                    carry = body.split()[-overlap:] if overlap else []
                    current, count = carry, len(carry)
                remaining = chunk_size - count
                part = words[cursor:cursor + max(1, remaining)]
                current.extend(part)
                count += len(part)
                cursor += len(part)
                if count >= chunk_size:
                    body = " ".join(current).strip()
                    chunk_no += 1
                    chunks.append({"text": body, "source": filename, "location": rec.get("page", 1), "kind": rec.get("kind", "text"), "chunk_id": chunk_no, "word_count": len(body.split())})
                    carry = body.split()[-overlap:] if overlap else []
                    current, count = carry, len(carry)
        if current:
            body = " ".join(current).strip()
            chunk_no += 1
            chunks.append({"text": body, "source": filename, "location": rec.get("page", 1), "kind": rec.get("kind", "text"), "chunk_id": chunk_no, "word_count": len(body.split())})
    return chunks

@st.cache_resource(show_spinner="Loading embedding model…")
def load_embedder(model_name: str):
    return TextEmbedding(model_name=model_name, threads=1)

def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())

def build_index(chunks: list[dict[str, Any]], model_name: str):
    embedder = load_embedder(model_name)
    texts = [c["text"] for c in chunks]
    vectors = np.asarray(list(embedder.embed(texts, batch_size=8, parallel=1)), dtype="float32")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = vectors / np.maximum(norms, 1e-12)
    if faiss is not None:
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        dense = {"kind": "faiss", "index": index}
    else:
        dense = {"kind": "numpy", "vectors": vectors}
    bm25 = BM25Okapi([tokenize(t) for t in texts])
    return {"chunks": chunks, "vectors": vectors, "dense": dense, "bm25": bm25, "embedder": embedder, "model": model_name}

def hybrid_search(index: dict[str, Any], query: str, top_k: int, alpha: float, candidate_k: int):
    chunks = index["chunks"]
    qv = np.asarray(list(index["embedder"].embed([query], batch_size=1, parallel=1)), dtype="float32")
    qv /= np.maximum(np.linalg.norm(qv, axis=1, keepdims=True), 1e-12)
    if index["dense"]["kind"] == "faiss":
        dense_scores, dense_ids = index["dense"]["index"].search(qv, min(candidate_k, len(chunks)))
        dense_rank = {int(i): rank for rank, i in enumerate(dense_ids[0]) if i >= 0}
        dense_raw = {int(i): float(s) for i, s in zip(dense_ids[0], dense_scores[0]) if i >= 0}
    else:
        sims = (index["vectors"] @ qv[0])
        ids = np.argsort(sims)[::-1][:candidate_k]
        dense_rank = {int(i): rank for rank, i in enumerate(ids)}
        dense_raw = {int(i): float(sims[i]) for i in ids}
    sparse = np.asarray(index["bm25"].get_scores(tokenize(query)), dtype="float32")
    sparse_ids = np.argsort(sparse)[::-1][:candidate_k]
    sparse_rank = {int(i): rank for rank, i in enumerate(sparse_ids)}
    sparse_raw = {int(i): float(sparse[i]) for i in sparse_ids}
    # Reciprocal Rank Fusion prevents score-scale mismatch between cosine and BM25.
    fused: dict[int, float] = {}
    for i in set(dense_rank) | set(sparse_rank):
        score = 0.0
        if i in dense_rank:
            score += alpha / (60 + dense_rank[i] + 1)
        if i in sparse_rank:
            score += (1 - alpha) / (60 + sparse_rank[i] + 1)
        fused[i] = score
    ordered = sorted(fused, key=fused.get, reverse=True)[:top_k]
    result = []
    for i in ordered:
        c = dict(chunks[i])
        c.update({"score": fused[i], "dense_score": dense_raw.get(i, 0.0), "bm25_score": sparse_raw.get(i, 0.0), "dense_rank": dense_rank.get(i), "sparse_rank": sparse_rank.get(i)})
        result.append(c)
    return result

def make_prompt(question: str, results: list[dict[str, Any]]) -> str:
    ctx = "\n\n".join(f"[{i+1}] {r['source']} · {r['location']}\n{r['text']}" for i, r in enumerate(results))
    return f"""Answer using only the context below. If the answer is not supported, say that the uploaded documents do not contain enough information. Cite evidence inline using [1], [2], etc. Distinguish direct evidence from inference.

CONTEXT:
{ctx}

QUESTION: {question}

ANSWER:"""

def ask_llm(prompt: str, provider: str, api_key: str, model: str) -> str:
    if provider == "Ollama":
        import requests
        base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        response = requests.post(f"{base}/api/generate", json={"model": model, "prompt": prompt, "stream": False}, timeout=180)
        response.raise_for_status()
        return response.json().get("response", "")
    from openai import OpenAI
    client = OpenAI(api_key=api_key, base_url="https://generativelanguage.googleapis.com/v1beta/openai/" if provider == "Gemini" else None)
    response = client.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}], temperature=0.1)
    return response.choices[0].message.content or ""

if "index" not in st.session_state:
    st.session_state.index = None
if "file_names" not in st.session_state:
    st.session_state.file_names = []
if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    st.header("⚙️ Retrieval settings")
    model_name = st.text_input("Embedding model", value=DEFAULT_MODEL, help="SentenceTransformers model name. The default is a compact semantic embedding model.")
    chunk_size = st.slider("Chunk size (words)", 120, 900, 420, 20)
    overlap = st.slider("Chunk overlap (words)", 0, 160, 70, 10)
    top_k = st.slider("Top results", 2, 12, 5)
    candidate_k = st.slider("Candidate pool", 5, 40, 20, 1)
    alpha = st.slider("Dense retrieval weight", 0.0, 1.0, 0.55, 0.05, help="Remaining weight is given to BM25. Reciprocal Rank Fusion combines ranked lists.")
    st.caption("Dense: FAISS inner-product over normalized embeddings. Sparse: BM25. Fusion: weighted Reciprocal Rank Fusion.")
    st.divider()
    provider = st.selectbox("Answer generation", ["Retrieval only", "Gemini", "OpenAI-compatible API", "Ollama"])
    if provider == "Gemini":
        api_key = st.text_input("Gemini API key", type="password")
        llm_model = st.text_input("Model", value="gemini-2.5-flash")
    elif provider == "OpenAI-compatible API":
        api_key = st.text_input("API key", type="password")
        llm_model = st.text_input("Model", value="gpt-4o-mini")
    elif provider == "Ollama":
        api_key = ""
        llm_model = st.text_input("Model", value="llama3.1")
    else:
        api_key, llm_model = "", ""

tab_ingest, tab_ask, tab_lab, tab_eval = st.tabs(["📚 Knowledge base", "💬 Ask documents", "🧪 Retrieval lab", "📊 Evaluation"])

with tab_ingest:
    st.subheader("Build your knowledge base")
    st.write("Upload documents; Atlas extracts content, splits it into overlapping chunks, creates dense embeddings and builds a BM25 index. Your files stay in this session and are not stored in a user account.")
    uploaded = st.file_uploader("Add documents", type=[x[1:] for x in sorted(SUPPORTED)], accept_multiple_files=True)
    col1, col2 = st.columns([1, 2])
    with col1:
        build = st.button("⚡ Process documents & build indexes", type="primary", use_container_width=True, disabled=not uploaded)
    with col2:
        st.caption(f"Supported: {', '.join(sorted(SUPPORTED))} · Maximum {MAX_FILE_MB} MB per file")
    if build:
        try:
            total_upload_mb = sum(f.size for f in uploaded) / (1024 * 1024)
            if total_upload_mb > MAX_TOTAL_UPLOAD_MB:
                raise ValueError(f"Combined upload is {total_upload_mb:.1f} MB; this hosted demo allows {MAX_TOTAL_UPLOAD_MB} MB per indexing run.")
            with st.spinner("Extracting, chunking and indexing documents…"):
                all_chunks = []
                file_stats = []
                for f in uploaded:
                    if f.size > MAX_FILE_MB * 1024 * 1024:
                        st.warning(f"Skipped {f.name}: exceeds {MAX_FILE_MB} MB.")
                        continue
                    records = extract_file(f.name, f.getvalue())
                    chunks = make_chunks(records, f.name, chunk_size, overlap)
                    remaining = MAX_CHUNKS - len(all_chunks)
                    if len(chunks) > remaining:
                        chunks = chunks[:max(0, remaining)]
                        st.warning(f"Chunk limit reached; only {len(chunks)} chunks from {f.name} were indexed.")
                    all_chunks.extend(chunks)
                    file_stats.append({"file": f.name, "bytes": f.size, "extracted_units": len(records), "chunks": len(chunks)})
                if not all_chunks:
                    st.error("No readable text found. For scanned PDFs, run OCR before uploading or add OCR support in your deployment.")
                else:
                    st.session_state.index = build_index(all_chunks, model_name)
                    st.session_state.file_names = file_stats
                    st.success(f"Indexed {len(file_stats)} files into {len(all_chunks):,} chunks.")
        except Exception as exc:
            st.error(f"Indexing failed: {exc}")
    if st.session_state.index:
        ix = st.session_state.index
        c1, c2, c3, c4 = st.columns(4)
        for col, label, val in [(c1, "Documents", len(st.session_state.file_names)), (c2, "Chunks", f"{len(ix['chunks']):,}"), (c3, "Avg. words / chunk", int(np.mean([c['word_count'] for c in ix['chunks']]))), (c4, "Dense index", ix['dense']['kind'].upper())]:
            with col:
                st.markdown(f'<div class="kpi"><div class="label">{label}</div><div class="value">{val}</div></div>', unsafe_allow_html=True)
        st.markdown("#### File-level ingestion report")
        st.dataframe(pd.DataFrame(st.session_state.file_names), use_container_width=True, hide_index=True)
        with st.expander("Inspect chunks"):
            sample = st.selectbox("Choose a source", sorted({c["source"] for c in ix["chunks"]}))
            source_chunks = [c for c in ix["chunks"] if c["source"] == sample]
            n = st.slider("Chunk #", 1, len(source_chunks), 1, key="chunk_inspect")
            c = source_chunks[n-1]
            st.caption(f"Chunk {n} · {c['word_count']} words · {c['kind']} · location {c['location']}")
            st.write(c["text"])
    if st.button("Clear knowledge base", disabled=st.session_state.index is None):
        st.session_state.index = None
        st.session_state.file_names = []
        st.session_state.history = []
        st.rerun()

with tab_ask:
    st.subheader("Ask your documents")
    if not st.session_state.index:
        st.info("Build a knowledge base first in the Knowledge base tab.")
    else:
        question = st.text_area("Your question", placeholder="What are the main findings, and where are they discussed?", height=95)
        ask = st.button("Search & answer", type="primary", disabled=not question.strip())
        if ask:
            started = time.perf_counter()
            results = hybrid_search(st.session_state.index, question, top_k, alpha, candidate_k)
            retrieval_ms = (time.perf_counter() - started) * 1000
            answer = ""
            if provider == "Retrieval only":
                answer = "I found the following relevant passages. Review the cited source excerpts below to form an answer."
            elif provider == "Ollama" or api_key:
                try:
                    answer = ask_llm(make_prompt(question, results), provider, api_key, llm_model)
                except Exception as exc:
                    answer = f"Answer generation failed ({exc}). The retrieved source passages are still available below."
            else:
                answer = "Add an API key in the sidebar to enable generated answers. Retrieval and source citations work without a key."
            st.session_state.history.append({"question": question, "answer": answer, "results": results, "retrieval_ms": retrieval_ms})
        if st.session_state.history:
            entry = st.session_state.history[-1]
            st.markdown("### Answer")
            st.write(entry["answer"])
            st.caption(f"Hybrid retrieval completed in {entry['retrieval_ms']:.1f} ms · {len(entry['results'])} evidence passages")
            st.markdown("### Evidence & citations")
            for i, r in enumerate(entry["results"], 1):
                with st.container(border=True):
                    st.markdown(f"**[{i}] {r['source']}** · {r['kind']} · location {r['location']}")
                    st.write(r["text"])
                    st.caption(f"RRF {r['score']:.5f} · cosine {r['dense_score']:.3f} · BM25 {r['bm25_score']:.3f}")

with tab_lab:
    st.subheader("Retrieval lab")
    st.write("Inspect how lexical and semantic retrieval contribute to the final ranking. Useful for tuning chunking, candidate depth and fusion weights.")
    q = st.text_input("Test query", placeholder="Enter a query to inspect retrieval")
    if st.button("Run retrieval experiment", disabled=not (st.session_state.index and q.strip())):
        ix = st.session_state.index
        out = hybrid_search(ix, q, top_k, alpha, candidate_k)
        rows = []
        for rank, r in enumerate(out, 1):
            rows.append({"Final rank": rank, "Source": r["source"], "Chunk": r["chunk_id"], "RRF": round(r["score"], 6), "Dense rank": r["dense_rank"], "BM25 rank": r["sparse_rank"], "Cosine": round(r["dense_score"], 4), "BM25 score": round(r["bm25_score"], 4)})
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        for rank, r in enumerate(out, 1):
            with st.expander(f"#{rank} · {r['source']} · chunk {r['chunk_id']}"):
                st.write(r["text"])
    if not st.session_state.index:
        st.info("Index documents to start experimenting.")

with tab_eval:
    st.subheader("Retrieval evaluation")
    st.write("Create a small judged query set to compare ranking behaviour. Labels are relevance grades: 0 = irrelevant, 1 = partially relevant, 2 = relevant.")
    if not st.session_state.index:
        st.info("Build a knowledge base before evaluating retrieval.")
    else:
        with st.form("eval_form"):
            eval_q = st.text_input("Evaluation query", placeholder="What does the report say about model limitations?")
            relevance_text = st.text_area("Relevant chunk IDs (comma-separated, assign grade 2); optional partials as id:1", placeholder="0, 3, 8:1")
            eval_k = st.slider("NDCG@k", 2, min(10, len(st.session_state.index["chunks"])), min(5, len(st.session_state.index["chunks"])))
            submitted = st.form_submit_button("Evaluate this query", type="primary")
        if submitted and eval_q.strip():
            ranked = hybrid_search(st.session_state.index, eval_q, eval_k, alpha, candidate_k)
            grades = {}
            for item in relevance_text.split(","):
                item = item.strip()
                if not item: continue
                parts = item.split(":")
                try: grades[int(parts[0])] = int(parts[1]) if len(parts)>1 else 2
                except ValueError: pass
            ids = [next((i for i,c in enumerate(st.session_state.index["chunks"]) if c["source"]==r["source"] and c["chunk_id"]==r["chunk_id"]), -1) for r in ranked]
            true = np.asarray([[grades.get(i,0) for i in ids]], dtype=float)
            predicted = np.asarray([[1/(i+1) for i in range(len(ids))]], dtype=float)
            score = float(ndcg_score(true, predicted, k=min(eval_k, len(ids)))) if true.max() > 0 else 0.0
            st.metric(f"NDCG@{eval_k}", f"{score:.3f}")
            st.caption("This is a user-judged, per-query score. Add a diverse benchmark set before making model-level claims.")
            st.dataframe(pd.DataFrame([{"rank":i+1,"source":r["source"],"chunk":r["chunk_id"],"relevance":grades.get(ids[i],0),"text":r["text"][:220]+"…"} for i,r in enumerate(ranked)]), use_container_width=True, hide_index=True)

st.divider()
st.caption("Atlas RAG Studio · Hybrid retrieval research demo · Files are session-scoped. Use synthetic or public data for demos; do not upload sensitive documents to a public instance.")
