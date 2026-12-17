# RAG CLI — LangChain + ChromaDB

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![CI](https://github.com/Aditthan-07/Rag-CLI/actions/workflows/ci.yml/badge.svg)](https://github.com/Aditthan-07/Rag-CLI/actions)
[![Tests](https://img.shields.io/badge/Tests-19%20Passed-brightgreen.svg)](tests/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A high-performance command-line RAG (Retrieval-Augmented Generation) system that ingests **PDF**, **TXT**, and **MD** files, computes vector embeddings, stores them in a local ChromaDB-compatible vector store, and lets you query them semantically from your terminal.

No external API keys required — embeddings and ranking run 100% locally via TF-IDF, Okapi BM25, and Hybrid Reciprocal Rank Fusion (RRF).

---

## Setup (PowerShell / Windows)

```powershell
# 1. Navigate to the project folder
cd Rag-CLI

# 2. Create a virtual environment
python -m venv venv

# 3. Activate it
venv\Scripts\activate

# If activation is blocked on Windows, run this once then retry:
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser

# 4. Install dependencies (or install as editable CLI via pyproject.toml)
pip install -r requirements.txt
# Optional editable install for `rag-cli` command:
pip install -e .
```

> ⚠️ Use Python from [python.org](https://python.org), not the Microsoft Store version — the Store version breaks `venv`.

---

## Usage

### 1. Ingest documents (Incremental & Cached)

Drop your `.pdf`, `.txt`, or `.md` files into the `docs/` folder, then run:

```powershell
python rag.py ingest
```

The ingestion pipeline automatically hashes file content (MD5) and skips re-indexing unmodified documents.

Force a complete re-index from scratch (clears existing DB):

```powershell
python rag.py ingest --reset
```

Ingest with custom chunk sizing, overlap, or database directory:

```powershell
python rag.py --db ./custom_db ingest --chunk-size 500 --chunk-overlap 80
```

Ingest keeping raw stopwords without filtering:

```powershell
python rag.py ingest --keep-stopwords
```

---

### 2. Interactive chat

Start an interactive retrieval session:

```powershell
python rag.py chat
```

Select ranking algorithm, top-k chunks, and metadata filtering:

```powershell
python rag.py chat --algorithm hybrid
python rag.py chat --algorithm bm25
python rag.py chat --filter best_practices
python rag.py chat -k 4 --min-score 0.10
```

Type `exit` or `quit` to stop.

---

### 3. One-shot query & Export

Perform a semantic query using Hybrid RRF (default), Okapi BM25, or TF-IDF:

```powershell
# Hybrid Reciprocal Rank Fusion (Default)
python rag.py query "What is ChromaDB used for?"

# Two-Stage Contextual Re-Ranking
python rag.py query "What is ChromaDB used for?" --rerank

# Okapi BM25 Retrieval Algorithm
python rag.py query "What is ChromaDB used for?" --algorithm bm25

# Standard TF-IDF Cosine Similarity
python rag.py query "What is ChromaDB used for?" --algorithm tfidf

# Restrict query to a specific document source
python rag.py query "What are the chunking strategies?" --filter best_practices
```

Export results directly to structured JSON or Markdown:

```powershell
python rag.py query "What are the chunking strategies?" --export results.json
python rag.py query "What are the chunking strategies?" --export results.md
```

---

### 4. LLM Prompt Synthesis (Context Injection)

Generate a grounded prompt with citations ready for piping into local LLMs (e.g. Ollama, llama.cpp):

```powershell
# Standalone prompt generation
python rag.py prompt "How does ChromaDB initialize?" -k 3 --rerank

# Direct pipe to Ollama or local LLM CLI
python rag.py prompt "What are RAG evaluation metrics?" | ollama run llama3
```

Or print prompt directly alongside query results:

```powershell
python rag.py query "What is RAG?" --synthesize
```

---

### 5. Vector store management (`info`, `list-docs`, `delete-doc`)

```powershell
# Store statistics
python rag.py info

# List indexed documents and chunk counts
python rag.py list-docs

# Delete a document's chunks and re-fit remaining embeddings
python rag.py delete-doc intro_to_rag.txt
```

---

### 6. Running Automated Tests & Lint

Run the automated test suite and Ruff lint checks:

```powershell
python -m pytest -q
ruff check --select E9,F rag.py eval_benchmark.py tests
python eval_benchmark.py
```

### Retrieval Evaluation Benchmark

`eval_benchmark.py` compares **TF-IDF**, **Okapi BM25**, and **Hybrid RRF + Reranking** offline across the bundled `docs/` corpus and reports `Hit Rate@3`, `MRR@3`, and average query latency.

---

## Project Structure

```
Rag-CLI/
├── .github/
│   └── workflows/
│       └── ci.yml             # GitHub Actions lint + multi-OS/Python CI
├── rag.py                     # Main CLI application & multi-engine retrieval core
├── pyproject.toml             # Package metadata, rag-cli entrypoint & Ruff config
├── requirements.txt           # Runtime & test dependencies
├── LICENSE                    # MIT License
├── docs/                      # Drop your PDF / TXT / MD files here
│   ├── intro_to_rag.txt       # Sample RAG architecture guide
│   ├── chroma_cheatsheet.txt    # ChromaDB reference notes
│   ├── rag_best_practices.md  # Chunking & embedding selection guide
│   ├── vector_indexing_hnsw.md# HNSW graph indexing deep-dive
│   ├── rag_evaluation.md      # Evaluation metrics & RAG triad framework
│   ├── chunking_tradeoffs.md  # Chunk sizing & boundary trade-offs
│   └── reranking_strategies.md# Two-stage re-ranking architecture
├── tests/                     # Automated unit and integration tests
│   └── test_rag.py            # Test suite for loaders, BM25, RRF, re-ranker & CLI
└── db/                        # Vector store database (auto-created on ingest)
```

---

## How It Works

| Step | What happens |
|------|-------------|
| **Load** | `load_document` reads your `.pdf` (via `pypdf`), `.txt`, and `.md` files with UTF-8/BOM sanitization |
| **Cache** | MD5 document hashing detects changes and skips unchanged files on subsequent runs |
| **Split** | `split_text` chunks them (800 chars, 100 overlap) respecting word/newline boundaries |
| **Filter** | Stopwords filtering removes low-information terms to increase sparse retrieval precision |
| **Embed** | Local TF-IDF and BM25 compute sparse-dense representations locally |
| **Store** | Persists vectors, content hashes, and metadata locally in `./db` |
| **Retrieve** | Triple-mode: Hybrid RRF, Okapi BM25, or Cosine TF-IDF similarity search |
| **Export** | Outputs query results via `--json` (stdout) or `--export` (.json / .md) with citations |

---

## Config (top of `rag.py`)

```python
CHROMA_DIR    = "./db"
DOCS_DIR      = "./docs"
EMBED_DIM     = 1024
CHUNK_SIZE    = 800
CHUNK_OVERLAP = 100
```

Tune `CHUNK_SIZE` / `CHUNK_OVERLAP` for your document density.

---

## Upgrading to Dense Embeddings

TF-IDF and BM25 run fast and require zero GPU/model downloads. For deep dense semantic similarity, swap in `sentence-transformers`:

```powershell
pip install sentence-transformers langchain-huggingface
```

Then replace the embedder in `rag.py` with:

```python
from langchain_huggingface import HuggingFaceEmbeddings
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
```

The first run will download the model (~90 MB) and cache it locally. Fully offline after that.

---

## Common Issues

| Problem | Fix |
|---|---|
| `activate` is blocked | Run `Set-ExecutionPolicy RemoteSigned -Scope CurrentUser` |
| `python` not found | Reinstall from python.org with "Add to PATH" checked |
| `(venv)` missing from prompt | Re-run `venv\Scripts\activate` |
| Added new docs | Run `python rag.py ingest` (incremental) or `python rag.py ingest --reset` |
