"""
RAG CLI — Command-line Retrieval-Augmented Generation system.
Supports PDF, TXT, and MD document ingestion, chunking, and local vector retrieval.
"""

import os
import re
import sys
import time
import json
import math
import shutil
import hashlib
import argparse
from collections import Counter
from typing import List, Dict, Any, Tuple, Optional, Set

# Ensure standard streams handle UTF-8 properly on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Configuration
CHROMA_DIR = os.environ.get("CHROMA_DIR", "./db")
DOCS_DIR = os.environ.get("DOCS_DIR", "./docs")
EMBED_DIM = 1024
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100

DEFAULT_STOPWORDS: Set[str] = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "as", "at", "be", "because", "been", "before", "being", "below",
    "between", "both", "but", "by", "could", "did", "do", "does", "doing", "down",
    "during", "each", "few", "for", "from", "further", "had", "has", "have", "having",
    "he", "her", "here", "hers", "herself", "him", "himself", "his", "how", "i",
    "if", "in", "into", "is", "it", "its", "itself", "just", "me", "more", "most",
    "my", "myself", "no", "nor", "not", "now", "of", "off", "on", "once", "only",
    "or", "other", "our", "ours", "ourselves", "out", "over", "own", "s", "same",
    "she", "should", "so", "some", "such", "than", "that", "the", "their", "theirs",
    "them", "themselves", "then", "there", "these", "they", "this", "those", "through",
    "to", "too", "under", "until", "up", "very", "was", "we", "were", "what", "when",
    "where", "which", "while", "who", "whom", "why", "with", "would", "you", "your",
    "yours", "yourself", "yourselves"
}

BANNER = r"""
=============================================================
   ___            ___      ____ _     ___ 
  | _ \  __ _  __/ __|    / ___| |   |_ _|
  |   / / _` || (_ | --- | |   | |    | | 
  |_|_\ \__,_| \___|      \____|___| |___|
  Local Semantic Retrieval-Augmented Generation Engine
=============================================================
"""


class LocalTFIDFEmbedder:
    """
    Local TF-IDF embedding generator that requires zero external API keys.
    Converts raw text chunks into normalized sparse-dense feature vectors.
    """
    def __init__(self, max_features: int = EMBED_DIM):
        self.max_features = max_features
        self.vocabulary: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}
        self.num_docs = 0

    def _tokenize(self, text: str, remove_stopwords: bool = True) -> List[str]:
        words = []
        token = []
        for char in text.lower():
            if char.isalnum():
                token.append(char)
            else:
                if token:
                    w = "".join(token)
                    if not remove_stopwords or (w not in DEFAULT_STOPWORDS and len(w) > 1):
                        words.append(w)
                    token = []
        if token:
            w = "".join(token)
            if not remove_stopwords or (w not in DEFAULT_STOPWORDS and len(w) > 1):
                words.append(w)
        return words

    def fit(self, documents: List[str], remove_stopwords: bool = True):
        """Fits vocabulary and computes inverse document frequencies (IDF)."""
        self.num_docs = len(documents)
        doc_freq = Counter()

        for doc in documents:
            tokens = set(self._tokenize(doc, remove_stopwords=remove_stopwords))
            for t in tokens:
                doc_freq[t] += 1

        most_common = doc_freq.most_common(self.max_features)
        self.vocabulary = {word: idx for idx, (word, _) in enumerate(most_common)}

        self.idf = {}
        for word, count in most_common:
            self.idf[word] = math.log((1 + self.num_docs) / (1 + count)) + 1.0

    def embed_query(self, text: str, remove_stopwords: bool = True) -> List[float]:
        """Generates embedding vector for a single query."""
        return self.embed_documents([text], remove_stopwords=remove_stopwords)[0]

    def embed_documents(self, documents: List[str], remove_stopwords: bool = True) -> List[List[float]]:
        """Transforms documents into L2-normalized TF-IDF vector embeddings."""
        embeddings = []
        dim = len(self.vocabulary) or self.max_features

        for doc in documents:
            vec = [0.0] * dim
            tokens = self._tokenize(doc, remove_stopwords=remove_stopwords)
            if not tokens or not self.vocabulary:
                embeddings.append(vec)
                continue

            tf = Counter(tokens)
            doc_len = len(tokens)

            for token, count in tf.items():
                if token in self.vocabulary:
                    idx = self.vocabulary[token]
                    tf_val = count / doc_len
                    vec[idx] = tf_val * self.idf.get(token, 1.0)

            # L2 normalization
            norm = math.sqrt(sum(x * x for x in vec))
            if norm > 0:
                vec = [x / norm for x in vec]
            embeddings.append(vec)

        return embeddings

    def save(self, path: str):
        """Serializes vocabulary and IDF metrics to disk."""
        data = {
            "vocabulary": self.vocabulary,
            "idf": self.idf,
            "num_docs": self.num_docs,
            "max_features": self.max_features,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)

    def load(self, path: str):
        """Loads vocabulary and IDF metrics from disk."""
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                self.vocabulary = data.get("vocabulary", {})
                self.idf = data.get("idf", {})
                self.num_docs = data.get("num_docs", 0)
                self.max_features = data.get("max_features", self.max_features)


class BM25Scorer:
    """
    Implements Okapi BM25 ranking algorithm with term frequency saturation
    and document length normalization penalty.
    """
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b

    def score_corpus(
        self,
        query_tokens: List[str],
        corpus_tokens: List[List[str]],
        idf: Dict[str, float]
    ) -> List[float]:
        """Calculates BM25 relevance scores for all documents in the corpus."""
        if not corpus_tokens:
            return []

        avgdl = sum(len(doc) for doc in corpus_tokens) / len(corpus_tokens)
        if avgdl == 0:
            avgdl = 1.0

        scores = []
        for doc in corpus_tokens:
            doc_len = len(doc)
            tf = Counter(doc)
            score = 0.0
            for term in query_tokens:
                if term in tf:
                    term_freq = tf[term]
                    term_idf = idf.get(term, 0.0)
                    numerator = term_freq * (self.k1 + 1.0)
                    denominator = term_freq + self.k1 * (1.0 - self.b + self.b * (doc_len / avgdl))
                    score += term_idf * (numerator / denominator)
            scores.append(score)
        return scores



def rerank_results(
    query: str,
    candidates: List[Tuple[Dict[str, Any], float]],
    top_k: int = 4
) -> List[Tuple[Dict[str, Any], float]]:
    """
    Second-stage contextual re-ranker.
    Combines base retrieval scores with exact term coverage and phrase proximity.
    """
    if not candidates:
        return []

    q_clean = query.lower().strip()
    q_words = re.findall(r"\w+", q_clean)
    if not q_words:
        return candidates[:top_k]

    reranked = []
    for chunk, base_score in candidates:
        text_lower = chunk["text"].lower()
        chunk_words = set(re.findall(r"\w+", text_lower))

        # 1. Exact query term coverage ratio using whole-word tokens
        matched_words = sum(1 for w in q_words if w in chunk_words)
        coverage_score = matched_words / len(q_words)

        # 2. Phrase match / bigram proximity bonus
        has_phrase = 1.0 if q_clean in text_lower else 0.0
        has_bigram = 0.5 if any(f"{q_words[i]} {q_words[i+1]}" in text_lower for i in range(len(q_words) - 1)) else 0.0
        proximity_score = max(has_phrase, has_bigram)

        # Composite score
        final_score = (0.40 * base_score) + (0.35 * coverage_score) + (0.25 * proximity_score)
        reranked.append((chunk, final_score))

    reranked.sort(key=lambda x: x[1], reverse=True)
    return reranked[:top_k]


class LocalVectorStore:
    """
    Vector database interface.
    Persists document chunks, metadata, content hashes, and embeddings locally in the DB directory.
    Supports incremental indexing, TF-IDF Cosine Similarity, Okapi BM25, and Hybrid RRF.
    """
    def __init__(self, db_dir: str = CHROMA_DIR):
        self.db_dir = db_dir
        self.data_file = os.path.join(db_dir, "collection_data.json")
        self.embedder_file = os.path.join(db_dir, "embedder.json")
        self.hashes_file = os.path.join(db_dir, "doc_hashes.json")
        self.embedder = LocalTFIDFEmbedder()
        self.bm25_scorer = BM25Scorer()
        self.chunks: List[Dict[str, Any]] = []
        self.doc_hashes: Dict[str, str] = {}
        self._load()

    def _load(self):
        if os.path.exists(self.data_file):
            try:
                with open(self.data_file, "r", encoding="utf-8") as f:
                    self.chunks = json.load(f)
                self.embedder.load(self.embedder_file)
            except Exception:
                self.chunks = []
        if os.path.exists(self.hashes_file):
            try:
                with open(self.hashes_file, "r", encoding="utf-8") as f:
                    self.doc_hashes = json.load(f)
            except Exception:
                self.doc_hashes = {}

    def save(self):
        os.makedirs(self.db_dir, exist_ok=True)
        with open(self.data_file, "w", encoding="utf-8") as f:
            json.dump(self.chunks, f, indent=2)
        with open(self.hashes_file, "w", encoding="utf-8") as f:
            json.dump(self.doc_hashes, f, indent=2)
        self.embedder.save(self.embedder_file)

    def reset(self):
        self.chunks = []
        self.doc_hashes = {}
        if os.path.exists(self.db_dir):
            shutil.rmtree(self.db_dir)
        os.makedirs(self.db_dir, exist_ok=True)

    def remove_document_chunks(self, file_path: str):
        """Removes existing chunks associated with a specific document prior to re-indexing."""
        self.chunks = [c for c in self.chunks if c.get("metadata", {}).get("source") != file_path]

    def delete_document(self, target: str, remove_stopwords: bool = True) -> int:
        """Removes chunks and cached hashes matching a source path or filename, re-fitting remaining embeddings."""
        target_norm = target.strip().lower()
        before = len(self.chunks)
        self.chunks = [
            c for c in self.chunks
            if target_norm not in c.get("metadata", {}).get("source", "").lower()
            and target_norm != c.get("metadata", {}).get("filename", "").lower()
        ]
        removed = before - len(self.chunks)
        if removed == 0:
            return 0

        self.doc_hashes = {
            k: v for k, v in self.doc_hashes.items()
            if target_norm not in k.lower() and os.path.basename(k).lower() != target_norm
        }

        if self.chunks:
            texts = [c["text"] for c in self.chunks]
            self.embedder.fit(texts, remove_stopwords=remove_stopwords)
            embeddings = self.embedder.embed_documents(texts, remove_stopwords=remove_stopwords)
            for chunk, emb in zip(self.chunks, embeddings):
                chunk["embedding"] = emb
        else:
            self.embedder = LocalTFIDFEmbedder()

        self.save()
        return removed

    def list_documents(self) -> List[Dict[str, Any]]:
        """Returns sorted metadata summaries for all indexed documents."""
        docs: Dict[str, Dict[str, Any]] = {}
        for chunk in self.chunks:
            meta = chunk.get("metadata", {})
            source = meta.get("source") or meta.get("filename", "unknown")
            fname = meta.get("filename", os.path.basename(source))
            if source not in docs:
                docs[source] = {"source": source, "filename": fname, "chunks": 0, "chars": 0}
            docs[source]["chunks"] += 1
            docs[source]["chars"] += len(chunk.get("text", ""))
        return sorted(docs.values(), key=lambda d: d["filename"].lower())

    def add_documents(self, documents: List[Dict[str, Any]], remove_stopwords: bool = True):
        """Indexes new document chunks and re-fits embeddings across the full corpus."""
        existing_docs = [c["text"] for c in self.chunks]
        all_docs = existing_docs + [d["text"] for d in documents]

        self.embedder.fit(all_docs, remove_stopwords=remove_stopwords)

        new_texts = [d["text"] for d in documents]
        new_embeddings = self.embedder.embed_documents(new_texts, remove_stopwords=remove_stopwords)

        for d, emb in zip(documents, new_embeddings):
            d["embedding"] = emb
            self.chunks.append(d)

        if existing_docs:
            updated_existing = self.embedder.embed_documents(existing_docs, remove_stopwords=remove_stopwords)
            for chunk, emb in zip(self.chunks[:len(existing_docs)], updated_existing):
                chunk["embedding"] = emb

        self.save()

    def _filter_chunks(self, source_filter: Optional[str] = None) -> List[Dict[str, Any]]:
        """Filters chunks by source document name if filter criteria is specified."""
        if not source_filter:
            return self.chunks
        filter_lower = source_filter.lower()
        return [
            c for c in self.chunks
            if filter_lower in c.get("metadata", {}).get("filename", "").lower()
            or filter_lower in c.get("metadata", {}).get("source", "").lower()
        ]

    def similarity_search(
        self,
        query: str,
        k: int = 4,
        min_score: float = 0.0,
        source_filter: Optional[str] = None,
        remove_stopwords: bool = True
    ) -> List[Tuple[Dict[str, Any], float]]:
        """Computes cosine similarity against eligible chunks and returns top-k matches filtered by min_score."""
        eligible_chunks = self._filter_chunks(source_filter)
        if not eligible_chunks:
            return []

        q_vec = self.embedder.embed_query(query, remove_stopwords=remove_stopwords)
        q_norm = math.sqrt(sum(x * x for x in q_vec))
        if q_norm == 0:
            return [(eligible_chunks[i], 0.0) for i in range(min(k, len(eligible_chunks)))]

        scores = []
        for chunk in eligible_chunks:
            c_vec = chunk.get("embedding", [])
            if not c_vec or len(c_vec) != len(q_vec):
                dot = 0.0
            else:
                dot = sum(a * b for a, b in zip(q_vec, c_vec))
            if dot >= min_score:
                scores.append((chunk, dot))

        scores.sort(key=lambda item: item[1], reverse=True)
        return scores[:k]

    def bm25_search(
        self,
        query: str,
        k: int = 4,
        min_score: float = 0.0,
        source_filter: Optional[str] = None,
        remove_stopwords: bool = True
    ) -> List[Tuple[Dict[str, Any], float]]:
        """Computes BM25 relevance scores for eligible chunks and returns top-k matches."""
        eligible_chunks = self._filter_chunks(source_filter)
        if not eligible_chunks:
            return []

        q_tokens = self.embedder._tokenize(query, remove_stopwords=remove_stopwords)
        if not q_tokens:
            return [(eligible_chunks[i], 0.0) for i in range(min(k, len(eligible_chunks)))]

        corpus_tokens = [self.embedder._tokenize(c["text"], remove_stopwords=remove_stopwords) for c in eligible_chunks]
        raw_scores = self.bm25_scorer.score_corpus(q_tokens, corpus_tokens, self.embedder.idf)

        max_score = max(raw_scores) if raw_scores else 0.0
        normalized_scores = []
        for chunk, score in zip(eligible_chunks, raw_scores):
            norm_score = (score / max_score) if max_score > 0 else 0.0
            if norm_score >= min_score:
                normalized_scores.append((chunk, norm_score))

        normalized_scores.sort(key=lambda item: item[1], reverse=True)
        return normalized_scores[:k]

    def hybrid_search(
        self,
        query: str,
        k: int = 4,
        min_score: float = 0.0,
        source_filter: Optional[str] = None,
        remove_stopwords: bool = True,
        rrf_k: int = 60
    ) -> List[Tuple[Dict[str, Any], float]]:
        """Combines TF-IDF and BM25 search results using Reciprocal Rank Fusion (RRF)."""
        eligible_chunks = self._filter_chunks(source_filter)
        if not eligible_chunks:
            return []

        total_eligible = len(eligible_chunks)
        tfidf_res = self.similarity_search(query, k=total_eligible, min_score=0.0, source_filter=source_filter, remove_stopwords=remove_stopwords)
        bm25_res = self.bm25_search(query, k=total_eligible, min_score=0.0, source_filter=source_filter, remove_stopwords=remove_stopwords)

        rrf_scores: Dict[str, float] = {}
        chunk_map: Dict[str, Dict[str, Any]] = {}

        for rank, (chunk, _) in enumerate(tfidf_res, start=1):
            cid = chunk["id"]
            chunk_map[cid] = chunk
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (rrf_k + rank))

        for rank, (chunk, _) in enumerate(bm25_res, start=1):
            cid = chunk["id"]
            chunk_map[cid] = chunk
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (rrf_k + rank))

        max_possible = 2.0 / (rrf_k + 1.0)
        final_results = []
        for cid, rrf_val in rrf_scores.items():
            normalized = min(1.0, rrf_val / max_possible)
            if normalized >= min_score:
                final_results.append((chunk_map[cid], normalized))

        final_results.sort(key=lambda item: item[1], reverse=True)
        return final_results[:k]

    def search(
        self,
        query: str,
        k: int = 4,
        min_score: float = 0.0,
        algorithm: str = "hybrid",
        source_filter: Optional[str] = None,
        remove_stopwords: bool = True,
        rerank: bool = False
    ) -> List[Tuple[Dict[str, Any], float]]:
        """Dispatches search based on algorithm choice, optionally running second-stage re-ranking."""
        algo = algorithm.lower()
        fetch_k = max(k * 3, 10) if rerank else k
        base_min = 0.0 if rerank else min_score

        if algo == "bm25":
            results = self.bm25_search(query, k=fetch_k, min_score=base_min, source_filter=source_filter, remove_stopwords=remove_stopwords)
        elif algo == "hybrid":
            results = self.hybrid_search(query, k=fetch_k, min_score=base_min, source_filter=source_filter, remove_stopwords=remove_stopwords)
        else:
            results = self.similarity_search(query, k=fetch_k, min_score=base_min, source_filter=source_filter, remove_stopwords=remove_stopwords)

        if rerank:
            reranked = rerank_results(query, results, top_k=len(results))
            return [(c, s) for c, s in reranked if s >= min_score][:k]
        return results[:k]


def load_txt(file_path: str) -> str:
    """Reads text from a plain text or markdown file, stripping BOM if present."""
    with open(file_path, "r", encoding="utf-8-sig", errors="replace") as f:
        return f.read()


def load_pdf(file_path: str) -> str:
    """Extracts text from a PDF file using pypdf if available."""
    try:
        from pypdf import PdfReader
        reader = PdfReader(file_path)
        pages_text = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text()
            if text:
                pages_text.append(text)
        return "\n\n".join(pages_text)
    except ImportError:
        raise ImportError(
            "pypdf is required to parse PDF documents. Install it with: pip install pypdf"
        )


def load_document(file_path: str) -> str:
    """Dispatches to appropriate loader based on file extension."""
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"Target document '{file_path}' does not exist.")

    ext = os.path.splitext(file_path)[1].lower()
    if ext in [".txt", ".md"]:
        return load_txt(file_path)
    elif ext == ".pdf":
        return load_pdf(file_path)
    else:
        raise ValueError(f"Unsupported file format '{ext}'. Only .pdf, .txt, and .md are supported.")


def split_text(text: str, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Splits long document text into overlapping chunks respecting line or word boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size.")

    if not text or not text.strip():
        return []

    text = text.strip()
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        if end < len(text):
            window = text[start:end]
            last_newline = window.rfind("\n")
            last_space = window.rfind(" ")
            break_point = max(last_newline, last_space)
            chunk_end = start + break_point if break_point > chunk_size // 2 else end
            chunk = text[start:chunk_end]
            next_start = max(start + 1, chunk_end - chunk_overlap)
        else:
            chunk = text[start:]
            next_start = len(text)

        chunk_clean = chunk.strip()
        if chunk_clean:
            chunks.append(chunk_clean)

        if next_start >= len(text):
            break
        start = next_start

    return chunks


def discover_documents(target_path: str) -> List[str]:
    """Finds all supported documents (.pdf, .txt, .md) in the specified file or directory path."""
    supported = [".pdf", ".txt", ".md"]
    if os.path.isfile(target_path):
        ext = os.path.splitext(target_path)[1].lower()
        if ext in supported:
            return [target_path]
        return []

    found = []
    if os.path.isdir(target_path):
        for root, _, files in os.walk(target_path):
            for file in files:
                ext = os.path.splitext(file)[1].lower()
                if ext in supported:
                    found.append(os.path.join(root, file))
    return sorted(found)


def ingest(
    target_path: str = DOCS_DIR,
    reset: bool = False,
    remove_stopwords: bool = True,
    db_dir: str = CHROMA_DIR,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
):
    """Loads documents incrementally, splits into chunks, and stores into the vector database."""
    start_time = time.time()
    print(BANNER)
    print(f"[*] Initializing ingestion pipeline (Target: {target_path})")
    store = LocalVectorStore(db_dir=db_dir)

    if reset:
        print("[!] Reset flag provided. Clearing existing vector database...")
        store.reset()

    doc_files = discover_documents(target_path)
    if not doc_files:
        print(f"[!] No valid .pdf, .txt, or .md documents discovered in '{target_path}'.")
        return

    print(f"[+] Discovered {len(doc_files)} candidate document(s).")
    all_new_chunks = []
    skipped_count = 0

    for file_path in doc_files:
        try:
            content = load_document(file_path)
            content_hash = hashlib.md5(content.encode("utf-8", errors="replace")).hexdigest()
            base_name = os.path.basename(file_path)

            if not reset and store.doc_hashes.get(file_path) == content_hash:
                print(f"  -> Unchanged: '{base_name}' (cached, skipped)")
                skipped_count += 1
                continue

            # If modified or new, clear old chunks for this document
            store.remove_document_chunks(file_path)
            store.doc_hashes[file_path] = content_hash

            path_hash = hashlib.md5(os.path.abspath(file_path).encode("utf-8")).hexdigest()[:8]
            chunks = split_text(content, chunk_size, chunk_overlap)
            for i, chunk_text in enumerate(chunks):
                all_new_chunks.append({
                    "id": f"{base_name}_{path_hash}_chunk_{i}",
                    "text": chunk_text,
                    "metadata": {
                        "source": file_path,
                        "filename": base_name,
                        "chunk_index": i,
                        "total_chunks": len(chunks),
                        "char_count": len(chunk_text),
                    }
                })
            print(f"  -> Processed '{base_name}': {len(chunks)} chunks created.")
        except Exception as e:
            print(f"  [X] Failed to process '{file_path}': {e}")

    if all_new_chunks:
        print(f"[*] Updating vector index for {len(all_new_chunks)} new/modified chunks...")
        store.add_documents(all_new_chunks, remove_stopwords=remove_stopwords)
        elapsed = time.time() - start_time
        print(f"[SUCCESS] Ingestion finished in {elapsed:.2f}s! Total chunks in DB: {len(store.chunks)} (Skipped unchanged: {skipped_count}).")
    elif skipped_count > 0:
        elapsed = time.time() - start_time
        print(f"[SUCCESS] Ingestion finished in {elapsed:.2f}s! All {skipped_count} document(s) are already up to date.")
    else:
        print("[!] No chunks were produced.")


def format_search_results(results: List[Tuple[Dict[str, Any], float]], algorithm: str = "tfidf", rerank: bool = False):
    """Utility to print search results in a clean, readable format."""
    if not results:
        print("\n[!] No matching document chunks exceeded the relevance threshold.")
        return

    tag = f"{algorithm.upper()}+RERANK" if rerank else algorithm.upper()
    for rank, (chunk, score) in enumerate(results, start=1):
        meta = chunk.get("metadata", {})
        fname = meta.get("filename", "unknown")
        idx = meta.get("chunk_index", 0)
        tot = meta.get("total_chunks", 1)
        sim_pct = max(0.0, score * 100)

        print(f"\n[Result #{rank}] Relevance: {sim_pct:.1f}% ({tag}) | Source: {fname} (chunk {idx + 1}/{tot})")
        print("~" * 60)
        lines = chunk["text"].splitlines()
        for line in lines:
            print(f"  {line}")
    return



def synthesize_prompt(
    query: str,
    results: List[Tuple[Dict[str, Any], float]],
    system_prompt: Optional[str] = None
) -> str:
    """
    Constructs an LLM-ready prompt with grounded context chunks and strict citation constraints.
    """
    default_sys = (
        "You are an expert AI assistant answering questions using retrieved reference documents.\n"
        "Instructions:\n"
        "1. Rely strictly on the facts present in the CONTEXT below.\n"
        "2. Do NOT extrapolate, hallucinate, or assume information not supported by the context.\n"
        "3. If the context does not contain sufficient details to answer, reply: 'I do not have enough information from the provided documents.'\n"
        "4. Include inline citations to the sources using the format [Doc: <filename>, Chunk: <index>]."
    )
    sys_instruction = system_prompt or default_sys

    context_blocks = []
    for rank, (chunk, score) in enumerate(results, start=1):
        meta = chunk.get("metadata", {})
        fname = meta.get("filename", "unknown")
        idx = meta.get("chunk_index", 0) + 1
        tot = meta.get("total_chunks", 1)
        sim_pct = max(0.0, score * 100)
        context_blocks.append(
            f"--- Context [{rank}] (Source: {fname}, Chunk: {idx}/{tot}, Confidence: {sim_pct:.1f}%) ---\n"
            f"{chunk.get('text', '').strip()}"
        )

    context_str = "\n\n".join(context_blocks) if context_blocks else "No relevant context found."

    prompt = (
        f"{sys_instruction}\n\n"
        f"==================== CONTEXT ====================\n"
        f"{context_str}\n"
        f"=================================================\n\n"
        f"User Question: {query}\n\n"
        f"Grounded Response:"
    )
    return prompt


def format_json_results(
    query_text: str,
    results: List[Tuple[Dict[str, Any], float]],
    algorithm: str = "hybrid",
) -> str:
    """Serializes retrieval matches into a clean JSON string for CLI piping."""
    payload = {
        "query": query_text,
        "algorithm": algorithm,
        "results_count": len(results),
        "results": [
            {
                "rank": rank,
                "score": round(float(score), 4),
                "source": chunk.get("metadata", {}).get("filename", "unknown"),
                "chunk_index": chunk.get("metadata", {}).get("chunk_index", 0),
                "text": chunk.get("text", ""),
            }
            for rank, (chunk, score) in enumerate(results, start=1)
        ],
    }
    return json.dumps(payload, indent=2)


def export_results(query_text: str, results: List[Tuple[Dict[str, Any], float]], export_path: str):
    """Exports retrieved chunks to a JSON or Markdown file."""
    ext = os.path.splitext(export_path)[1].lower()
    data = {
        "query": query_text,
        "results_count": len(results),
        "results": [
            {
                "rank": rank,
                "score": float(f"{score:.4f}"),
                "relevance_pct": float(f"{max(0.0, score * 100):.1f}"),
                "source": chunk.get("metadata", {}).get("filename", "unknown"),
                "chunk_index": chunk.get("metadata", {}).get("chunk_index", 0),
                "total_chunks": chunk.get("metadata", {}).get("total_chunks", 1),
                "text": chunk.get("text", ""),
            }
            for rank, (chunk, score) in enumerate(results, start=1)
        ]
    }
    if ext == ".json":
        with open(export_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        print(f"\n[+] Results exported to JSON: {export_path}")
    else:
        with open(export_path, "w", encoding="utf-8") as f:
            f.write(f"# RAG Query Results: \"{query_text}\"\n\n")
            f.write(f"**Total Matches**: {len(results)}\n\n---\n\n")
            for item in data["results"]:
                f.write(f"### Result #{item['rank']} (Relevance: {item['relevance_pct']}%) — `{item['source']}` (chunk {item['chunk_index'] + 1}/{item['total_chunks']})\n\n")
                f.write(f"```text\n{item['text']}\n```\n\n")
        print(f"\n[+] Results exported to Markdown: {export_path}")


def query_store(
    query_text: str,
    k: int = 4,
    min_score: float = 0.0,
    export_path: Optional[str] = None,
    algorithm: str = "hybrid",
    source_filter: Optional[str] = None,
    remove_stopwords: bool = True,
    rerank: bool = False,
    synthesize: bool = False,
    json_output: bool = False,
    db_dir: str = CHROMA_DIR,
):
    """Performs one-shot semantic search, prints formatted results, and optionally exports."""
    if k < 1:
        raise ValueError("top_k (-k/--top-k) must be a positive integer >= 1.")

    store = LocalVectorStore(db_dir=db_dir)
    if not store.chunks:
        if json_output:
            print(format_json_results(query_text, [], algorithm=algorithm))
        else:
            print("[!] Vector database is empty. Please run 'python rag.py ingest' first.")
        return

    start_time = time.time()
    results = store.search(
        query_text,
        k=k,
        min_score=min_score,
        algorithm=algorithm,
        source_filter=source_filter,
        remove_stopwords=remove_stopwords,
        rerank=rerank,
    )

    if json_output:
        print(format_json_results(query_text, results, algorithm=algorithm))
        if export_path:
            export_results(query_text, results, export_path)
        return

    filter_info = f" [filter: '{source_filter}']" if source_filter else ""
    print(f"\n[QUERY] \"{query_text}\" (retrieving top-{k} chunks via {algorithm.upper()}{filter_info})\n" + "-" * 60)
    format_search_results(results, algorithm=algorithm, rerank=rerank)
    elapsed = (time.time() - start_time) * 1000

    q_tokens = set(store.embedder._tokenize(query_text, remove_stopwords=remove_stopwords))
    matched_vocab = [t for t in q_tokens if t in store.embedder.vocabulary]
    print(f"\n[Analytics: latency={elapsed:.1f}ms | scanned_chunks={len(store._filter_chunks(source_filter))} | matched_terms={len(matched_vocab)}/{len(q_tokens)}]")

    if synthesize:
        prompt = synthesize_prompt(query_text, results)
        print("\n" + "=" * 60)
        print("          LLM SYNTHESIS PROMPT")
        print("=" * 60)
        print(prompt)

    if export_path:
        export_results(query_text, results, export_path)


def chat_session(
    k: int = 4,
    min_score: float = 0.0,
    algorithm: str = "hybrid",
    source_filter: Optional[str] = None,
    remove_stopwords: bool = True,
    rerank: bool = False,
    db_dir: str = CHROMA_DIR,
):
    """Starts an interactive command-line session for continuous retrieval."""
    store = LocalVectorStore(db_dir=db_dir)
    if not store.chunks:
        print("[!] Vector database is empty. Please run 'python rag.py ingest' first.")
        return

    filter_info = f" | Filter: '{source_filter}'" if source_filter else ""
    print(BANNER)
    print("       Interactive Retrieval Session")
    print(f"       Algorithm: {algorithm.upper()}{filter_info} | Chunks per query: {k} | Type 'exit' or 'quit' to end")
    print("=" * 60)

    while True:
        try:
            prompt = input("\nrag> ").strip()
            if not prompt:
                continue
            if prompt.lower() in ["exit", "quit", ":q"]:
                print("Exiting RAG session. Goodbye!")
                break

            results = store.search(
                prompt,
                k=k,
                min_score=min_score,
                algorithm=algorithm,
                source_filter=source_filter,
                remove_stopwords=remove_stopwords,
                rerank=rerank,
            )
            format_search_results(results, algorithm=algorithm, rerank=rerank)
        except (KeyboardInterrupt, EOFError):
            print("\nSession terminated by user. Goodbye!")
            break


def show_info(db_dir: str = CHROMA_DIR):
    """Prints status and statistics about the vector store."""
    store = LocalVectorStore(db_dir=db_dir)
    print("\n" + "=" * 50)
    print("           RAG CLI - VECTOR STORE INFO")
    print("=" * 50)
    print(f"Storage Directory  : {os.path.abspath(store.db_dir)}")
    print(f"Total Chunks       : {len(store.chunks)}")

    sources = set(c.get("metadata", {}).get("filename", "") for c in store.chunks)
    sources.discard("")
    print(f"Unique Documents   : {len(sources)}")
    for s in sorted(sources):
        chunk_count = sum(1 for c in store.chunks if c.get("metadata", {}).get("filename") == s)
        print(f"  * {s} ({chunk_count} chunks)")

    print(f"Vocabulary Size    : {len(store.embedder.vocabulary)} tokens")
    if store.chunks:
        avg_chars = sum(len(c["text"]) for c in store.chunks) / len(store.chunks)
        print(f"Avg Chunk Length   : {avg_chars:.1f} characters")
    print("=" * 50 + "\n")


def build_parser() -> argparse.ArgumentParser:
    """Constructs the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="RAG CLI — Command-line Retrieval-Augmented Generation system",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Examples:\n  python rag.py ingest\n  python rag.py query \"What is RAG?\"\n  python rag.py query \"What is RAG?\" --algorithm hybrid\n  python rag.py query \"What is RAG?\" --filter intro\n  python rag.py chat -k 3\n  python rag.py info",
    )
    parser.add_argument("--db", default=CHROMA_DIR, help=f"Vector store directory (default: {CHROMA_DIR})")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Ingest command
    ingest_parser = subparsers.add_parser("ingest", help="Ingest documents into vector store")
    ingest_parser.add_argument("path", nargs="?", default=DOCS_DIR, help="Path to file or folder")
    ingest_parser.add_argument("--reset", action="store_true", help="Clear existing database before ingest")
    ingest_parser.add_argument("--keep-stopwords", action="store_true", help="Keep common English stopwords in embeddings")
    ingest_parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE, help=f"Characters per chunk (default: {CHUNK_SIZE})")
    ingest_parser.add_argument("--chunk-overlap", type=int, default=CHUNK_OVERLAP, help=f"Overlap between chunks (default: {CHUNK_OVERLAP})")

    # Query command
    query_parser = subparsers.add_parser("query", help="One-shot semantic query")
    query_parser.add_argument("query_text", type=str, help="Search query string")
    query_parser.add_argument("-k", "--top-k", type=int, default=4, help="Number of chunks to return")
    query_parser.add_argument("--min-score", type=float, default=0.0, help="Minimum similarity score threshold (0.0 to 1.0)")
    query_parser.add_argument("--export", type=str, default=None, help="Path to export results (.json or .md)")
    query_parser.add_argument("--algorithm", choices=["tfidf", "bm25", "hybrid"], default="hybrid", help="Ranking algorithm (tfidf, bm25, or hybrid RRF)")
    query_parser.add_argument("--filter", type=str, default=None, dest="source_filter", help="Filter chunks by source filename substring")
    query_parser.add_argument("--rerank", action="store_true", help="Enable two-stage contextual re-ranking")
    query_parser.add_argument("--synthesize", action="store_true", help="Generate and print full LLM context prompt")
    query_parser.add_argument("--json", action="store_true", dest="json_output", help="Print retrieval results as machine-readable JSON")
    query_parser.add_argument("--keep-stopwords", action="store_true", help="Do not filter stopwords during query parsing")

    # Prompt command
    prompt_parser = subparsers.add_parser("prompt", help="Generate an LLM synthesis prompt directly")
    prompt_parser.add_argument("query_text", type=str, help="Search query string")
    prompt_parser.add_argument("-k", "--top-k", type=int, default=4, help="Number of chunks to return")
    prompt_parser.add_argument("--min-score", type=float, default=0.0, help="Minimum similarity score threshold")
    prompt_parser.add_argument("--algorithm", choices=["tfidf", "bm25", "hybrid"], default="hybrid", help="Ranking algorithm")
    prompt_parser.add_argument("--filter", type=str, default=None, dest="source_filter", help="Filter chunks by source filename")
    prompt_parser.add_argument("--rerank", action="store_true", help="Enable two-stage contextual re-ranking")
    prompt_parser.add_argument("--keep-stopwords", action="store_true", help="Do not filter stopwords")

    # Chat command
    chat_parser = subparsers.add_parser("chat", help="Start interactive terminal chat session")
    chat_parser.add_argument("-k", "--top-k", type=int, default=4, help="Number of chunks to return")
    chat_parser.add_argument("--min-score", type=float, default=0.0, help="Minimum similarity score threshold (0.0 to 1.0)")
    chat_parser.add_argument("--algorithm", choices=["tfidf", "bm25", "hybrid"], default="hybrid", help="Ranking algorithm (tfidf, bm25, or hybrid RRF)")
    chat_parser.add_argument("--filter", type=str, default=None, dest="source_filter", help="Filter chunks by source filename substring")
    chat_parser.add_argument("--rerank", action="store_true", help="Enable two-stage contextual re-ranking")
    chat_parser.add_argument("--keep-stopwords", action="store_true", help="Do not filter stopwords during chat queries")

    # Info command
    subparsers.add_parser("info", help="Display vector store info and statistics")

    # List-docs command
    subparsers.add_parser("list-docs", help="List indexed documents and chunk counts")

    # Delete-doc command
    del_parser = subparsers.add_parser("delete-doc", help="Delete an indexed document and its chunks")
    del_parser.add_argument("target", type=str, help="Document filename or source path substring to remove")
    del_parser.add_argument("--keep-stopwords", action="store_true", help="Keep stopwords when re-fitting remaining corpus")
    return parser


def main(argv: Optional[List[str]] = None):
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "ingest":
        ingest(
            args.path,
            args.reset,
            remove_stopwords=not args.keep_stopwords,
            db_dir=args.db,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
        )
    elif args.command == "query":
        query_store(
            args.query_text,
            args.top_k,
            args.min_score,
            args.export,
            args.algorithm,
            args.source_filter,
            remove_stopwords=not args.keep_stopwords,
            rerank=args.rerank,
            synthesize=args.synthesize,
            json_output=args.json_output,
            db_dir=args.db,
        )
    elif args.command == "prompt":
        store = LocalVectorStore(db_dir=args.db)
        results = store.search(args.query_text, k=args.top_k, min_score=args.min_score, algorithm=args.algorithm, source_filter=args.source_filter, remove_stopwords=not args.keep_stopwords, rerank=args.rerank)
        print(synthesize_prompt(args.query_text, results))
    elif args.command == "chat":
        chat_session(args.top_k, args.min_score, args.algorithm, args.source_filter, remove_stopwords=not args.keep_stopwords, rerank=args.rerank, db_dir=args.db)
    elif args.command == "info":
        show_info(db_dir=args.db)
    elif args.command == "list-docs":
        store = LocalVectorStore(db_dir=args.db)
        docs = store.list_documents()
        if not docs:
            print("[!] No indexed documents found.")
        else:
            for d in docs:
                print(f"  * {d['filename']} ({d['chunks']} chunks, {d['chars']} chars) — {d['source']}")
    elif args.command == "delete-doc":
        store = LocalVectorStore(db_dir=args.db)
        removed = store.delete_document(args.target, remove_stopwords=not args.keep_stopwords)
        if removed:
            print(f"[+] Removed {removed} chunk(s) matching '{args.target}'.")
        else:
            print(f"[!] No chunks matched '{args.target}'.")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
