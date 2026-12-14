"""Offline retrieval quality and latency benchmark across built-in RAG documentation."""

from pathlib import Path
import tempfile
import time
from typing import Dict, List, Tuple

from rag import LocalVectorStore, discover_documents, load_document, split_text

DEFAULT_QUERIES: List[Tuple[str, str]] = [
    ("How does ChromaDB store collections locally?", "chroma_cheatsheet.txt"),
    ("Why do chunk size and overlap matter for retrieval?", "chunking_tradeoffs.md"),
    ("How does HNSW graph navigation speed up ANN search?", "vector_indexing_hnsw.md"),
    ("What metrics evaluate RAG faithfulness and recall?", "rag_evaluation.md"),
    ("How does two-stage reranking improve precision?", "reranking_strategies.md"),
]


def evaluate_corpus(
    docs_dir: Path,
    queries: List[Tuple[str, str]] | None = None,
    k: int = 3,
) -> Dict[str, dict]:
    """Index .md/.txt files cleanly into an isolated store and compare retrieval modes."""
    eval_queries = queries or DEFAULT_QUERIES
    source_files = [
        p for p in discover_documents(str(docs_dir))
        if Path(p).suffix.lower() in {".md", ".txt"}
    ]
    if not source_files:
        raise ValueError(f"No .md or .txt files discovered in {docs_dir}")

    with tempfile.TemporaryDirectory() as tmp_db:
        store = LocalVectorStore(db_dir=tmp_db)
        docs = []
        for path in sorted(source_files):
            text = load_document(path)
            chunks = split_text(text, chunk_size=450, chunk_overlap=60)
            name = Path(path).name
            for idx, chunk in enumerate(chunks):
                docs.append(
                    {
                        "id": f"{name}::chunk_{idx}",
                        "text": chunk,
                        "metadata": {"filename": name, "chunk_index": idx, "total_chunks": len(chunks)},
                    }
                )
        store.add_documents(docs)

        summary: Dict[str, dict] = {}
        for mode_name, algo, rerank in (
            ("tfidf", "tfidf", False),
            ("bm25", "bm25", False),
            ("hybrid_rerank", "hybrid", True),
        ):
            hits = 0
            rr_sum = 0.0
            start = time.perf_counter()
            for q_text, expected_file in eval_queries:
                results = store.search(q_text, k=k, algorithm=algo, rerank=rerank)
                ranked_files = [r[0]["metadata"]["filename"] for r in results]
                if expected_file in ranked_files:
                    hits += 1
                    rr_sum += 1.0 / (ranked_files.index(expected_file) + 1)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            n = max(1, len(eval_queries))
            summary[mode_name] = {
                f"hit_rate@{k}": round(hits / n, 3),
                f"mrr@{k}": round(rr_sum / n, 3),
                "avg_ms": round(elapsed_ms / n, 2),
                "chunks": len(docs),
            }
        return summary


def main() -> int:
    docs_dir = Path(__file__).resolve().parent / "docs"
    metrics = evaluate_corpus(docs_dir, k=3)
    print("Offline RAG Retrieval Benchmark (k=3):")
    for mode, vals in metrics.items():
        print(
            f"  {mode:<14} hit_rate@3={vals['hit_rate@3']:.3f}  "
            f"mrr@3={vals['mrr@3']:.3f}  avg_ms={vals['avg_ms']:.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
