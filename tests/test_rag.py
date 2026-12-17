"""
Unit and integration tests for RAG CLI.
Tests document loaders, chunking mechanics, TF-IDF embedder, BM25 ranking,
Hybrid RRF search, stopwords filtering, incremental ingestion, and CLI commands.
"""

import hashlib
import json
import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

from pathlib import Path
from eval_benchmark import evaluate_corpus
import io
from contextlib import redirect_stdout
from rag import (
    BM25Scorer,
    LocalTFIDFEmbedder,
    LocalVectorStore,
    build_parser,
    chat_session,
    discover_documents,
    export_results,
    ingest,
    load_document,
    main,
    rerank_results,
    split_text,
    synthesize_prompt,
)


class TestRagPipeline(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.db_dir = os.path.join(self.test_dir, "test_db")
        os.makedirs(self.db_dir, exist_ok=True)

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_split_text_small(self):
        text = "Hello world! This is a simple test."
        chunks = split_text(text, chunk_size=100, chunk_overlap=10)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0], text)

    def test_split_text_chunking(self):
        text = "word " * 300  # 1500 characters
        chunks = split_text(text, chunk_size=400, chunk_overlap=50)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 450)

    def test_split_text_preserves_overlap_and_validates_bounds(self):
        text = " ".join(f"token{i:03d}" for i in range(60))
        chunks = split_text(text, chunk_size=120, chunk_overlap=30)
        self.assertGreater(len(chunks), 2)
        # Adjacent chunks should share overlapping trailing/leading words
        tail_words = set(chunks[0].split()[-3:])
        head_words = set(chunks[1].split()[:4])
        self.assertTrue(tail_words & head_words)

        with self.assertRaises(ValueError):
            split_text(text, chunk_size=0, chunk_overlap=0)
        with self.assertRaises(ValueError):
            split_text(text, chunk_size=100, chunk_overlap=100)

    def test_discover_documents(self):
        f1 = os.path.join(self.test_dir, "doc1.txt")
        f2 = os.path.join(self.test_dir, "doc2.pdf")
        f3 = os.path.join(self.test_dir, "doc3.md")
        f4 = os.path.join(self.test_dir, "ignore.exe")

        with open(f1, "w", encoding="utf-8") as f:
            f.write("Test doc 1")
        with open(f2, "w", encoding="utf-8") as f:
            f.write("Fake pdf header")
        with open(f3, "w", encoding="utf-8") as f:
            f.write("# Markdown title\nContent")
        with open(f4, "w", encoding="utf-8") as f:
            f.write("Binary content")

        found = discover_documents(self.test_dir)
        self.assertIn(f1, found)
        self.assertIn(f2, found)
        self.assertIn(f3, found)
        self.assertNotIn(f4, found)

    def test_load_markdown_document(self):
        md_file = os.path.join(self.test_dir, "guide.md")
        sample_md = "# Architecture\n\nVector databases empower RAG."
        with open(md_file, "w", encoding="utf-8") as f:
            f.write(sample_md)

        content = load_document(md_file)
        self.assertEqual(content, sample_md)

    def test_stopwords_tokenization(self):
        embedder = LocalTFIDFEmbedder()
        raw_text = "This is an informative test about the retrieval algorithm."

        # Filtered stopwords
        filtered_tokens = embedder._tokenize(raw_text, remove_stopwords=True)
        self.assertNotIn("this", filtered_tokens)
        self.assertNotIn("is", filtered_tokens)
        self.assertNotIn("an", filtered_tokens)
        self.assertNotIn("about", filtered_tokens)
        self.assertNotIn("the", filtered_tokens)
        self.assertIn("informative", filtered_tokens)
        self.assertIn("retrieval", filtered_tokens)

        # Retained stopwords
        raw_tokens = embedder._tokenize(raw_text, remove_stopwords=False)
        self.assertIn("this", raw_tokens)
        self.assertIn("the", raw_tokens)

    def test_tfidf_embedder(self):
        docs = [
            "Vector databases are optimized for similarity search.",
            "Retrieval-Augmented Generation bridges LLMs with domain documents.",
            "Python CLI tools provide rapid interactive interfaces.",
        ]
        embedder = LocalTFIDFEmbedder(max_features=50)
        embedder.fit(docs)

        self.assertGreater(len(embedder.vocabulary), 0)
        embeddings = embedder.embed_documents(docs)
        self.assertEqual(len(embeddings), 3)

        for emb in embeddings:
            norm = sum(x * x for x in emb) ** 0.5
            self.assertAlmostEqual(norm, 1.0, places=4)

        q_emb = embedder.embed_query("vector search")
        self.assertEqual(len(q_emb), len(embedder.vocabulary))

    def test_bm25_scorer(self):
        scorer = BM25Scorer(k1=1.5, b=0.75)
        corpus = [
            ["chroma", "vector", "database", "retrieval"],
            ["langchain", "prompt", "engineering", "llm"],
            ["python", "cli", "terminal", "tool"],
        ]
        idf = {"chroma": 1.5, "vector": 1.2, "database": 1.0}
        scores = scorer.score_corpus(["chroma", "vector"], corpus, idf)

        self.assertEqual(len(scores), 3)
        self.assertGreater(scores[0], scores[1])
        self.assertEqual(scores[2], 0.0)

    def test_vector_store_end_to_end(self):
        store = LocalVectorStore(db_dir=self.db_dir)
        docs = [
            {
                "id": "chunk_0",
                "text": "ChromaDB stores embeddings and performs fast nearest neighbor lookups.",
                "metadata": {"filename": "chroma.txt", "chunk_index": 0, "total_chunks": 1},
            },
            {
                "id": "chunk_1",
                "text": "LangChain provides abstractions for prompt templates and chains.",
                "metadata": {"filename": "langchain.txt", "chunk_index": 0, "total_chunks": 1},
            },
        ]

        store.add_documents(docs)
        self.assertEqual(len(store.chunks), 2)

        # Test similarity search retrieval
        results = store.similarity_search("ChromaDB vector lookups", k=1)
        self.assertEqual(len(results), 1)
        best_match, score = results[0]
        self.assertEqual(best_match["id"], "chunk_0")
        self.assertGreater(score, 0.0)

        # Test BM25 retrieval
        bm25_results = store.bm25_search("ChromaDB lookups", k=1)
        self.assertEqual(len(bm25_results), 1)
        self.assertEqual(bm25_results[0][0]["id"], "chunk_0")

        # Test persistence
        reloaded_store = LocalVectorStore(db_dir=self.db_dir)
        self.assertEqual(len(reloaded_store.chunks), 2)

    def test_hybrid_rrf_search(self):
        store = LocalVectorStore(db_dir=self.db_dir)
        docs = [
            {
                "id": "c_hybrid_1",
                "text": "Reciprocal Rank Fusion merges multiple ranked search lists.",
                "metadata": {"filename": "rrf.md", "chunk_index": 0, "total_chunks": 1},
            },
            {
                "id": "c_hybrid_2",
                "text": "Unrelated documentation regarding compilers and AST parsing.",
                "metadata": {"filename": "ast.md", "chunk_index": 0, "total_chunks": 1},
            },
        ]
        store.add_documents(docs)

        # Hybrid search query
        results = store.search("Reciprocal Rank Fusion ranked search", k=1, algorithm="hybrid")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0][0]["id"], "c_hybrid_1")
        self.assertGreater(results[0][1], 0.5)

    def test_incremental_hashing_and_removal(self):
        store = LocalVectorStore(db_dir=self.db_dir)
        sample_path = "C:/docs/file1.txt"
        file_hash = hashlib.md5(b"Version 1 content").hexdigest()
        store.doc_hashes[sample_path] = file_hash

        docs = [
            {
                "id": "c1",
                "text": "Version 1 chunk text.",
                "metadata": {"source": sample_path, "filename": "file1.txt"},
            }
        ]
        store.add_documents(docs)
        self.assertEqual(len(store.chunks), 1)

        # Re-index with updated content: removal works cleanly
        store.remove_document_chunks(sample_path)
        self.assertEqual(len(store.chunks), 0)

    def test_metadata_filtering(self):
        store = LocalVectorStore(db_dir=self.db_dir)
        docs = [
            {
                "id": "c1",
                "text": "Python code testing chunk.",
                "metadata": {"filename": "app.py", "chunk_index": 0, "total_chunks": 1},
            },
            {
                "id": "c2",
                "text": "Documentation testing chunk.",
                "metadata": {"filename": "manual.md", "chunk_index": 0, "total_chunks": 1},
            },
        ]
        store.add_documents(docs)

        results = store.search("testing", k=2, source_filter="manual")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0][0]["metadata"]["filename"], "manual.md")

        empty_res = store.search("testing", k=2, source_filter="nonexistent")
        self.assertEqual(len(empty_res), 0)

    def test_export_results_json_and_md(self):
        mock_results = [
            (
                {
                    "id": "c1",
                    "text": "Sample chunk for testing export.",
                    "metadata": {"filename": "sample.md", "chunk_index": 0, "total_chunks": 1},
                },
                0.85,
            )
        ]

        json_export = os.path.join(self.test_dir, "export.json")
        export_results("Test query", mock_results, json_export)
        self.assertTrue(os.path.isfile(json_export))

        with open(json_export, "r", encoding="utf-8") as f:
            data = json.load(f)
            self.assertEqual(data["query"], "Test query")
            self.assertEqual(len(data["results"]), 1)
            self.assertEqual(data["results"][0]["source"], "sample.md")

        md_export = os.path.join(self.test_dir, "export.md")
        export_results("Test query", mock_results, md_export)
        self.assertTrue(os.path.isfile(md_export))
        with open(md_export, "r", encoding="utf-8") as f:
            md_content = f.read()
            self.assertIn("# RAG Query Results", md_content)
            self.assertIn("Sample chunk for testing export.", md_content)

    def test_rerank_results(self):
        query = "vector database indexing"
        candidates = [
            (
                {
                    "id": "c1",
                    "text": "General database storage without any vector mention.",
                    "metadata": {"filename": "db.txt", "chunk_index": 0, "total_chunks": 1},
                },
                0.8,
            ),
            (
                {
                    "id": "c2",
                    "text": "Detailed vector database indexing strategies using HNSW graphs.",
                    "metadata": {"filename": "hnsw.txt", "chunk_index": 0, "total_chunks": 1},
                },
                0.6,
            ),
        ]
        reranked = rerank_results(query, candidates, top_k=2)
        self.assertEqual(len(reranked), 2)
        self.assertEqual(reranked[0][0]["id"], "c2")

    def test_rerank_whole_word_matching(self):
        candidates = [
            ({"id": "sub", "text": "indexing algorithms only", "metadata": {}}, 0.5),
            ({"id": "exact", "text": "stored in memory", "metadata": {}}, 0.5),
        ]
        reranked = rerank_results("in", candidates, top_k=2)
        self.assertEqual(reranked[0][0]["id"], "exact")
        self.assertGreater(reranked[0][1], reranked[1][1])

    def test_synthesize_prompt(self):
        query = "How does HNSW navigate?"
        results = [
            (
                {
                    "id": "c1",
                    "text": "HNSW uses multi-layer graphs for fast routing.",
                    "metadata": {"filename": "hnsw.md", "chunk_index": 0, "total_chunks": 2},
                },
                0.95,
            )
        ]
        prompt = synthesize_prompt(query, results)
        self.assertIn("HNSW uses multi-layer graphs", prompt)
        self.assertIn("User Question: How does HNSW navigate?", prompt)
        self.assertIn("Source: hnsw.md", prompt)
        self.assertIn("Grounded Response:", prompt)

    def test_vector_store_rerank_search(self):
        store = LocalVectorStore(db_dir=self.db_dir)
        docs = [
            {
                "id": "c1",
                "text": "Hierarchical Navigable Small World graphs.",
                "metadata": {"filename": "hnsw.md", "chunk_index": 0, "total_chunks": 1},
            }
        ]
        store.add_documents(docs)
        results = store.search("Hierarchical Small World", k=1, rerank=True)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0][0]["id"], "c1")

    def test_ingest_path_unique_ids_and_delete_doc(self):
        dir_a = os.path.join(self.test_dir, "docs_a")
        dir_b = os.path.join(self.test_dir, "docs_b")
        os.makedirs(dir_a, exist_ok=True)
        os.makedirs(dir_b, exist_ok=True)
        file_a = os.path.join(dir_a, "notes.md")
        file_b = os.path.join(dir_b, "notes.md")
        with open(file_a, "w", encoding="utf-8") as f:
            f.write("Alpha architecture notes for vector retrieval.")
        with open(file_b, "w", encoding="utf-8") as f:
            f.write("Beta deployment guide for local pipelines.")

        ingest(self.test_dir, db_dir=self.db_dir, chunk_size=200, chunk_overlap=20)
        store = LocalVectorStore(db_dir=self.db_dir)
        self.assertEqual(len(store.chunks), 2)
        self.assertNotEqual(store.chunks[0]["id"], store.chunks[1]["id"])
        self.assertEqual(len(store.list_documents()), 2)

        removed = store.delete_document("docs_a")
        self.assertEqual(removed, 1)
        self.assertEqual(len(store.chunks), 1)
        self.assertNotIn(file_a, store.doc_hashes)

    def test_cli_flags_and_chat_rerank_forwarding(self):
        parser = build_parser()
        args = parser.parse_args(["--db", self.db_dir, "ingest", self.test_dir, "--chunk-size", "300", "--chunk-overlap", "40"])
        self.assertEqual(args.db, self.db_dir)
        self.assertEqual(args.chunk_size, 300)
        self.assertEqual(args.chunk_overlap, 40)

        doc_path = os.path.join(self.test_dir, "sample.txt")
        with open(doc_path, "w", encoding="utf-8") as f:
            f.write("ChromaDB local vector retrieval engine.")
        main(["--db", self.db_dir, "ingest", doc_path])
        main(["--db", self.db_dir, "list-docs"])

        with patch("rag.LocalVectorStore.search", return_value=[]) as mock_search, patch(
            "builtins.input", side_effect=["vector", "exit"]
        ):
            chat_session(k=2, rerank=True, db_dir=self.db_dir)
            mock_search.assert_called_once()
            self.assertEqual(mock_search.call_args.kwargs["rerank"], True)


    def test_empty_vector_store_and_eval_benchmark(self):
        empty_store = LocalVectorStore(db_dir=self.db_dir)
        self.assertEqual(empty_store.search("anything", k=3), [])

        docs_path = Path(__file__).resolve().parent.parent / "docs"
        metrics = evaluate_corpus(docs_path, k=3)
        self.assertIn("hybrid_rerank", metrics)
        self.assertGreaterEqual(metrics["hybrid_rerank"]["hit_rate@3"], 0.8)
        self.assertGreater(metrics["hybrid_rerank"]["chunks"], 5)

    def test_cli_json_output_and_invalid_top_k(self):
        doc_path = os.path.join(self.test_dir, "json_sample.txt")
        with open(doc_path, "w", encoding="utf-8") as f:
            f.write("Hybrid RRF retrieval combines BM25 and TF-IDF ranking scores cleanly.")
        main(["--db", self.db_dir, "ingest", doc_path])

        buf = io.StringIO()
        with redirect_stdout(buf):
            main(["--db", self.db_dir, "query", "Hybrid retrieval", "--json", "-k", "1"])

        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["query"], "Hybrid retrieval")
        self.assertEqual(parsed["results_count"], 1)
        self.assertEqual(len(parsed["results"]), 1)

        with self.assertRaises(ValueError):
            main(["--db", self.db_dir, "query", "Hybrid retrieval", "-k", "0"])


if __name__ == "__main__":
    unittest.main()
