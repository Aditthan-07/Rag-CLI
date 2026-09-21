# Two-Stage Retrieval and Re-Ranking Architecture

## 1. Why Re-Ranking is Essential
Single-stage vector search or lexical BM25 retrieval often retrieves documents that match surface-level keywords or approximate vector clusters, but may not address the precise semantic intent of the query.

Two-stage retrieval combines the speed of approximate search with the precision of deep contextual re-ranking:

```text
  [ Complete Knowledge Base (Thousands of Chunks) ]
                         │
                         ▼ Stage 1: Fast Candidate Retrieval (Bi-Encoder / TF-IDF / BM25)
  [ Top-N Candidates (e.g., N = 10 - 20) ]
                         │
                         ▼ Stage 2: Deep Contextual Re-Ranking
  [ Final Top-K Chunks (e.g., K = 3 - 5) ] ──► Passed to LLM
```

## 2. Bi-Encoders vs. Cross-Encoders
- **Bi-Encoder (First Stage)**:
  Encodes query and document into separate vector representations independently ($f(Q)$ and $f(D)$). Fast similarity comparison via dot product or cosine similarity ($O(1)$ per candidate).
- **Cross-Encoder (Second Stage)**:
  Feeds query and document candidate together into a single transformer model ($f(Q, D)$). All-to-all cross-attention allows query terms to attend directly to every word in the document chunk, achieving higher precision at the cost of higher latency.

## 3. RAG CLI Re-Ranking Mechanics
RAG CLI implements a fast, zero-dependency second-stage re-ranker combining:
1. **Base Retrieval Score (40% weight)**: Initial vector cosine or BM25 relevance.
2. **Exact Term Coverage Ratio (35% weight)**: Fraction of distinct query words found in the chunk.
3. **Phrase & N-Gram Proximity (25% weight)**: Boosts chunks containing exact query phrases or contiguous bigrams.

Enable with the `--rerank` flag in `query`, `chat`, and `prompt` commands.
