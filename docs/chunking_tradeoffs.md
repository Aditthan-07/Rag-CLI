# Chunking Strategies & Sizing Trade-offs in RAG

## 1. The Chunking Dilemma
In any Retrieval-Augmented Generation system, chunk size directly impacts both retrieval accuracy and response quality. There is a fundamental trade-off between semantic specificity and contextual completeness:

```text
[ Small Chunks: 100 - 300 tokens ]
  + High vector resolution (exact concept matching)
  - Missing broader narrative / sentence fragmentation

[ Medium Chunks: 500 - 1000 tokens ] (Optimal general baseline)
  + Balanced semantic focus and adequate context
  + Preserves paragraph-level coherence

[ Large Chunks: 1500+ tokens ]
  + Complete thematic context
  - Embeddings become diluted across multiple topics (lower retrieval precision)
```

## 2. Overlap Tuning
Chunk overlap (e.g., 10-20% of chunk size) ensures that sentences straddling a chunk boundary do not lose their semantic coherence.

- **Too Little Overlap (< 5%)**: Risk splitting key definitions, equations, or compound statements in half.
- **Too Much Overlap (> 30%)**: Causes index redundancy, stores duplicated embeddings, and wastes vector database storage and search latency.

## 3. Advanced Chunking Patterns
1. **Recursive Character Splitting**:
   Iteratively splits on `\n\n` (paragraphs), then `\n` (lines), then ` ` (spaces), and finally characters if necessary. This guarantees that paragraphs stay intact whenever possible.
2. **Document Structure-Aware Chunking**:
   Parses Markdown headers (`#`, `##`, `###`) to preserve logical section hierarchies.
3. **Parent-Child / Small-to-Big Retrieval**:
   Embeds small child chunks (e.g. 200 chars) for precise retrieval, but passes the parent chunk (e.g. 1000 chars) to the LLM for generation.
