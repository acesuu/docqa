# RAG failure modes - seen in this project, and the fixes

Every RAG system fails in the same few ways. Each entry below was **observed in this
project** (the demo script that shows it is in brackets).

## 1. Retrieval misses: the right chunk is never found
**Symptom:** the answer is "I don't know" (or wrong) although the documents contain it.

| Cause | Example here | Fix |
|---|---|---|
| Vocabulary mismatch | "What happens to my laptop if I **quit**?" - the document says "when you **leave the company**". Keyword search: 0 hits. *(phase2_demo)* | Embeddings (semantic search) |
| Exact terms lost in embeddings | "Can I build a new service in **Go**?" - vector search ranked the right chunk *outside the top 5*; keyword search ranked it 1st. *(phase4_demo)* | Hybrid search (vector + keyword, fused with RRF) |
| Right chunk found but ranked low | Hybrid search put the "Go" answer at rank 3. *(phase4_demo)* | Cross-encoder reranking (rank 1; hit@1 93% -> 100%) |
| Follow-up questions | "How fast do I have to respond?" only makes sense after "What is the on-call policy?" | Query rewriting with chat history (measured: no gain on this small corpus, +550 ms - off by default) |

**How to detect:** measure retrieval separately from generation (hit@k, MRR) - phase4_demo, Phase 7.

## 2. Bad chunks
**Symptom:** the retrieved chunk is technically "right" but useless.

| Cause | Example here | Fix |
|---|---|---|
| Broken PDF text | PDF lines cut mid-sentence: "You\nmay choose between..." *(phase2_demo)* | `clean_pdf_text` re-joins lines that don't end a sentence |
| Splitting in the wrong place | Semantic chunker produced a chunk containing only `"2."` (split after a numbered heading). *(phase2_demo)* | Sentence regex requires 2+ letters before the full stop; tiny chunks are merged into neighbours |
| Fixed-size cuts mid-sentence | "the company, the laptop and charger must be..." *(phase2_demo)* | Recursive or semantic chunking |
| Chunks too small / too big | Too small: "It expires on 31 March" (what expires?). Too big: several topics, diluted embedding, more tokens per answer. | Tune chunk_size + overlap by measurement (Phase 7) |

## 3. Hallucination: the answer contains things the documents don't say
**Example here:** with tool calling but *no grounding instruction*, the model answered the laptop question with
"7 **business** days", "IT will wipe the laptop", "deducted from your paycheck" - none of it in the source. *(phase1_demo)*

**Fixes in this project:**
- System prompt: answer **only** from the sources; explicit "I don't know" path
- Sources wrapped in `<source id=..>` tags and marked as data, not instructions
- Mandatory `[n]` citations, **verified in code** (`validate_citations`): a citation to a non-existent source, or an answer without citations, is flagged
- Result: "Do we get stock options?" -> "I don't know based on the provided documents." *(phase2_demo)*

## 4. Stale data: outdated information in the index
**Example here:** the handbook says internet is reimbursed up to **$40**; the November update raises it to **$50**
from January. *(sample documents)*

**Fixes in this project:**
- Each file version is identified by its content hash. Uploading an edited file **replaces** the old version's
  chunks in one transaction; identical re-uploads are skipped. *(phase3_demo, section 5)*
- Different files that disagree (handbook vs update) are both retrieved and the LLM states both, with citations:
  "up to $40 ... will increase to $50 from 1 January 2027 [1][2]". *(phase2_demo)*
- Not yet done: recency-weighted ranking and `effective_date` metadata filters.

## 5. Infrastructure failures
| Failure | Example here | Fix |
|---|---|---|
| LLM provider overloaded | Gemini `gemini-3.5-flash`: "high demand", request hung for 2+ minutes | Hard timeouts, SDK retries with backoff, automatic fallback Groq -> Gemini |
| Model retired | Groq retired Llama 3.x models; requests failed | Model names in config, not code |
| Index build out of memory | "could not resize shared memory segment" building HNSW in Docker | `shm_size: 1gb` in docker-compose |
| Embedding model changed | New model -> different vector size -> wrong results or crash | Dimension check at startup (`DimensionMismatch`) |
