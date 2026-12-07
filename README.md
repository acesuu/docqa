# DocQA - a production-style RAG API

Upload documents (PDF / Markdown / TXT), ask questions, and get answers **with citations** to the exact source.
Built step by step as a portfolio project covering the full lifecycle of an LLM application:
retrieval, prompting, guardrails, APIs, evaluation, and cloud deployment.

> 🚧 Work in progress - see the roadmap below.

## How it works

1. **Ingest:** documents are split into chunks, each chunk is turned into an embedding (a vector of numbers that captures its meaning), and stored in a vector database.
2. **Retrieve:** a question is embedded the same way; the most similar chunks are found (vector + keyword search, then reranked).
3. **Generate:** the LLM answers using **only** those chunks and cites them as `[1]`, `[2]`... Citations are verified in code before the answer is returned.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for diagrams and [docs/FAILURE_MODES.md](docs/FAILURE_MODES.md) for the failure modes found while building it.

## Tech stack

| Area | Choice |
|---|---|
| Language / tooling | Python 3.12, uv, ruff, pytest |
| LLMs | Groq (gpt-oss-120b / 20b) with automatic fallback to Google Gemini; Anthropic Claude adapter |
| LLM features | streaming, structured output (Pydantic), tool calling, token & cost tracking, guardrails |
| Embeddings | bge-small-en-v1.5 (local via fastembed, 384-d), Gemini gemini-embedding-001 (768-d) |
| Vector DB | Postgres 17 + pgvector (HNSW), Qdrant - both via Docker Compose |
| API | FastAPI, SSE streaming *(Phase 5)* |
| Deploy | Docker, Google Cloud Run *(Phases 6, 9)* |
| Eval / tracing | RAGAS, custom retrieval metrics, Langfuse *(Phases 7-8)* |

## Roadmap

- [x] Phase 0 - Project setup
- [x] Phase 1 - LLM layer: provider abstraction, fallback, streaming, structured output, tool calling, guardrails
- [x] Phase 2 - Ingestion: PDF/MD/TXT loaders, fixed / recursive / semantic chunking, local + Gemini embeddings
- [x] Phase 3 - Vector stores: pgvector + Qdrant behind one interface, HNSW indexing, metadata filters, document versioning
- [x] Phase 4 - Retrieval: hybrid search (vector + Postgres full-text, RRF), cross-encoder reranking, query rewriting - measured: hit@1 93% -> 100%
- [ ] Phase 5 - FastAPI service: auth, rate limiting, SSE streaming
- [ ] Phase 6 - Docker
- [ ] Phase 7 - Evaluation and ablation study
- [ ] Phase 8 - Observability and cost/latency optimization
- [ ] Phase 9 - Deploy to Cloud Run
- [ ] Phase 10 - Framework comparison (LlamaIndex) and polish

## Run it locally

```bash
pip install uv
uv sync                      # install dependencies
cp .env.example .env         # then add your free Groq + Gemini API keys
docker compose up -d         # start Postgres+pgvector and Qdrant
uv run pytest                # 70 tests (17 need the databases)
uv run python scripts/make_samples.py   # create the sample documents
uv run python scripts/phase1_demo.py   # live demo: LLM layer
uv run python scripts/phase2_demo.py   # live demo: load, chunk, embed, search, answer
uv run python scripts/phase3_demo.py   # live demo: store, search, filter, version in pgvector + Qdrant
uv run python scripts/phase4_demo.py   # retrieval scoreboard: vector vs keyword vs hybrid vs rerank
uv run python scripts/learn/03_hnsw_vs_exact.py   # experiment: HNSW recall vs speed
```
