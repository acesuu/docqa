# DocQA Architecture

Green = built. Grey dashed = planned (phase number shown).

## 1. The big picture

Two pipelines share one database:
- **Ingestion** (offline, runs once per document): file → chunks → vectors → stored.
- **Query** (online, every question): question → retrieve chunks → LLM writes a cited answer.

```mermaid
flowchart LR
    User(["Client / curl / UI"])

    subgraph API["FastAPI service (Phase 5)"]
        Auth["API-key auth + rate limit"]
        UploadEP["POST /documents"]
        QueryEP["POST /query<br/>POST /query/stream (SSE)"]
    end

    subgraph ING["Ingestion pipeline (Phase 2) - background task"]
        Load["Loaders<br/>PDF / MD / TXT + metadata"]
        Chunk["Chunker<br/>fixed / recursive / semantic"]
        Embed["Embedder<br/>bge-small, 384-d"]
    end

    subgraph STORE["Storage (Phase 3)"]
        PG[("Postgres + pgvector<br/>vectors + HNSW index<br/>+ tsvector keyword index")]
        QD[("Qdrant<br/>alternative vector DB")]
    end

    subgraph RET["Retrieval (Phase 4)"]
        Rewrite["Query rewrite<br/>(fast LLM)"]
        Hybrid["Hybrid search<br/>vector + keyword → RRF"]
        Rerank["Cross-encoder rerank<br/>keep top 5"]
    end

    subgraph LLM["LLM layer (Phase 1) ✅"]
        GuardIn["Input guardrail"]
        Prompt["RAG prompt builder<br/>sources + citation rules"]
        Router["FallbackClient"]
        GuardOut["Citation check"]
    end

    Groq["Groq<br/>gpt-oss-120b"]
    Gemini["Gemini<br/>3.5-flash-lite"]

    User --> Auth
    Auth --> UploadEP --> Load --> Chunk --> Embed --> PG
    Embed -.-> QD
    Auth --> QueryEP --> GuardIn --> Rewrite --> Hybrid
    PG --> Hybrid --> Rerank --> Prompt --> Router
    Router -->|primary| Groq
    Router -.->|on failure| Gemini
    Router --> GuardOut --> QueryEP --> User

    classDef built fill:#d4f7d4,stroke:#2e7d32,color:#000
    classDef planned fill:#f2f2f2,stroke:#999,stroke-dasharray:4 3,color:#555
    class GuardIn,Prompt,Router,GuardOut,Groq,Gemini built
    class Auth,UploadEP,QueryEP,Load,Chunk,Embed,PG,QD,Rewrite,Hybrid,Rerank planned
```

## 2. What happens during one question (`POST /query/stream`)

```mermaid
sequenceDiagram
    autonumber
    actor U as User
    participant API as FastAPI
    participant G as Guardrails
    participant F as Fast LLM (gpt-oss-20b)
    participant E as Embedder
    participant DB as pgvector
    participant R as Reranker
    participant L as Main LLM (Groq → Gemini fallback)

    U->>API: question + X-API-Key
    API->>API: auth + rate limit (401 / 429)
    API->>G: check_input(question)
    G-->>API: blocked? → 400 with reason
    API->>F: rewrite question for search
    F-->>API: "laptop return policy employee leaving"
    API->>E: embed(rewritten question)
    E-->>API: 384-number vector
    par hybrid search
        API->>DB: nearest vectors (cosine, HNSW)
    and
        API->>DB: keyword match (tsvector)
    end
    DB-->>API: ~20 candidate chunks each
    API->>API: merge with Reciprocal Rank Fusion
    API->>R: score (question, chunk) pairs
    R-->>API: top 5 chunks
    API->>L: system rules + numbered sources [1]..[5] + question
    loop streaming tokens
        L-->>API: token
        API-->>U: SSE event: token
    end
    L-->>API: usage (tokens, cost)
    API->>G: validate_citations(answer)
    API-->>U: SSE final event: citations, usage, latency
```

## 3. Inside the LLM layer (built in Phase 1)

```mermaid
flowchart TB
    Caller["Your code<br/>(later: /query endpoint)"]

    subgraph Helpers["High-level helpers"]
        S["structured.py<br/>complete_structured()<br/>JSON → Pydantic, retry on error"]
        T["tools.py<br/>run_tool_loop()<br/>model calls Python functions"]
        P["prompts.py<br/>build_rag_messages()"]
        GR["guardrails.py<br/>check_input / validate_citations"]
    end

    subgraph Core["Provider abstraction"]
        FB["factory.py → FallbackClient<br/>try providers in order"]
        IF{{"base.py: LLMClient interface<br/>complete() / stream()<br/>→ LLMResponse(text, usage, tool_calls)"}}
        OA["openai_compat.py<br/>one adapter, different base_url"]
        AN["anthropic_client.py<br/>translates format"]
        C["cost.py<br/>tokens → $"]
    end

    Groq["Groq API"]
    Gem["Gemini API"]
    OAI["OpenAI API"]
    Cl["Claude API"]

    Caller --> P --> S & T
    Caller --> GR
    S --> FB
    T --> FB
    FB --> IF
    IF --> OA & AN
    OA --> Groq & Gem & OAI
    AN --> Cl
    OA & AN --> C

    classDef ext fill:#e3f2fd,stroke:#1565c0,color:#000
    class Groq,Gem,OAI,Cl ext
```

**How a failure is handled:**

```mermaid
flowchart LR
    A["Request to Groq"] --> B{"Error?"}
    B -->|no| OK["Return answer"]
    B -->|"429 / 5xx / timeout"| R["SDK retries<br/>with backoff (x2)"]
    R --> B2{"Still failing?"}
    B2 -->|no| OK
    B2 -->|yes| FB{"Streaming already<br/>started?"}
    FB -->|no| Gem["Try Gemini"] --> OK
    FB -->|yes| Err["Raise error<br/>(can't switch mid-answer)"]
    B -->|"400 / 401<br/>(our fault)"| Err2["Raise immediately<br/>no fallback"]
```

## 4. Around the app (Phases 6-9)

```mermaid
flowchart LR
    Dev["Your laptop"] -->|docker compose up| Local["app + pgvector + qdrant<br/>containers"]
    Dev -->|docker build + push| AR["Artifact Registry"]
    AR --> CR["Cloud Run<br/>(scales to zero)"]
    CR --> Neon[("Neon Postgres<br/>+ pgvector")]
    CR --> SM["Secret Manager<br/>API keys"]
    CR --> LF["Langfuse<br/>traces: tokens, cost, latency"]
    Eval["eval/run_eval.py<br/>recall@k, MRR, faithfulness"] -->|queries| CR
    Eval --> Table["Ablation table<br/>vector vs hybrid vs +rerank"]
```
