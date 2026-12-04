# SEC Filing Research API

A small document-Q&A backend for analysts and researchers who need quick, source-backed context from SEC filing narratives. Ask about a company’s risks or business description; the API retrieves matching filing excerpts and uses Gemini or Ollama to draft an answer with source metadata.

This is a research prototype. The included Markdown files are illustrative summaries, not complete or verbatim SEC filings. Do not rely on answers as investment advice or as verified financial analysis.

## Requirements

- Docker Compose
- An LLM provider: Ollama running on the host, Ollama in Compose, or a Gemini API key
- For development without Docker: Python 3.12+ and `uv`

## Start locally

1. Create your local configuration:

   ```sh
   cp .env.example .env
   ```

2. Choose a provider in `.env`.

   **Host Ollama:** keep `LLM_PROVIDER=ollama`, set `OLLAMA_BASE_URL=http://host.docker.internal:11434`, and install/pull the configured models on the host:

   ```sh
   ollama pull qwen2.5:3b
   ollama pull nomic-embed-text
   ```

   On Linux, Ollama must listen on an interface Docker can reach. Restrict access with your host firewall. This local mode requires no paid API key. Model downloads require internet; runtime model calls remain local.

   **Ollama in Compose:** start the model service, pull the configured models, and point the API at it:

   ```sh
   docker compose --profile local-model up -d ollama
   docker compose exec ollama ollama pull qwen2.5:3b
   docker compose exec ollama ollama pull nomic-embed-text
   ```

   Set `OLLAMA_BASE_URL=http://ollama:11434` in `.env` before starting the API. The Compose Ollama service uses a persistent volume for downloaded models.

   **Gemini:** set `LLM_PROVIDER=gemini` and provide `GEMINI_API_KEY`. Defaults are `gemini-3.5-flash` for chat and `models/gemini-embedding-001` for embeddings.

3. Build and start the API and database:

   ```sh
   docker compose up --build -d api
   ```

   The API is published on `127.0.0.1:8000` and PostgreSQL on `127.0.0.1:5432`, both loopback-only. If host port 5432 is taken, set `POSTGRES_HOST_PORT` (for example `POSTGRES_HOST_PORT=5434` in `.env`) and use that port in `DATABASE_URL`.

   To run locally without the API container, start PostgreSQL with Compose (`docker compose up -d db`) and override `DATABASE_URL` in your shell (keep `db` in `.env` for the container), for example `DATABASE_URL=postgresql+psycopg://rag:rag@127.0.0.1:5432/sec_rag uv run uvicorn app.api:app --reload`. `OLLAMA_BASE_URL` must be reachable from the host process.

4. Index the sample filings:

   ```sh
   docker compose exec api sec-rag-index
   ```

## Indexing behavior

Indexing computes embeddings first, then upserts and prunes in one database transaction. A failed write rolls back. The default run removes stale chunks only for files it processed, so files missing from a partial input directory are preserved.

To remove filings that are no longer in the input directory, explicitly run:

```sh
docker compose exec api sec-rag-index --reset
```

`--reset` requires `data/filings/MANIFEST` to list exactly the Markdown files present. Update the manifest when adding or removing files. To use another manifest, pass `--manifest PATH` to the indexer. A mismatch refuses the reset before changing the index.

Each provider and embedding model has its own collection. Re-index after changing `LLM_PROVIDER` or the embedding model; otherwise the new collection has no sources. Collection names include a model hash, so re-index once after upgrading from an older version that used unhashed names. Old collections are not automatically deleted.

## Architecture and choices

```mermaid
flowchart LR
    F[Markdown filings] --> I[sec-rag-index]
    I --> C[Parse and chunk]
    C --> E[Embedding provider]
    E --> DB[(PostgreSQL + pgvector)]
    Q[POST /api/v1/ask] --> V[Validate question and ticker]
    V --> R[LangGraph retrieve node]
    R --> DB
    R -->|matches| G[Generate answer]
    R -->|no matches| N[No-results answer]
    G --> A[Answer + source excerpts]
    N --> A
    M[Gemini or Ollama] --> E
    M --> G
```

The API and input models are in `app/api.py` and `app/models.py`. `app/rag.py` owns the LangGraph question flow. `app/providers.py` builds chat and embedding clients; `app/storage.py` owns PostgreSQL/pgvector setup and index writes; `app/indexer.py` parses and chunks the Markdown files. Provider selection is configuration-driven, so the RAG flow does not depend on a vendor SDK.

The prototype uses 1,000-character chunks with 150-character overlap as a simple baseline. Overlap keeps a little neighboring context when a passage crosses a chunk boundary. Embeddings support semantic retrieval; PostgreSQL/pgvector keeps the index durable and shared across API processes. The indexer embeds before writing, then upserts and prunes in one database transaction so a failed write rolls back. The default prune is scoped to the files processed; global cleanup requires an explicit reset and matching corpus manifest.

A whole filing can exceed a practical prompt budget, and cost grows with every question, so the service sends only the top few retrieved passages instead of a full document. The trade-off is that an answer can miss context no retrieved chunk contains; raising `RETRIEVAL_TOP_K` or the chunk size widens coverage at the cost of tokens and latency. Gemini defaults to `gemini-3.5-flash` because it supports `generateContent` on the current v1beta API and favors latency and cost for interactive questions; set `GEMINI_CHAT_MODEL` if your key cannot access it.

## Ask a question

```sh
curl -sS http://127.0.0.1:8000/api/v1/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"What supply-chain risks does NVIDIA describe?","ticker":"NVDA"}'
```

`question` is required. `ticker` is optional and is normalized to uppercase. A successful response contains an `answer` and a `sources` list with document metadata and excerpts. If no excerpts pass the retrieval threshold, the API returns HTTP 200 with an empty `sources` list. A successful response looks like this (excerpt shortened):

```json
{
  "answer": "NVIDIA depends on a limited number of suppliers and faces concentration risk [nvidia-2025-risk-factors].",
  "sources": [
    {
      "document_id": "nvidia-2025-risk-factors",
      "ticker": "NVDA",
      "filing_type": "10-K",
      "period": "FY2025",
      "section": "Risk Factors",
      "excerpt": "We depend on a limited number of suppliers and contract manufacturers ..."
    }
  ]
}
```

Invalid requests return HTTP 422. Model timeouts return 504, other model failures return 502, and storage failures return 503. Errors use this shape:

```json
{"error":{"code":"invalid_request","message":"Invalid or incomplete request.","details":[{"field":"question","type":"missing"}]}}
```

## Health checks

- `GET /health`: liveness only. Returns `{"status":"ok"}` when the process is up, even before the database is initialized or indexed. Docker Compose uses it for the container healthcheck.
- `GET /ready`: database and active-collection check plus provider model capability check. Reports `index` as `ready`, `empty`, or `unavailable`, and `model` as `reachable` or `unreachable`; results are cached for 10 seconds. Use it for readiness and traffic routing.

## Configuration

Copy `.env.example` to `.env`. Common settings:

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `ollama` | `ollama` or `gemini` |
| `GEMINI_API_KEY` | empty | Required for Gemini |
| `OLLAMA_BASE_URL` | `http://host.docker.internal:11434` | Ollama endpoint reachable from the API container |
| `OLLAMA_CHAT_MODEL` | `qwen2.5:3b` | Ollama chat model |
| `OLLAMA_EMBEDDING_MODEL` | `nomic-embed-text` | Ollama embedding model |
| `GEMINI_CHAT_MODEL` | `gemini-3.5-flash` | Gemini chat model |
| `GEMINI_EMBEDDING_MODEL` | `models/gemini-embedding-001` | Gemini embedding model |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `150` | Filing chunking settings |
| `RETRIEVAL_TOP_K` | `4` | Maximum retrieved excerpts |
| `RETRIEVAL_SCORE_THRESHOLD` | `0.25` | Minimum cosine similarity used by retrieval |
| `MODEL_TIMEOUT_SECONDS` | `45` | Provider request timeout |
| `DB_STATEMENT_TIMEOUT_MS` | `15000` | PostgreSQL statement timeout |

The API has no authentication or rate limiting. Compose binds it to loopback for local use. Put an authenticated, rate-limited gateway in front of it before allowing access from other machines.

`POSTGRES_HOST_PORT` is Compose-only: it sets the loopback host port published for PostgreSQL and defaults to `5432`.

### Local model footprint

The example Ollama tags are `qwen2.5:3b` and `nomic-embed-text`. Their exact download sizes depend on the tag and quantization; check `ollama show` or the Ollama library before downloading. The chat model needs a few GB of memory in typical quantizations, and the embedding model adds memory while indexing or serving queries. CPU-only inference works but can be slow; more memory and a supported GPU improve throughput. These are practical estimates, not minimum hardware guarantees.

## Development

Requires Python 3.12+ and `uv`.

```sh
uv sync
uv run pytest
uv run ruff check .
uv run uvicorn app.api:app --reload
```

To run database-backed tests, start Compose PostgreSQL (`docker compose up -d db`), point `DATABASE_URL` at its loopback host port, index the files, then run:

```sh
RUN_INTEGRATION_TESTS=1 uv run pytest -m integration
```

Integration tests call real services and may use provider quota.

The default test suite uses fakes and does not require Gemini, Ollama, or PostgreSQL. Docker Compose includes PostgreSQL and can run Ollama with the `local-model` profile. `.env.example` contains configuration defaults but no credentials.

## Retrieval evaluation and load testing

The score threshold is a starting point, not a calibrated relevance probability. Evaluate retrieval against labeled questions before changing it. The JSONL input needs one object per line:

```json
{"question":"What risks does NVIDIA describe?","expected_document_id":"nvidia-2025-risk-factors","ticker":"NVDA"}
```

Run the evaluation against the configured database and embedding model:

```sh
uv run python scripts/eval_retrieval.py --questions labels.jsonl
```

It reports recall@k and the expected document's similarity score. The repository does not include a labeled evaluation set.

For a bounded local API load test:

```sh
uv run python scripts/load_test.py --requests 20 --concurrency 5
```

This sends real model and database requests. Increase load gradually and only test systems you own or are authorized to use.

## Concurrency and scaling

Each API request creates a fresh LangGraph state; the cached service shares reusable model clients and a SQLAlchemy connection pool, not question or user state. The ask endpoint is a synchronous FastAPI handler, so blocking database, embedding, and chat calls run in FastAPI's worker thread pool. Provider calls have timeouts, the database has connection and statement timeouts, and the indexer serializes its writes with a transaction-scoped PostgreSQL advisory lock.

The likely bottleneck is model inference and provider quotas, followed by database connections as request concurrency or corpus size grows. The included load-test script can measure end-to-end throughput and latency. For a larger deployment, first record latency and error rates separately for retrieval, embeddings, and generation, plus pool saturation and provider throttling. Then limit concurrent model calls and add rate limits/backoff; only after measuring should you consider async provider clients, a background ingest worker, or more API replicas. API replicas can share PostgreSQL, but model quotas and capacity are still shared. There is no distributed per-user state or authentication in this prototype.

## Known limitations

- Sample filings are short illustrative summaries, not full SEC filings.
- Generated claims are not independently verified. Sources show retrieved excerpts, not proof that each answer claim is supported.
- Retrieved text is marked as untrusted in the prompt, but prompt injection cannot be fully prevented.
- No answer-quality benchmark is included. Retrieval quality depends on the corpus, chunking, model, and question. `scripts/eval_retrieval.py` can measure recall against a labeled JSONL set, but the repository includes no labeled benchmark.
- No SEC downloader, upload endpoint, frontend, user history, authentication, rate limiter, or metrics exporter is included.
- Use SEC XBRL or structured financial data for precise numeric comparisons.
