# SEC Filing Research API

A small document Q&A backend for qualitative sections of SEC 10-K/10-Q filings. It helps analysts and researchers find source-backed context in long company filings. It is a prototype, not investment advice; numeric financial analysis belongs in structured XBRL/SQL workflows.

## Architecture

```text
Markdown filings -> CLI chunker -> embeddings -> PostgreSQL + pgvector
                                              |
HTTP /ask -> LangGraph retrieval -> no-results or generate -> answer + exact source excerpts
```

FastAPI owns request validation and HTTP errors. `app/rag.py` defines the LangGraph retrieval/generation flow; `app/providers.py` builds Gemini or Ollama model clients; `app/storage.py` configures PGVector and cosine distance; `app/indexer.py` parses and chunks Markdown; `app/config.py` validates environment settings. Provider/model-specific collections prevent incompatible embedding spaces from mixing. The included sample excerpts are illustrative, summarized teaching data, not verbatim SEC filings.

The indexer defaults to 1,000-character chunks with 150-character overlap: a compact baseline that keeps adjacent context, not a tuned optimum. PostgreSQL/pgvector provides durable shared storage and metadata filters. Gemini is the hosted mode; Ollama is the free local mode, with lower speed/quality expected from a small local model. RAG trades some whole-document context for bounded prompt size and source traceability; full-context prompting can be stronger for a single filing, while retrieval is useful across a growing archive.

## Run with Docker

```sh
cp .env.example .env
docker compose up --build -d db
```

Install and start Ollama on the host, then pull the local models:

```sh
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

For host-run Ollama, set `OLLAMA_BASE_URL=http://host.docker.internal:11434` in `.env`. On Linux, Ollama usually listens only on `127.0.0.1:11434`; set `OLLAMA_HOST=0.0.0.0:11434` (or another Docker-reachable interface) and allow the Docker bridge through the host firewall. Compose maps `host.docker.internal` to the host gateway. Then start API and index:

```sh
docker compose up --build -d api
docker compose exec api sec-rag-index
```

Use `docker compose exec api sec-rag-index --reset` to delete and rebuild only the currently configured provider/model collection.

To run Ollama in Compose instead, use `docker compose --profile local-model up -d ollama`, pull models with `docker compose exec ollama ollama pull qwen2.5:3b` and `docker compose exec ollama ollama pull nomic-embed-text`. Set `OLLAMA_BASE_URL=http://ollama:11434` in `.env`, then restart the API. The Compose environment uses `.env` values and falls back to the service URL when unset.

Check health and ask a question:

```sh
curl http://localhost:8000/health
curl -X POST http://localhost:8000/api/v1/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"What supply-chain risks does NVIDIA describe?","ticker":"NVDA"}'
```

Interactive API docs: <http://localhost:8000/docs>.

## Gemini mode

Set `LLM_PROVIDER=gemini` and `GEMINI_API_KEY` in `.env`. The configured Gemini chat and embedding models are used through the same provider interface. API access and quotas may require an account or billing configuration. Gemini is a convenient hosted option; Ollama is the no-paid-key local option. Each provider/model uses its own vector collection, so rerun `sec-rag-index` after switching providers or embedding models.

## Development and tests

Requires Python 3.12+ and `uv`.

```sh
uv sync
uv run pytest
uv run ruff check .
uv run uvicorn app.api:app --reload
```

For host-run development, set `DATABASE_URL` and `OLLAMA_BASE_URL` to `localhost` endpoints instead of the Docker service names in `.env.example`.

Tests use fakes and do not call PostgreSQL, Gemini, or Ollama. Request logs include a request ID, status, duration, ticker, retrieved count, and configured provider. For an end-to-end test, start PostgreSQL and the configured model, index the sample data, then run `RUN_INTEGRATION_TESTS=1 uv run pytest -m integration`.

## Local model requirements and limits

Ollama model downloads require internet. `qwen2.5:3b` and `nomic-embed-text` run locally; memory and speed vary by quantization and hardware. A few GB of RAM may work for the small chat model, but CPU-only generation may be slow. No benchmark or minimum hardware guarantee is claimed. Larger models generally need more memory and may benefit from a GPU.

## Concurrency and scaling

- **Request isolation:** Each `RagService.ask()` invocation creates a new LangGraph state from that request's question and ticker. `get_rag_service()` is cached per process and shares model clients and the PGVector/SQLAlchemy pool, not mutable per-request state.
- **Blocking work:** The `/api/v1/ask` handler is a synchronous `def`; FastAPI runs it in its threadpool. Embedding HTTP, synchronous psycopg retrieval, and LLM HTTP are blocking. The indexer runs as a separate CLI process.
- **Already implemented:** Provider timeouts, one Gemini retry, stateless API instances backed by shared PostgreSQL, and structured JSON logs with request ID and duration.
- **Next steps:** First measure retrieval and generation latency and error rates separately, then limit concurrency (rate limit or semaphore) at the measured bottleneck, and only then expand capacity with API replicas or a separate ingest queue; consider async clients for higher throughput; add exponential backoff and circuit breaking for transient provider errors; export latency, error, and saturation metrics.
- **Likely bottleneck:** Model inference and embedding throughput dominate latency; the database becomes relevant as the indexed corpus and concurrent retrieval load grow. Multiple API replicas can share PostgreSQL, but ingestion coordination and collection updates need operational control.

This prototype has no rate limiter, worker queue, metrics exporter, circuit breaker, or load test.

## Known limitations

- Sample content is short illustrative material, not a substitute for complete filings.
- Retrieval quality depends on chunking, embeddings, and query wording; no quality benchmark is included. If the corpus or retrieval settings grow, a small `pydantic-evals` regression suite for retrieval recall and abstention is a possible next step.
- The API returns retrieved excerpts as sources. It does not independently verify every generated claim.
- No SEC downloader, frontend, authentication, user history, or document upload endpoint.
- SQL/XBRL should be used for precise numeric comparisons; this RAG focuses on narrative sections.
