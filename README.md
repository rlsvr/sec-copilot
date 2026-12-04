# SEC Filing Research API

A small document Q&A backend for qualitative sections of SEC 10-K/10-Q filings. It helps analysts and researchers find source-backed context in long company filings. It is a prototype, not investment advice; numeric financial analysis belongs in structured XBRL/SQL workflows.

## Architecture

```text
Markdown filings -> CLI chunker -> embeddings -> PostgreSQL + pgvector
                                              |
HTTP /ask -> LangGraph retrieval -> no-results or generate -> answer + exact source excerpts
```

FastAPI owns request validation and HTTP errors. `app/rag.py` defines the LangGraph retrieval/generation flow against LangChain core interfaces (`VectorStore`, `Embeddings`, and `BaseChatModel`), without importing vendor-specific Gemini, Ollama, or PGVector classes. `app/providers.py` builds provider clients; `app/storage.py` configures PGVector and cosine distance; `app/indexer.py` parses and chunks Markdown; `app/config.py` validates environment settings. Provider/model-specific collections prevent incompatible embedding spaces from mixing. The included sample excerpts are illustrative, summarized teaching data, not verbatim SEC filings.

The indexer defaults to 1,000-character chunks with 150-character overlap: a compact baseline that keeps adjacent context, not a tuned optimum. Re-running it upserts chunks by deterministic ID and prunes only the chunks of the filings it just processed, so a partial input directory leaves other filings untouched; `--reset` additionally removes chunks of filings that are no longer in the directory, after checking the corpus against a manifest. Collection names include a short hash of the original embedding model identifier, so models whose sanitized names collide cannot share a vector space. PostgreSQL/pgvector provides durable shared storage and metadata filters. Gemini is the hosted mode; Ollama is the free local mode, with lower speed/quality expected from a small local model. RAG trades some whole-document context for bounded prompt size and source traceability; full-context prompting can be stronger for a single filing, while retrieval is useful across a growing archive.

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

Re-running `sec-rag-index` upserts the current chunks and removes stale chunks belonging to the files it just read, so edits and chunk-size changes do not leave stale excerpts behind. Filings missing from `data/filings` are left alone. The upsert and all pruning run in one transaction: readers see either the old index or the new one, and a failed run changes nothing. `docker compose exec api sec-rag-index --reset` also deletes chunks of removed filings, but only after `data/filings/MANIFEST` lists exactly the Markdown files present, which guards against pruning a partial corpus. Update the manifest when you add or remove a filing, or pass `--manifest PATH`.

To run Ollama in Compose instead, use `docker compose --profile local-model up -d ollama`, pull models with `docker compose exec ollama ollama pull qwen2.5:3b` and `docker compose exec ollama ollama pull nomic-embed-text`. Set `OLLAMA_BASE_URL=http://ollama:11434` in `.env`, then restart the API. The Compose environment uses `.env` values and falls back to the host Ollama URL when unset.

Check health and ask a question:

```sh
curl http://localhost:8000/health
curl -X POST http://localhost:8000/api/v1/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"What supply-chain risks does NVIDIA describe?","ticker":"NVDA"}'
curl -X POST http://localhost:8000/api/v1/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"What risks are described for an unknown company?","ticker":"UNKNOWN"}'
```

`/health` reports `index` as `ready`, `empty` (with a startup warning when the active collection has no chunks), or `unavailable` (HTTP 503 when the collection check fails). Use it for liveness. `/ready` additionally verifies that the configured models exist and advertise the required capability (chat completion for the chat model, embedding for the embedding model), caching the result for 10 seconds per model configuration and credential; it returns HTTP 503 with `model: "unreachable"` when the check fails. Use it for readiness and traffic routing. Database work is bounded by `DB_STATEMENT_TIMEOUT_MS` (default 15000) and the connection pool is sized for the default request thread count.

A successful response includes the answer and source metadata with the retrieved excerpt; no relevant matches return HTTP 200 with an empty `sources` list:

```json
{"answer":"NVIDIA describes supply-chain risks... [Source: nvidia-2025-risk-factors]","sources":[{"document_id":"nvidia-2025-risk-factors","ticker":"NVDA","filing_type":"10-K","period":"FY2025","section":"Risk Factors","excerpt":"The company relies on a limited number of suppliers..."}]}
```

Errors use one JSON envelope, for example an invalid request returns HTTP 422:

```json
{"error":{"code":"invalid_request","message":"Invalid or incomplete request.","details":[{"field":"question","type":"missing"}]}}
```

Interactive API docs: <http://localhost:8000/docs>.

### Local load test

With the API and its configured database/model running, send a bounded concurrent test (default: 100 requests, 20 workers):

```sh
python3 scripts/load_test.py --requests 100 --concurrency 20
```

Increase `--requests` and `--concurrency` gradually. This uses real model and database calls, so it can consume provider quota and load your machine; run only against your own local or authorized deployment. Reports throughput, mean/p95/max latency, status counts, and transport/5xx failures.

### Retrieval evaluation

`RETRIEVAL_SCORE_THRESHOLD` defaults to `0.25`, which is a starting point rather than a calibrated cutoff. Measure it against labeled questions before changing retrieval settings:

```sh
python3 scripts/eval_retrieval.py --questions labels.jsonl
```

The JSONL format is one object per line: `{"question": "...", "expected_document_id": "...", "ticker": "NVDA"}` (`ticker` optional). The script reports recall@k and the expected document's similarity score so you can compare it with the configured threshold.

## Gemini mode

Set `LLM_PROVIDER=gemini` and `GEMINI_API_KEY` in `.env`. Defaults are `gemini-3.5-flash` for chat and `models/gemini-embedding-001` for embeddings: the Flash model is selected for responsive, cost-conscious answers, while the embedding model provides a dedicated text-vector representation for retrieval. Older models such as `gemini-2.5-flash` may be unavailable to new API keys, so keep `GEMINI_CHAT_MODEL` on a model your key can access. API access and quotas may require an account or billing configuration. Ollama is the no-paid-key local option. Each provider/model uses its own vector collection, so rerun `sec-rag-index` after switching providers or embedding models: without that step the new collection is empty and `/ask` returns HTTP 200 with an empty `sources` list instead of an error. Collection names include a short hash of the model identifier; after upgrading from a version that did not include it, rerun `sec-rag-index` once.

## Development and tests

Requires Python 3.12+ and `uv`.

```sh
uv sync
uv run pytest
uv run ruff check .
uv run uvicorn app.api:app --reload
```

The database is reachable by the API over Compose's private network as `db:5432`; its port is not published to the host. For host-run development, publish a loopback-only port explicitly (for example `127.0.0.1:55432:5432`) and set `DATABASE_URL` to that local port, alongside setting `OLLAMA_BASE_URL` to a host-reachable endpoint.

`uv run pytest` uses fakes and covers request validation (`422`), successful retrieval and no-match responses (`200`, with empty `sources` for no match), provider errors (`502`), timeouts (`504`), and storage errors (`503`), without external service calls. These responses use the `{"error":{"code":"...","message":"..."}}` envelope for errors. Request logs include a request ID, status, duration, ticker, retrieved count, and configured provider. For an end-to-end test, start PostgreSQL and the configured model, index the sample data, then run `RUN_INTEGRATION_TESTS=1 uv run pytest -m integration`.

## Local model requirements and limits

Ollama model downloads require internet. `qwen2.5:3b` and `nomic-embed-text` run locally; memory and speed vary by quantization and hardware. A few GB of RAM may work for the small chat model, but CPU-only generation may be slow. No benchmark or minimum hardware guarantee is claimed. Larger models generally need more memory and may benefit from a GPU.

## Concurrency and scaling

- **Request isolation:** Each `RagService.ask()` invocation creates a new LangGraph state from that request's question and ticker. `get_rag_service()` is cached per process and shares model clients and the PGVector/SQLAlchemy pool, not mutable per-request state.
- **Blocking work:** The `/api/v1/ask` handler is a synchronous `def`; FastAPI runs it in its threadpool. Embedding HTTP, synchronous psycopg retrieval, and LLM HTTP are blocking. The indexer runs as a separate CLI process.
- **Already implemented:** Provider timeouts, one Gemini retry, stateless API instances backed by shared PostgreSQL, and structured JSON logs with request ID and duration.
- **Next steps:** First measure retrieval and generation latency and error rates separately, then limit concurrency (rate limit or semaphore) at the measured bottleneck, and only then expand capacity with API replicas or a separate ingest queue; consider async clients for higher throughput; add exponential backoff and circuit breaking for transient provider errors; export latency, error, and saturation metrics.
- **Likely bottleneck:** Model inference and embedding throughput dominate latency; the database becomes relevant as the indexed corpus and concurrent retrieval load grow. Multiple API replicas can share PostgreSQL, but ingestion coordination and collection updates need operational control.

This prototype has no rate limiter, worker queue, metrics exporter, or circuit breaker.

## Known limitations

- Sample content is short illustrative material, not a substitute for complete filings.
- Retrieval quality depends on chunking, embeddings, and query wording; no quality benchmark is included. If the corpus or retrieval settings grow, a small `pydantic-evals` regression suite for retrieval recall and abstention is a possible next step.
- The API returns retrieved excerpts as sources. It does not independently verify every generated claim, and retrieved filing text is treated as untrusted but prompt injection is not fully preventable.
- No SEC downloader, frontend, authentication, user history, or document upload endpoint.
- SQL/XBRL should be used for precise numeric comparisons; this RAG focuses on narrative sections.
