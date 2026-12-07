# SEC Filing Research API

Document Q&A backend for financial analysts and researchers who need fast, source-backed answers from qualitative sections of long SEC 10-K/10-Q filings (FastAPI, LangGraph, PostgreSQL/pgvector, Ollama or Gemini). The bundled Markdown files in `data/filings/` are illustrative summaries for local testing, not verbatim filings; numeric financial analysis belongs in structured XBRL/SQL pipelines.

## Quickstart

Requires Docker Compose (plus Python 3.12+ and `uv` for host development). Internet access is required only for initial image, package, and model downloads; runtime Ollama inference stays local.

```sh
cp .env.example .env
```

Configure the provider in `.env`:

- **Host Ollama (default):** `LLM_PROVIDER=ollama`, `OLLAMA_BASE_URL=http://host.docker.internal:11434`. Pull `qwen2.5:3b` and `nomic-embed-text` on the host. On Linux, bind Ollama to a Docker-reachable interface and restrict it via firewall.
- **Compose Ollama:** `docker compose --profile local-model up -d ollama`, pull both models inside the container (`docker compose exec ollama ollama pull qwen2.5:3b` and `nomic-embed-text`), and set `OLLAMA_BASE_URL=http://ollama:11434`.
- **Gemini:** `LLM_PROVIDER=gemini` and `GEMINI_API_KEY=<key>`.

Start and index:

```sh
docker compose up --build -d api
docker compose exec api sec-rag-index
```

Compose binds the API to `127.0.0.1:8000` and PostgreSQL to `127.0.0.1:${POSTGRES_HOST_PORT:-5432}`.

For host development against Compose PostgreSQL:

```sh
docker compose up -d db
uv sync
DATABASE_URL=postgresql+psycopg://rag:rag@127.0.0.1:5432/sec_rag \
  OLLAMA_BASE_URL=http://127.0.0.1:11434 \
  uv run uvicorn app.api:app --reload
```

## API

Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`

```sh
curl -sS http://127.0.0.1:8000/ready
# {"status":"ok","index":"ready","model":"reachable"}

curl -sS http://127.0.0.1:8000/api/v1/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"What supply-chain risks does NVIDIA describe?","ticker":"NVDA"}'

curl -sS http://127.0.0.1:8000/api/v1/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"What supply-chain risks does NVIDIA describe?"}'
```

- `POST /api/v1/ask`: `question` (required), `ticker` (optional, normalized to uppercase). Returns `200` with `answer` and `sources` (empty `sources` when nothing clears `RETRIEVAL_SCORE_THRESHOLD`).
- `GET /health`: liveness (`{"status":"ok"}`); used by the Docker healthcheck.
- `GET /ready`: checks DB/active collection (`ready` / `empty` / `unavailable`) and provider model capability (`reachable` / `unreachable`, 10s cache). Returns `503` when the index is empty or the service is degraded.
- Error codes: `422` validation (`invalid_request`), `429` provider quota/rate limit (`model_rate_limited`, with `Retry-After`), `502` provider failure (`model_error`), `503` DB/storage failure (`storage_error`), `504` timeout (`model_timeout`).

Response and error shapes:

```json
{
  "answer": "NVIDIA relies heavily on third-party manufacturing partners, notably TSMC [nvidia-2025-risk-factors].",
  "sources": [
    {
      "document_id": "nvidia-2025-risk-factors",
      "ticker": "NVDA",
      "filing_type": "10-K",
      "period": "FY2025",
      "section": "Risk Factors",
      "excerpt": "NVIDIA's business depends on third-party manufacturing, assembly, testing, and packaging partners..."
    }
  ]
}
```

```json
{"error":{"code":"invalid_request","message":"Invalid or incomplete request.","details":[{"field":"question","type":"missing"}]}}
```

## Indexing

`sec-rag-index` computes all embeddings in bounded batches first, then upserts chunks and prunes stale rows for processed documents in a single PostgreSQL transaction guarded by a transaction-scoped advisory lock (`pg_advisory_xact_lock`). Any failure leaves the previous index intact.

- **Full corpus prune (`--reset`):** `docker compose exec api sec-rag-index --reset` also deletes chunks for removed files. Requires `data/filings/MANIFEST` (or `--manifest PATH`) to match the exact `.md` file set on disk; mismatches abort before writing.
- **Collection isolation:** Collections are keyed by provider + embedding model hash. Switching `LLM_PROVIDER` or the embedding model requires rerunning `sec-rag-index`; old collections are left untouched.

## Adding Your Own Documents

Create a `.md` file under `data/filings/` with this frontmatter:

```markdown
---
ticker: AAPL
filing_type: 10-K
period: FY2025
section: Risk Factors
---
Your text here.
```

Then run:

```sh
docker compose exec api sec-rag-index
```

The default index run processes every `data/filings/*.md` and leaves other filings untouched. If you delete a file, update `data/filings/MANIFEST` and run `sec-rag-index --reset`.

## Architecture & Decisions

```mermaid
flowchart LR
    F[Markdown filings] --> I[sec-rag-index] --> E[Embeddings] --> DB[(PostgreSQL + pgvector)]
    Q[POST /api/v1/ask] --> V[Pydantic validation] --> R[LangGraph: retrieve] --> DB
    R -->|matches| G[LangGraph: generate] --> A[Answer + sources]
    R -->|no matches| N[LangGraph: no_results] --> A
```

- **Module boundaries:** `app/api.py` (HTTP, middleware, error mapping), `app/models.py` (schemas), `app/rag.py` (LangGraph flow against LangChain core interfaces—no vendor SDK imports), `app/providers.py` (Gemini/Ollama factories & probes), `app/storage.py` (pgvector & transactional writes), `app/indexer.py` (frontmatter parser & chunker), `app/config.py` (validated `pydantic-settings`).
- **RAG vs. full-context:** Full filings blow up prompt cost and latency per query; retrieving top-k excerpts bounds context size and gives traceable citations at the cost of missing unretrieved context.
- **Chunking & store:** `1000` chars / `150` overlap is an untuned baseline. `pgvector` keeps vectors and metadata filters (`ticker`) in one durable store shared across API replicas.
- **Logging:** One structured JSON line per request (`request_id`, path, status, duration; plus `retrieved_count` and `provider` on `/ask`). Prompts and filing bodies are never logged.

## Models & Configuration

| Provider | Chat default | Embedding default | Trade-off |
|---|---|---|---|
| `ollama` (default) | `qwen2.5:3b` | `nomic-embed-text` | Local, zero API keys/billing; ~3–4 GB RAM total, runs on CPU at lower speed and quality (initial model pull needs internet). |
| `gemini` | `gemini-3.5-flash` | `models/gemini-embedding-001` | Low-latency, cost-efficient hosted option; override `GEMINI_CHAT_MODEL` if your key uses another Flash model. |

**Why these models:**

- **Hosted (`gemini-3.5-flash` + `models/gemini-embedding-001`):** Grounded RAG answers synthesize and cite retrieved excerpts rather than relying on heavy open-ended reasoning, so a Flash-tier model hits the right latency-to-cost balance with reliable instruction following. Pairing it with `models/gemini-embedding-001` keeps chat and embeddings under one provider and API key.
- **Local (`qwen2.5:3b` + `nomic-embed-text`):** Sized to run the full RAG pipeline on a standard laptop CPU (~3–4 GB RAM, no GPU or paid key). `qwen2.5:3b` is light enough for CPU inference while still following grounded-citation prompts; `nomic-embed-text` is a compact (~274 MB) embedding model with solid English retrieval quality. Both can be swapped via env vars (e.g., `gemma3:1b-it-qat` or `bge-m3`).
- **Zero-code switching:** Changing `LLM_PROVIDER` or model names requires no code changes, and each provider + embedding model uses its own isolated pgvector collection so vector spaces never collide.

Key environment variables (`.env.example` contains defaults, no secrets):

| Variable | Default | Notes |
|---|---|---|
| `LLM_PROVIDER` | `ollama` | `ollama` or `gemini` |
| `GEMINI_API_KEY` | empty | Required when `LLM_PROVIDER=gemini` |
| `OLLAMA_BASE_URL` | `http://host.docker.internal:11434` | Ollama endpoint from API container |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `150` | `CHUNK_OVERLAP < CHUNK_SIZE` |
| `RETRIEVAL_TOP_K` | `4` | Max chunks passed to generation |
| `RETRIEVAL_SCORE_THRESHOLD` | `0.25` | Cosine similarity floor (uncalibrated baseline) |
| `MODEL_TIMEOUT_SECONDS` | `45` | Chat and embedding request timeout |
| `DB_STATEMENT_TIMEOUT_MS` | `15000` | PostgreSQL `statement_timeout` |
| `POSTGRES_HOST_PORT` | `5432` | Compose-only loopback port |

## Testing & Utility Scripts

```sh
uv run pytest        # unit tests only (fakes, no DB or LLM calls)
uv run ruff check .
```

The default `uv run pytest` suite covers happy-path retrieval/generation, input validation (`422`), empty retrieval results (`200` with `sources: []`), and provider/storage errors, rate limits, and timeouts (`429`/`502`/`503`/`504`), plus indexer, config, and storage unit tests.

Live integration tests (against running PostgreSQL + indexed data + configured provider):

```sh
RUN_INTEGRATION_TESTS=1 uv run pytest -m integration
```

Optional local scripts (no labeled dataset is bundled):

```sh
# Recall@k against JSONL lines: {"question": "...", "expected_document_id": "...", "ticker": "NVDA"}
uv run python scripts/eval_retrieval.py --questions labels.jsonl

# Bounded local load test
uv run python scripts/load_test.py --requests 20 --concurrency 5
```

## Concurrency & Scaling

- **Current design:** Fresh `RagState` per request; cached `RagService` shares thread-safe clients and a bounded SQLAlchemy pool. `/api/v1/ask` is a sync FastAPI handler running blocking DB/HTTP calls in the worker thread pool. Provider calls, DB connections, and SQL statements are timeout-bounded; index writes serialize per collection via advisory lock.
- **Bottlenecks:** LLM inference latency and provider rate limits first, then DB connection pool and vector scan load as concurrency and corpus size grow.
- **Scaling order:**
  1. Instrument per-stage latency, error rates, pool saturation, and provider throttling (retrieval vs. embedding vs. generation).
  2. Cap concurrent model calls (bounded concurrency / gateway rate limits) and add backoff/circuit breaking.
  3. Move to end-to-end async ASGI clients, decouple ingestion onto a background worker queue, and scale stateless API replicas against shared PostgreSQL (sizing per-replica pools or fronting Postgres with PgBouncer).

## Known Limitations

- Illustrative sample corpus only; no SEC EDGAR downloader or upload endpoint.
- No independent claim verification—`sources` reflect retrieved excerpts, not proof of faithfulness.
- Excerpts are delimited and marked untrusted in the prompt, which reduces but does not eliminate prompt injection.
- `RETRIEVAL_SCORE_THRESHOLD` is uncalibrated on the small sample corpus; unrelated queries may still return chunks until evaluated on real data.
- Stateless single-turn Q&A only; no conversation history, user management, authentication, rate limiting, metrics exporter, or frontend (Compose binds ports to loopback).

## Next Steps

- **Real corpus & retrieval calibration:** Ingest actual SEC EDGAR filings and calibrate `RETRIEVAL_SCORE_THRESHOLD`, chunking, and `RETRIEVAL_TOP_K` against a labeled evaluation set (`scripts/eval_retrieval.py`).
- **Production hardening:** Add authentication, per-client rate limiting, and OpenTelemetry/Prometheus metrics for retrieval, embedding, and generation latency.
- **Scale-out path:** Follow the [Concurrency & Scaling](#concurrency--scaling) steps—add pgvector HNSW/IVFFlat indexing as the corpus grows, move to async clients, and offload ingestion to background workers.
