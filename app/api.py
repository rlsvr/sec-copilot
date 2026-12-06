import logging
import re
import time
import uuid
from collections.abc import Callable
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Annotated

import structlog
from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from structlog.contextvars import bind_contextvars, clear_contextvars, merge_contextvars

from app.config import get_settings
from app.errors import ModelInvocationError, ModelRateLimitError, ModelTimeoutError, StorageError
from app.models import AskRequest, AskResponse, Source
from app.providers import build_models, model_reachable
from app.rag import RagService
from app.storage import build_vector_store, collection_is_empty, collection_name

logging.basicConfig(level=logging.INFO)
structlog.configure(
    processors=[merge_contextvars, structlog.processors.TimeStamper(fmt="iso"), structlog.processors.JSONRenderer()],
)
logger = structlog.get_logger()

REQUEST_ID_PATTERN = re.compile(r"\A[A-Za-z0-9._:-]{1,128}\Z")


def _request_id(raw: str | None) -> str:
    return raw if raw and REQUEST_ID_PATTERN.match(raw) else str(uuid.uuid4())


@lru_cache
def get_rag_service() -> RagService:
    settings = get_settings()
    chat, embeddings = build_models(settings)
    store = build_vector_store(settings, embeddings)
    return RagService(
        store,
        embeddings,
        chat,
        settings.retrieval_top_k,
        settings.retrieval_score_threshold,
    )


def get_rag_service_provider() -> Callable[[], RagService]:
    return get_rag_service


def get_index_status_provider() -> Callable[[], bool]:
    return lambda: collection_is_empty(get_settings())


def get_model_status_provider() -> Callable[[], bool]:
    return lambda: model_reachable(get_settings())


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings = get_settings()
    try:
        if collection_is_empty(settings):
            logger.warning(
                "active_collection_empty",
                provider=settings.llm_provider,
                collection=collection_name(settings),
            )
    except StorageError:
        logger.warning("collection_check_failed", provider=settings.llm_provider)
    yield


app = FastAPI(title="SEC Filing Research API", version="0.1.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
    details = [
        {
            "field": ".".join(map(str, error["loc"][1:])) or str(error["loc"][0]),
            "type": error["type"],
        }
        for error in exc.errors()
    ]
    return JSONResponse(
        status_code=422,
        content={"error": {"code": "invalid_request", "message": "Invalid or incomplete request.", "details": details}},
    )


@app.exception_handler(ModelTimeoutError)
async def model_timeout_handler(_: Request, exc: ModelTimeoutError) -> JSONResponse:
    logger.error("model_timeout", error_type=type(exc.__cause__ or exc).__name__, provider=get_settings().llm_provider)
    return JSONResponse(
        status_code=504,
        content={"error": {"code": "model_timeout", "message": "The model request timed out."}},
    )


@app.exception_handler(ModelRateLimitError)
async def model_rate_limit_handler(_: Request, exc: ModelRateLimitError) -> JSONResponse:
    logger.error("model_rate_limited", error_type=type(exc.__cause__ or exc).__name__, provider=get_settings().llm_provider)
    return JSONResponse(
        status_code=429,
        content={"error": {"code": "model_rate_limited", "message": "The model provider rate limit was reached. Retry later."}},
        headers={"Retry-After": "60"},
    )


@app.exception_handler(ModelInvocationError)
async def model_error_handler(_: Request, exc: ModelInvocationError) -> JSONResponse:
    logger.error("model_error", error_type=type(exc.__cause__ or exc).__name__, provider=get_settings().llm_provider)
    return JSONResponse(
        status_code=502,
        content={"error": {"code": "model_error", "message": "The model request failed."}},
    )


@app.exception_handler(StorageError)
async def storage_error_handler(_: Request, exc: StorageError) -> JSONResponse:
    logger.error("storage_request_failed", error_type=type(exc.__cause__ or exc).__name__)
    return JSONResponse(
        status_code=503,
        content={"error": {"code": "storage_error", "message": "Document search is temporarily unavailable."}},
    )


@app.exception_handler(Exception)
async def unexpected_error_handler(_: Request, exc: Exception) -> JSONResponse:
    logger.exception("unhandled_error", error_type=type(exc).__name__)
    return JSONResponse(
        status_code=500,
        content={"error": {"code": "internal_error", "message": "An internal error occurred."}},
    )


@app.middleware("http")
async def request_logging(request: Request, call_next):
    request_id = _request_id(request.headers.get("X-Request-ID"))
    clear_contextvars()
    bind_contextvars(request_id=request_id)
    started = time.perf_counter()
    try:
        try:
            response = await call_next(request)
        except Exception as exc:
            # The generic exception handler runs outside this middleware and cannot attach the request ID.
            logger.exception("unhandled_error", error_type=type(exc).__name__)
            response = JSONResponse(
                status_code=500,
                content={"error": {"code": "internal_error", "message": "An internal error occurred."}},
            )
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "http_request",
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            duration_ms=round((time.perf_counter() - started) * 1000, 2),
        )
        return response
    finally:
        clear_contextvars()


@app.get("/health")
def health():
    """Liveness only: the process is up. Readiness (DB, index, models) is /ready."""
    return {"status": "ok"}


@app.get("/ready")
def ready(
    index_empty: Annotated[Callable[[], bool], Depends(get_index_status_provider)],
    model_ok: Annotated[Callable[[], bool], Depends(get_model_status_provider)],
):
    try:
        empty = index_empty()
    except StorageError:
        return JSONResponse(
            status_code=503,
            content={"status": "degraded", "index": "unavailable", "model": "unknown"},
        )
    if empty:
        return JSONResponse(
            status_code=503,
            content={"status": "degraded", "index": "empty", "model": "unknown"},
        )
    index = "ready"
    if not model_ok():
        return JSONResponse(
            status_code=503,
            content={"status": "degraded", "index": index, "model": "unreachable"},
        )
    return {"status": "ok", "index": index, "model": "reachable"}


@app.post("/api/v1/ask", response_model=AskResponse)
def ask(
    payload: AskRequest,
    service_provider: Annotated[Callable[[], RagService], Depends(get_rag_service_provider)],
) -> AskResponse:
    started = time.perf_counter()
    service = service_provider()
    result = service.ask(payload.question, payload.ticker)
    docs = result.get("documents", [])
    logger.info(
        "rag_request",
        ticker=payload.ticker,
        retrieved_count=len(docs),
        duration_ms=round((time.perf_counter() - started) * 1000, 2),
        provider=get_settings().llm_provider,
    )
    sources = [
        Source(
            document_id=str(doc.metadata.get("document_id", "unknown")),
            ticker=str(doc.metadata.get("ticker", "")),
            filing_type=str(doc.metadata.get("filing_type", "")),
            period=str(doc.metadata.get("period", "")),
            section=str(doc.metadata.get("section", "")),
            excerpt=doc.page_content,
        )
        for doc in docs
    ]
    return AskResponse(answer=result["answer"], sources=sources)
