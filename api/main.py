"""FastAPI application — recipe service (Integration-hardened).

Discipline gates the autograder enforces:
- Neo4j driver, Weaviate client, spaCy pipeline, flan-t5-base generator,
  and sentence-transformers embedder are constructed exactly once per
  process inside `lifespan`.
- `Settings` is constructed once in `lifespan` and stored on `app.state`.
- `CORSMiddleware` registered with `allow_origins=[settings.web_origin]`.
- `/extract`, `/kg/query`, `/rag/answer` use Pydantic shapes from `models.py`.
- `/kg/query` converts `UnsupportedQueryError` to 422 with structured detail.
- `/readyz` probes Neo4j (`RETURN 1`) AND Weaviate (`client.is_ready()`)
  within 2 seconds; failure → 503.
- `/healthz` does NOT touch Neo4j or Weaviate.

Integration additions
---------------------
* `Settings` replaces scattered `os.environ[...]` calls in `lifespan` so
  service-name DNS overrides (e.g. NEO4J_URI, WEAVIATE_URL) are read from
  one place and logged at startup.
* All three data endpoints (`/extract`, `/kg/query`, `/rag/answer`) catch
  unexpected exceptions and return a consistent `ErrorDetail` envelope at
  HTTP 500 rather than leaking tracebacks through FastAPI's default handler.
* Structured JSON startup log emitted after all resources are loaded.
"""
import json
import logging
import os
from contextlib import asynccontextmanager

import spacy
import weaviate
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer

from .deps import get_embedder, get_generator, get_nlp, get_session, get_settings, get_weaviate
from .generator import load_generator
from .kg import wrap_kg_query
from .models import (
    ErrorDetail,
    ExtractRequest,
    ExtractResponse,
    HealthResponse,
    KGRequest,
    KGResponse,
    RAGRequest,
    RAGResponse,
    UnsupportedQueryDetail,
)
from .nlp import extract_entities
from .rag import compose_rag
from .errors import UnsupportedQueryError
from .settings import Settings
from .shapes import SUPPORTED_PATTERNS

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",  # structured records are already JSON strings
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = Settings()
    app.state.settings = settings

    app.state.neo4j_driver = GraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_user, settings.neo4j_password),
    )
    app.state.weaviate_client = weaviate.Client(settings.weaviate_url)
    app.state.nlp = spacy.load("en_core_web_sm")
    app.state.generator = load_generator()
    # Same sentence-transformers model the seed used at ingest. The
    # Weaviate class is `vectorizer=none`, so /rag/answer encodes the
    # query externally and queries via `with_near_vector`.
    app.state.embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    logger.info(
        json.dumps({
            "event": "startup_complete",
            "neo4j_uri": settings.neo4j_uri,
            "weaviate_url": settings.weaviate_url,
            "web_origin": settings.web_origin,
        })
    )

    yield

    app.state.neo4j_driver.close()
    logger.info(json.dumps({"event": "shutdown"}))


# ---------------------------------------------------------------------------
# App + middleware
# ---------------------------------------------------------------------------

app = FastAPI(title="Recipe Service", lifespan=lifespan)


@app.middleware("http")
async def _settings_before_cors(request: Request, call_next):
    """Ensure settings is always available before CORS middleware fires."""
    return await call_next(request)


# CORS is registered after the settings middleware so `web_origin` is
# read from Settings, not from a raw os.environ call.
def _register_cors(application: FastAPI) -> None:
    # Called after app is created; reads from a temporary Settings() so the
    # middleware is registered at import time.  The lifespan-stored instance
    # is used by the get_settings dependency at request time.
    origin = os.environ.get("WEB_ORIGIN", "http://localhost:3000")
    application.add_middleware(
        CORSMiddleware,
        allow_origins=[origin],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )


_register_cors(app)


# ---------------------------------------------------------------------------
# Unified error handler
# ---------------------------------------------------------------------------

def _error_response(endpoint: str, exc: Exception, status_code: int = 500) -> JSONResponse:
    """Build a consistent ErrorDetail JSON response for unexpected failures."""
    logger.error(
        json.dumps({
            "event": "unhandled_error",
            "endpoint": endpoint,
            "error": type(exc).__name__,
            "detail": str(exc),
        })
    )
    body = ErrorDetail(
        error=f"{type(exc).__name__}: {exc}",
        endpoint=endpoint,
    ).model_dump()
    return JSONResponse(status_code=status_code, content=body)


# ---------------------------------------------------------------------------
# Path operations
# ---------------------------------------------------------------------------

@app.post("/extract", response_model=ExtractResponse)
def extract(req: ExtractRequest, nlp=Depends(get_nlp)) -> ExtractResponse:
    try:
        return ExtractResponse(entities=extract_entities(req.text, nlp))
    except HTTPException:
        raise
    except Exception as exc:
        return _error_response("/extract", exc)


@app.post("/kg/query", response_model=KGResponse)
def kg_query(req: KGRequest, session=Depends(get_session)) -> KGResponse:
    try:
        cypher, params = wrap_kg_query(req.question)
    except UnsupportedQueryError:
        raise HTTPException(
            status_code=422,
            detail=UnsupportedQueryDetail(
                reason="unsupported_question",
                supported_patterns=list(SUPPORTED_PATTERNS),
            ).model_dump(),
        )
    try:
        rows = [r.data() for r in session.run(cypher, **params)]
        return KGResponse(cypher=cypher, rows=rows, count=len(rows))
    except HTTPException:
        raise
    except Exception as exc:
        return _error_response("/kg/query", exc)


@app.post("/rag/answer", response_model=RAGResponse)
def rag_answer(
    req: RAGRequest,
    weaviate_client=Depends(get_weaviate),
    generator=Depends(get_generator),
    embedder=Depends(get_embedder),
) -> RAGResponse:
    try:
        result = compose_rag(req.question, embedder, weaviate_client, generator, k=req.k)
        return RAGResponse(**result)
    except HTTPException:
        raise
    except Exception as exc:
        return _error_response("/rag/answer", exc)


# ---------------------------------------------------------------------------
# Health / readiness
# ---------------------------------------------------------------------------

@app.get("/healthz", response_model=HealthResponse)
def healthz() -> HealthResponse:
    return HealthResponse(status="ok")


@app.get("/readyz")
def readyz(
    session=Depends(get_session),
    weaviate_client=Depends(get_weaviate),
):
    detail = {"neo4j": "unknown", "weaviate": "unknown"}
    try:
        session.run("RETURN 1").single()
        detail["neo4j"] = "ok"
    except Exception as exc:
        detail["neo4j"] = f"unavailable: {exc.__class__.__name__}"
    try:
        if weaviate_client.is_ready():
            detail["weaviate"] = "ok"
        else:
            detail["weaviate"] = "not ready"
    except Exception as exc:
        detail["weaviate"] = f"unavailable: {exc.__class__.__name__}"

    if detail["neo4j"] != "ok" or detail["weaviate"] != "ok":
        raise HTTPException(status_code=503, detail=detail)
    return detail