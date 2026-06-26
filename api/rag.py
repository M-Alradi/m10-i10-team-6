"""RAG composer — retrieve → assemble → generate → cite → grounding check.

Grounding contract: when `answer` is not the empty-retrieval sentinel,
`len(citations) > 0` is required. Every cited `chunk_id` corresponds to
a chunk in the top-`k` retrieved from Weaviate.

Generator called with `do_sample=False` for reproducibility.

Integration additions
---------------------
* Per-call generator timeout: `_timed_generate` wraps the HuggingFace
  pipeline call in a `concurrent.futures.ThreadPoolExecutor` with a
  configurable wall-clock deadline (default 30 s).  A timeout causes
  `compose_rag` to return the sentinel answer so the grounding contract
  is never broken.
* Structured JSON logging: every call to `compose_rag` emits one log
  record (Python `logging` at INFO level) with machine-readable fields
  the Infra-Integration lead's log aggregator can parse without regex.
"""
import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PROMPT_TEMPLATE = """\
You are answering a recipe question. Use ONLY the numbered sources below.
Cite each claim with the source number in square brackets, e.g. [1].
If the sources do not contain the answer, say: I cannot answer this from the available sources.

Sources:
{sources}

Question: {question}
Answer:"""

SENTINEL = "I cannot answer this from the available sources"
CITATION_PATTERN = re.compile(r"\[(\d+)\]")

# Wall-clock seconds before the generator call is abandoned and the
# sentinel is returned.  Override by passing `generator_timeout` to
# `compose_rag`.
_DEFAULT_GENERATOR_TIMEOUT: float = 30.0

# Single shared executor — thread reuse avoids per-call spawn overhead.
_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="rag-gen")


# ---------------------------------------------------------------------------
# Core helpers
# ---------------------------------------------------------------------------

def assemble_prompt(question: str, chunks: list[dict]) -> Tuple[str, dict[int, dict]]:
    """Number the retrieved chunks 1..k and substitute into the prompt template.

    Returns (prompt_str, {citation_index: chunk_dict}). Index starts at 1.
    """
    numbered: dict[int, dict] = {}
    lines = []
    for i, chunk in enumerate(chunks, start=1):
        numbered[i] = chunk
        lines.append(f"[{i}] {chunk['text']}")
    sources = "\n".join(lines)
    return PROMPT_TEMPLATE.format(sources=sources, question=question), numbered


def extract_citations(answer: str, numbered: dict[int, dict]) -> list[dict]:
    """Pull [N]-style markers from `answer` and resolve to retrieved chunks.

    Returns one {"chunk_id", "score"} dict per unique resolvable index.
    """
    cited: list[dict] = []
    seen: set[int] = set()
    for match in CITATION_PATTERN.finditer(answer):
        idx = int(match.group(1))
        if idx in numbered and idx not in seen:
            seen.add(idx)
            chunk = numbered[idx]
            cited.append({"chunk_id": chunk["chunk_id"], "score": chunk["score"]})
    return cited


def _timed_generate(
    generator,
    prompt: str,
    timeout: float,
    max_new_tokens: int = 256,
) -> Optional[str]:
    """Call the HuggingFace pipeline with a wall-clock timeout.

    Returns the generated text string, or ``None`` if the call exceeds
    `timeout` seconds.  Uses the module-level ``_EXECUTOR`` so threads
    are reused across requests.
    """
    future = _EXECUTOR.submit(
        generator,
        prompt,
        max_new_tokens=max_new_tokens,
        do_sample=False,
    )
    try:
        result = future.result(timeout=timeout)
        return result[0]["generated_text"]
    except FuturesTimeoutError:
        logger.warning(
            json.dumps({
                "event": "rag_generator_timeout",
                "timeout_s": timeout,
            })
        )
        future.cancel()
        return None
    except Exception as exc:  # pragma: no cover
        logger.error(
            json.dumps({
                "event": "rag_generator_error",
                "error": type(exc).__name__,
                "detail": str(exc),
            })
        )
        return None


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def compose_rag(
    question: str,
    embedder,
    weaviate_client,
    generator,
    k: int = 4,
    generator_timeout: float = _DEFAULT_GENERATOR_TIMEOUT,
) -> dict:
    """Run the four-stage RAG pipeline.

    Encodes the question via the externally-loaded sentence-transformers
    embedder and queries Weaviate with `with_near_vector`. The Weaviate
    class is `vectorizer=none`, so `with_near_text` would fail at
    runtime with `KeyError: 'data'`.

    Returns {"answer": str, "citations": list[dict], "confidence": float}.

    Structured log record emitted at INFO level on every call:
    ``{"event": "rag_call", "question_len": int, "k": int,
       "retrieved": int, "cited": int, "confidence": float,
       "duration_ms": float, "timed_out": bool}``
    """
    t0 = time.perf_counter()
    timed_out = False

    # --- 1. Encode & retrieve -------------------------------------------
    vector = embedder.encode(question).tolist()
    raw_query = (
        weaviate_client.query.get("Chunk", ["chunk_id", "text"])
        .with_near_vector({"vector": vector})
        .with_limit(k)
        .with_additional(["distance"])
        .do()
    )
    retrieved = [
        {
            "chunk_id": c["chunk_id"],
            "text": c["text"],
            "score": 1.0 - c["_additional"]["distance"],
        }
        for c in raw_query["data"]["Get"]["Chunk"]
    ]

    if not retrieved:
        _log_rag(t0, question, k, 0, 0, 0.0, timed_out=False)
        return {"answer": SENTINEL, "citations": [], "confidence": 0.0}

    # --- 2. Build prompt ------------------------------------------------
    prompt, numbered = assemble_prompt(question, retrieved)

    # --- 3. Generate (with timeout) -------------------------------------
    raw = _timed_generate(generator, prompt, timeout=generator_timeout)

    if raw is None:
        timed_out = True
        _log_rag(t0, question, k, len(retrieved), 0, 0.0, timed_out=True)
        return {"answer": SENTINEL, "citations": [], "confidence": 0.0}

    # --- 4. Cite & ground -----------------------------------------------
    citations = extract_citations(raw, numbered)

    if not citations:
        _log_rag(t0, question, k, len(retrieved), 0, 0.0, timed_out=False)
        return {"answer": SENTINEL, "citations": [], "confidence": 0.0}

    confidence = sum(c["score"] for c in citations) / len(citations)
    confidence = max(0.0, min(1.0, confidence))

    _log_rag(t0, question, k, len(retrieved), len(citations), confidence, timed_out=False)
    return {"answer": raw, "citations": citations, "confidence": confidence}


def _log_rag(
    t0: float,
    question: str,
    k: int,
    retrieved: int,
    cited: int,
    confidence: float,
    timed_out: bool,
) -> None:
    duration_ms = (time.perf_counter() - t0) * 1000
    logger.info(
        json.dumps({
            "event": "rag_call",
            "question_len": len(question),
            "k": k,
            "retrieved": retrieved,
            "cited": cited,
            "confidence": round(confidence, 4),
            "duration_ms": round(duration_ms, 2),
            "timed_out": timed_out,
        })
    )