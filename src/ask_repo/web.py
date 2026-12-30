"""Local web interface for asking questions about indexed repositories.

How to run:
    uv run uvicorn ask_repo.web:app
"""

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ask_repo.answer import build_prompt, list_prompts, stream_answer
from ask_repo.config import (
    CHAT_MODEL,
    DEFAULT_PROMPT,
    DEFAULT_SEARCH,
    EMBED_MODEL,
    RERANK_CANDIDATES,
    RERANK_TOP_K,
    RERANKERS,
    SEARCHES,
    TOP_K,
)
from ask_repo.log import logger, setup_logging
from ask_repo.repo import RepoError, find_source, list_sources
from ask_repo.search import retrieve


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Start a new log file when the server starts.

    Args:
        app: The web app.

    Yields:
        Nothing; the server runs while this waits.
    """
    setup_logging()
    yield


app = FastAPI(title="Ask Repo", lifespan=lifespan)
STATIC = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=STATIC), name="static")


class Question(BaseModel):
    """Request payload for a repository question.

    Attributes:
        question: The question to ask.
        collection: The index to search.
        prompt: The prompt version to use.
        reranker: The reranker to use, or None.
        search: The first search, "embeddings" or "hybrid".
    """

    question: str = Field(min_length=1, max_length=4000)
    collection: str
    prompt: str = DEFAULT_PROMPT
    reranker: str | None = None
    search: str = DEFAULT_SEARCH


def default_collection() -> str | None:
    """Find the index of the default repo in config.py.

    Returns:
        Its collection name, or None if it is not indexed or has several indexed folders.
    """
    try:
        return find_source().collection
    except RepoError:
        return None


@app.get("/")
def home() -> FileResponse:
    """Serve the web interface.

    Returns:
        The web interface HTML file.
    """
    return FileResponse(STATIC / "index.html")


@app.get("/api/settings")
def settings() -> dict:
    """Return available sources, prompts, searches, rerankers, and model settings.

    Returns:
        The source details, prompt names, searches, rerankers, chunk counts, defaults, and model names.
    """
    return {
        "sources": [
            {
                "collection": source.collection,
                "owner": source.owner,
                "repo": source.repo,
                "folder": source.folder,
                "commit": source.commit,
            }
            for source in list_sources()
        ],
        "prompts": list_prompts(),
        "default_prompt": DEFAULT_PROMPT,
        "default_collection": default_collection(),
        "searches": list(SEARCHES),
        "default_search": DEFAULT_SEARCH,
        "rerankers": list(RERANKERS),
        "top_k": TOP_K,
        "rerank_top_k": RERANK_TOP_K,
        "rerank_candidates": RERANK_CANDIDATES,
        "chat_model": CHAT_MODEL,
        "embed_model": EMBED_MODEL,
    }


def event(kind: str, **data: object) -> str:
    """Serialize a newline-delimited JSON event.

    Args:
        kind: The event type.
        **data: Additional fields to include in the event.

    Returns:
        The event encoded as a JSON string followed by a newline.

    Raises:
        TypeError: If an event value cannot be serialized as JSON.
    """
    return json.dumps({"type": kind, **data}) + "\n"


@app.post("/api/ask")
def ask(request: Question) -> StreamingResponse:
    """Stream an answer and its source references for a question.

    Args:
        request: The question, index, prompt, search, and reranker to use.

    Returns:
        A stream of newline-delimited JSON answer events.

    Raises:
        HTTPException: If the question is blank, its index is unavailable, or its prompt, search, or
            reranker is invalid.
    """
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Please enter a question.")
    source = next((source for source in list_sources() if source.collection == request.collection), None)
    if source is None:
        raise HTTPException(status_code=404, detail="This index is no longer available. Refresh the page.")
    if request.prompt not in list_prompts():
        raise HTTPException(status_code=400, detail="This prompt is not available. Refresh the page.")
    if request.search not in SEARCHES:
        raise HTTPException(status_code=400, detail="This search is not available. Refresh the page.")
    if request.reranker is not None and request.reranker not in RERANKERS:
        raise HTTPException(status_code=400, detail="This reranker is not available. Refresh the page.")

    def answer():
        try:
            chunks = retrieve(question, source.collection, request.reranker, search=request.search)
            references = [
                {
                    "name": c.name,
                    "path": c.path,
                    "start": c.start,
                    "end": c.end,
                    "url": source.link(c.path, c.start, c.end),
                }
                for c in chunks
            ]
            yield event("sources", sources=references)
            for piece in stream_answer(build_prompt(request.prompt, question, chunks)):
                yield event("token", text=piece)
            yield event("done")
        except Exception:
            logger.exception("Could not answer web question")
            yield event("error", message="Could not generate an answer. Check Ollama and data/logs.log for details.")

    return StreamingResponse(answer(), media_type="application/x-ndjson", headers={"Cache-Control": "no-store"})
