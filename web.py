"""Local web interface for asking questions about indexed repositories."""

import json
from pathlib import Path
from urllib.parse import quote

import chromadb
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ask import build_prompt, retrieve, stream_answer
from config import CHAT_MODEL, COLLECTION, DATABASE, DEFAULT_PROMPT, EMBED_MODEL, PROMPTS
from logger import logger
from repo import SCIKIT_LEARN, Source

app = FastAPI(title="Ask Repo")
STATIC = Path(__file__).parent / "web_static"
app.mount("/static", StaticFiles(directory=STATIC), name="static")


class Question(BaseModel):
    """Request payload for a repository question.

    Attributes:
        question: The question to ask.
        collection: The index to search.
        prompt: The prompt version to use.
    """

    question: str = Field(min_length=1, max_length=4000)
    collection: str
    prompt: str = DEFAULT_PROMPT


def indexed_sources() -> list[Source]:
    """Find all repository sources with an available index.

    Returns:
        The indexed sources, sorted by owner, repo, and folder.
    """
    sources = []
    for collection in chromadb.PersistentClient(path=DATABASE).list_collections():
        if collection.name == COLLECTION:
            sources.append(SCIKIT_LEARN)
            continue
        metadata = collection.metadata or {}
        if all(isinstance(metadata.get(key), str) and metadata[key] for key in ("owner", "repo", "folder", "commit")):
            sources.append(
                Source(metadata["owner"], metadata["repo"], metadata["folder"], metadata["commit"], collection.name)
            )
    return sorted(sources, key=lambda source: (source.owner, source.repo, source.folder))


@app.get("/")
def home() -> FileResponse:
    """Serve the web interface.

    Returns:
        The web interface HTML file.
    """
    return FileResponse(STATIC / "index.html")


@app.get("/api/settings")
def settings() -> dict:
    """Return available sources, prompts, and model settings.

    Returns:
        The source details, prompt names, defaults, and model names.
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
            for source in indexed_sources()
        ],
        "prompts": sorted(path.stem for path in PROMPTS.glob("*.txt")),
        "default_prompt": DEFAULT_PROMPT,
        "default_collection": COLLECTION,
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
        request: The question, index, and prompt to use.

    Returns:
        A stream of newline-delimited JSON answer events.

    Raises:
        HTTPException: If the question is blank, its index is unavailable, or its prompt is invalid.
    """
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Please enter a question.")
    source = next((source for source in indexed_sources() if source.collection == request.collection), None)
    if source is None:
        raise HTTPException(status_code=404, detail="This index is no longer available. Refresh the page.")
    if request.prompt not in {path.stem for path in PROMPTS.glob("*.txt")}:
        raise HTTPException(status_code=400, detail="This prompt is not available. Refresh the page.")

    def answer():
        try:
            chunks = retrieve(question, collection_name=source.collection)
            references = [
                {
                    "name": metadata["name"],
                    "path": metadata["path"],
                    "start": metadata["start"],
                    "end": metadata["end"],
                    "url": (
                        f"https://github.com/{quote(source.owner, safe='')}/{quote(source.repo, safe='')}"
                        f"/blob/{quote(source.commit, safe='')}/{quote(metadata['path'])}"
                        f"#L{metadata['start']}-L{metadata['end']}"
                    ),
                }
                for _, metadata in chunks
            ]
            yield event("sources", sources=references)
            for piece in stream_answer(build_prompt(request.prompt, question, chunks)):
                yield event("token", text=piece)
            yield event("done")
        except Exception:
            logger.exception("Could not answer web question")
            yield event("error", message="Could not generate an answer. Check Ollama and logs.log for details.")

    return StreamingResponse(answer(), media_type="application/x-ndjson", headers={"Cache-Control": "no-store"})
