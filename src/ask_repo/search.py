"""Find the indexed code that best matches a question, optionally sorted again by a reranker.

How to use (this file is not run by itself):
    from ask_repo.search import retrieve
"""

import re
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
import ollama
from huggingface_hub import hf_hub_download
from onnxruntime import InferenceSession
from tokenizers import CompiledTokenizer, Tokenizer, Truncation

from ask_repo.config import (
    EMBED_MODEL,
    MAX_REPEATED,
    RERANK_CANDIDATES,
    RERANK_TOP_K,
    RERANKERS,
    TOP_K,
    UNIQUE_CANDIDATES,
)
from ask_repo.log import logger
from ask_repo.repo import get_db

# The full model: the compressed version of gte is faster, but chose worse chunks for the test set
MODEL_FILE = "onnx/model.onnx"
LINE_NUMBER = re.compile(r"^\d+: ", re.MULTILINE)
MIN_LINE_LENGTH = 20  # shorter lines, such as "return self", are often the same by chance


@dataclass(frozen=True)
class Chunk:
    """A piece of indexed code.

    Attributes:
        text: The code as stored in the index, with a line number in front of every line.
        path: The file, relative to the repo.
        name: The function, class or method, such as "BaseDecisionTree.fit".
        start: The first line.
        end: The last line.
    """

    text: str
    path: str
    name: str
    start: int
    end: int

    @classmethod
    def from_index(cls, text: str, metadata: dict[str, Any]) -> "Chunk":
        """Create a chunk from a document and its metadata, as stored in Chroma or the evaluation cache.

        Args:
            text: The stored document.
            metadata: The stored metadata, with path, name, start and end.

        Returns:
            The chunk.
        """
        return cls(text, metadata["path"], metadata["name"], metadata["start"], metadata["end"])

    @property
    def metadata(self) -> dict[str, Any]:
        """The metadata as stored in Chroma."""
        return {"path": self.path, "name": self.name, "start": self.start, "end": self.end}

    @property
    def location(self) -> str:
        """The file and lines, such as "sklearn/tree/_classes.py:588-616"."""
        return f"{self.path}:{self.start}-{self.end}"

    @property
    def lines(self) -> range:
        """The line numbers of the chunk."""
        return range(self.start, self.end + 1)


@lru_cache  # load each model only once, because that takes a few seconds
def load_reranker(name: str) -> tuple[CompiledTokenizer, InferenceSession]:
    """Load a reranker, and download it from Hugging Face the first time.

    Args:
        name: The name of the reranker in config.py, such as "gte".

    Returns:
        The tokenizer, which turns text into numbers, and the model.

    Raises:
        ConnectionError: If the model cannot be downloaded.
    """
    settings = RERANKERS[name]
    logger.debug("Loading reranker %s", settings["model"])
    try:
        tokenizer_file, model_file = (
            hf_hub_download(settings["model"], file, revision=settings["revision"])
            for file in ("tokenizer.json", MODEL_FILE)
        )
    except Exception as error:  # Hugging Face has many different errors for a failed download
        raise ConnectionError(f"Could not download the reranker {settings['model']}: {error}") from error
    return Tokenizer.from_file(tokenizer_file).compile(), InferenceSession(
        model_file, providers=["CPUExecutionProvider"]
    )


def score_texts(name: str, question: str, texts: list[str]) -> list[float]:
    """Score how well each text answers the question, with a small model that reads both together.

    Args:
        name: The name of the reranker in config.py, such as "gte".
        question: The question.
        texts: The texts to score.

    Returns:
        One score per text, in the same order. Higher is better. Scores of different rerankers cannot be compared.

    Raises:
        ConnectionError: If the model cannot be downloaded.
    """
    tokenizer, model = load_reranker(name)
    # If it does not fit, only cut off the text and never the question
    truncation = Truncation(RERANKERS[name]["max_tokens"], strategy="only_second")
    scores = []
    for text in texts:
        tokens = tokenizer.encode((question, text), padding=None, truncation=truncation)
        values = {
            "input_ids": tokens.ids,
            "attention_mask": tokens.attention_mask,
            "token_type_ids": tokens.type_ids,  # which part is the question; not every model uses this
        }
        inputs = {i.name: np.array([values[i.name]], dtype=np.int64) for i in model.get_inputs()}
        scores.append(float(model.run(None, inputs)[0][0][0]))
    return scores


def rerank(name: str, question: str, chunks: list[Chunk]) -> list[Chunk]:
    """Sort chunks again with a model that reads the question and the code together.

    Args:
        name: The name of the reranker in config.py, such as "gte".
        question: The question to search for.
        chunks: The chunks that the first search found.

    Returns:
        The same chunks, best match first.

    Raises:
        ConnectionError: If the reranker cannot be downloaded.
    """
    start = time.perf_counter()
    # The same text as the embedding model gets in index.py: with the path and name, but without line numbers
    texts = [f"{c.path} {c.name}\n" + LINE_NUMBER.sub("", c.text) for c in chunks]
    scores = score_texts(name, question, texts)
    ranking = sorted(zip(scores, chunks), key=lambda pair: pair[0], reverse=True)
    logger.debug("Reranked %d chunks with %s in %.1f seconds", len(chunks), name, time.perf_counter() - start)
    for score, chunk in ranking:
        logger.debug("Score %.3f: %s", score, chunk.location)
    return [chunk for _, chunk in ranking]


def skip_repeats(chunks: list[Chunk]) -> list[Chunk]:
    """Skip chunks that mostly repeat better matches, such as documentation that several classes share.

    Args:
        chunks: The chunks, best match first.

    Returns:
        The chunks that add something new, in the same order.
    """
    kept = []
    seen: set[str] = set()
    for chunk in chunks:
        lines = {line.strip() for line in LINE_NUMBER.sub("", chunk.text).split("\n")}
        lines = {line for line in lines if len(line) > MIN_LINE_LENGTH}
        if lines and len(lines & seen) / len(lines) >= MAX_REPEATED:
            logger.debug("Skipped %s: %d of %d lines are repeated", chunk.location, len(lines & seen), len(lines))
            continue
        kept.append(chunk)
        seen |= lines
    return kept


def retrieve(
    question: str,
    collection_name: str,
    reranker: str | None = None,
    chunk_count: int | None = None,
    unique: bool = False,
) -> list[Chunk]:
    """Find the chunks that best match the question.

    Args:
        question: The question to search for.
        collection_name: The Chroma collection to search in.
        reranker: The reranker that makes the final choice, or None to only use the first search.
        chunk_count: How many chunks to return, or None for the default in config.py.
        unique: Whether to skip chunks that mostly repeat a better match.

    Returns:
        The chunks, best match first.

    Raises:
        chromadb.errors.NotFoundError: If the index does not exist yet.
        ollama.ResponseError: If the model is not installed.
        ConnectionError: If Ollama is not running or the reranker cannot be downloaded.
    """
    if chunk_count is None:
        chunk_count = RERANK_TOP_K if reranker else TOP_K
    candidate_count = max(RERANK_CANDIDATES, chunk_count) if reranker else chunk_count
    search_count = max(UNIQUE_CANDIDATES, candidate_count) if unique else candidate_count
    logger.debug("Searching the %d best chunks with %s", search_count, EMBED_MODEL)
    vector = ollama.embed(model=EMBED_MODEL, input=question)["embeddings"][0]
    collection = get_db().get_collection(collection_name)
    result = collection.query(query_embeddings=[vector], n_results=search_count)
    for chunk_id, distance in zip(result["ids"][0], result["distances"][0]):
        logger.debug("Found %s (distance %.3f)", chunk_id, distance)
    chunks = [Chunk.from_index(text, m) for text, m in zip(result["documents"][0], result["metadatas"][0])]
    if unique:
        chunks = skip_repeats(chunks)[:candidate_count]
    return rerank(reranker, question, chunks)[:chunk_count] if reranker else chunks
