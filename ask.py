"""Answer a question about the code of a repo, with links to the source.

How to run:
    uv run ask.py "your question"
    uv run ask.py --repo owner/repo "your question"
"""

import argparse
from collections.abc import Iterator
from typing import Any
from urllib.parse import quote

import chromadb
import ollama

from config import (
    CHAT_MODEL,
    COLLECTION,
    CONTEXT_SIZE,
    DATABASE,
    DEFAULT_PROMPT,
    EMBED_MODEL,
    PROMPTS,
    TEMPERATURE,
    TOP_K,
)
from logger import logger
from repo import SCIKIT_LEARN, RepoError, Source, find_source

# The text of a chunk, and its metadata: path, name, start and end
Chunk = tuple[str, dict[str, Any]]


def retrieve(question: str, chunk_count: int = TOP_K, collection_name: str = COLLECTION) -> list[Chunk]:
    """Find the chunks that best match the question.

    Args:
        question: The question to search for.
        chunk_count: How many chunks to return.
        collection_name: The Chroma collection to search in.

    Returns:
        The chunks as (text, metadata), best match first.

    Raises:
        chromadb.errors.NotFoundError: If the index does not exist yet.
        ollama.ResponseError: If the model is not installed.
        ConnectionError: If Ollama is not running.
    """
    logger.debug("Searching the %d best chunks with %s", chunk_count, EMBED_MODEL)
    vector = ollama.embed(model=EMBED_MODEL, input=question)["embeddings"][0]
    collection = chromadb.PersistentClient(path=DATABASE).get_collection(collection_name)
    result = collection.query(query_embeddings=[vector], n_results=chunk_count)
    for chunk_id, distance in zip(result["ids"][0], result["distances"][0]):
        logger.debug("Found %s (distance %.3f)", chunk_id, distance)
    return list(zip(result["documents"][0], result["metadatas"][0]))


def build_prompt(version: str, question: str, chunks: list[Chunk]) -> str:
    """Fill in the template prompts/<version>.txt.

    Args:
        version: The prompt version, such as "v5".
        question: The question to answer.
        chunks: The retrieved code to answer it with.

    Returns:
        The complete prompt for the chat model.

    Raises:
        FileNotFoundError: If the prompt version does not exist.
    """
    code = "\n\n".join(f"File: {m['path']} ({m['name']})\n{text}" for text, m in chunks)
    template = (PROMPTS / f"{version}.txt").read_text(encoding="utf-8")
    return template.replace("{question}", question).replace("{code}", code)


def stream_answer(prompt: str) -> Iterator[str]:
    """Let the chat model answer, piece by piece.

    Args:
        prompt: The complete prompt.

    Yields:
        The next piece of the answer.

    Raises:
        ollama.ResponseError: If the model is not installed.
        ConnectionError: If Ollama is not running.
    """
    logger.debug("Prompt sent to %s:\n%s", CHAT_MODEL, prompt)
    parts = ollama.chat(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        think=False,
        options={"temperature": TEMPERATURE, "num_ctx": CONTEXT_SIZE},
        stream=True,
    )
    for part in parts:
        yield part["message"]["content"]
        if part["done"]:
            logger.debug("Tokens: %s in, %s out", part["prompt_eval_count"], part["eval_count"])


def generate(prompt: str) -> str:
    """Let the chat model answer, and wait for the complete answer.

    Args:
        prompt: The complete prompt.

    Returns:
        The answer of the model.

    Raises:
        ollama.ResponseError: If the model is not installed.
        ConnectionError: If Ollama is not running.
    """
    return "".join(stream_answer(prompt))


def show_sources(chunks: list[Chunk], source: Source = SCIKIT_LEARN) -> None:
    """Show a link to the source lines of every chunk.

    Args:
        chunks: The retrieved chunks.
        source: The indexed code that the chunks come from.

    Returns:
        None.

    Raises:
        None.
    """
    logger.info("\nRETRIEVED CODE")
    for _, m in chunks:
        logger.info(
            "- %s: https://github.com/%s/%s/blob/%s/%s#L%d-L%d",
            m["name"],
            source.owner,
            source.repo,
            source.commit,
            quote(m["path"]),
            m["start"],
            m["end"],
        )


def main() -> None:
    """Read the command line, find code and show the answer.

    Args:
        None.

    Returns:
        None.

    Raises:
        SystemExit: If the command line arguments are invalid or the repo is not indexed yet.
        chromadb.errors.NotFoundError: If the index does not exist yet.
        ollama.ResponseError: If the model is not installed.
        ConnectionError: If Ollama is not running.
    """
    versions = sorted(p.stem for p in PROMPTS.glob("*.txt"))
    parser = argparse.ArgumentParser(description="Ask a question about the code of a repo.")
    parser.add_argument(
        "--prompt", choices=versions, default=DEFAULT_PROMPT, help="prompt version (default: %(default)s)"
    )
    parser.add_argument("--repo", help="an indexed repo as owner/repo (default: the scikit-learn code of the test set)")
    parser.add_argument("--folder", help="the indexed folder, if there are several")
    parser.add_argument("question", nargs="+")
    args = parser.parse_args()
    question = " ".join(args.question)
    try:
        source = find_source(args.repo, args.folder)
    except RepoError as error:
        logger.error("%s", error)
        raise SystemExit(1) from None

    logger.info("QUESTION (prompt %s)\n%s", args.prompt, question)
    chunks = retrieve(question, collection_name=source.collection)
    show_sources(chunks, source)

    answer = generate(build_prompt(args.prompt, question, chunks))
    logger.info("\nANSWER\n%s", answer)


if __name__ == "__main__":
    main()
