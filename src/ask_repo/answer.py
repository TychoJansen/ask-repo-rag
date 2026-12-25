"""Fill in a prompt template and let the chat model answer.

How to use (this file is not run by itself):
    from ask_repo.answer import build_prompt, stream_answer
"""

from collections.abc import Iterator

import ollama

from ask_repo.config import CHAT_MODEL, CONTEXT_SIZE, PROMPTS, TEMPERATURE
from ask_repo.logger import logger
from ask_repo.search import Chunk


def list_prompts() -> list[str]:
    """Find every prompt version in the prompts folder.

    Returns:
        The versions, such as ["v1", "v2"], sorted by name.
    """
    return sorted(p.stem for p in PROMPTS.glob("*.txt"))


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
    code = "\n\n".join(f"File: {c.path} ({c.name})\n{c.text}" for c in chunks)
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
