"""Chat with the bot in the terminal. Every question is answered on its own.

How to run:
    uv run chat.py
"""

import argparse

import ollama

from ask import build_prompt, retrieve, show_sources, stream_answer
from config import DEFAULT_PROMPT, PROMPTS
from logger import logger


def answer_question(version: str, question: str) -> None:
    """Find code for one question and show the answer while it is being written.

    Args:
        version: The prompt version, such as "v3".
        question: The question to answer.

    Returns:
        None.

    Raises:
        chromadb.errors.NotFoundError: If the index does not exist yet.
        ollama.ResponseError: If a model is not installed.
        ConnectionError: If Ollama is not running.
    """
    logger.debug("Chat question (prompt %s): %s", version, question)
    chunks = retrieve(question)
    show_sources(chunks)
    logger.info("\nANSWER (the first words can take a minute)")

    answer = ""
    for piece in stream_answer(build_prompt(version, question, chunks)):
        print(piece, end="", flush=True)  # the logger can only write whole lines
        answer += piece
    print()
    logger.debug("Answer:\n%s", answer)


def main() -> None:
    """Keep asking for questions until the user stops.

    Args:
        None.

    Returns:
        None.

    Raises:
        SystemExit: If the command line arguments are invalid.
        chromadb.errors.NotFoundError: If the index does not exist yet.
    """
    versions = sorted(p.stem for p in PROMPTS.glob("*.txt"))
    parser = argparse.ArgumentParser(description="Chat about scikit-learn's decision tree code.")
    parser.add_argument(
        "--prompt", choices=versions, default=DEFAULT_PROMPT, help="prompt version (default: %(default)s)"
    )
    version = parser.parse_args().prompt

    logger.info("Ask a question about scikit-learn's decision trees. Type exit to stop.")
    try:
        while True:
            question = input("\nYou: ").strip()
            if question.lower() in ("exit", "quit"):
                break
            if not question:
                continue
            try:
                answer_question(version, question)
            except (ollama.ResponseError, ConnectionError) as error:
                logger.error("Could not answer: %s", error)
    except (EOFError, KeyboardInterrupt):  # Ctrl+Z or Ctrl+C
        pass
    logger.info("\nBye!")


if __name__ == "__main__":
    main()
