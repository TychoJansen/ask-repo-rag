"""Chat with the bot in the terminal. Every question is answered on its own.

How to run:
    uv run chat.py
    uv run chat.py --repo owner/repo
"""

import argparse

import ollama

from ask import build_prompt, retrieve, show_sources, stream_answer
from config import DEFAULT_PROMPT, PROMPTS
from logger import logger
from repo import RepoError, Source, find_source


def answer_question(version: str, question: str, source: Source) -> None:
    """Find code for one question and show the answer while it is being written.

    Args:
        version: The prompt version, such as "v5".
        question: The question to answer.
        source: The indexed code that the question is about.

    Returns:
        None.

    Raises:
        chromadb.errors.NotFoundError: If the index does not exist yet.
        ollama.ResponseError: If a model is not installed.
        ConnectionError: If Ollama is not running.
    """
    logger.debug("Chat question (prompt %s, %s/%s): %s", version, source.owner, source.repo, question)
    chunks = retrieve(question, collection_name=source.collection)
    show_sources(chunks, source)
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
        SystemExit: If the command line arguments are invalid or the repo is not indexed yet.
        chromadb.errors.NotFoundError: If the index does not exist yet.
    """
    versions = sorted(p.stem for p in PROMPTS.glob("*.txt"))
    parser = argparse.ArgumentParser(description="Chat about the code of a repo.")
    parser.add_argument(
        "--prompt", choices=versions, default=DEFAULT_PROMPT, help="prompt version (default: %(default)s)"
    )
    parser.add_argument("--repo", help="an indexed repo as owner/repo (default: the scikit-learn code of the test set)")
    parser.add_argument("--folder", help="the indexed folder, if there are several")
    args = parser.parse_args()
    try:
        source = find_source(args.repo, args.folder)
    except RepoError as error:
        logger.error("%s", error)
        raise SystemExit(1) from None

    logger.info("Ask a question about %s/%s (folder: %s). Type exit to stop.", source.owner, source.repo, source.folder)
    try:
        while True:
            question = input("\nYou: ").strip()
            if question.lower() in ("exit", "quit"):
                break
            if not question:
                continue
            try:
                answer_question(args.prompt, question, source)
            except (ollama.ResponseError, ConnectionError) as error:
                logger.error("Could not answer: %s", error)
    except (EOFError, KeyboardInterrupt):  # Ctrl+Z or Ctrl+C
        pass
    logger.info("\nBye!")


if __name__ == "__main__":
    main()
