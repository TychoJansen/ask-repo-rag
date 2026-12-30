"""Chat with the bot in the terminal. Every question is answered on its own.

How to run:
    uv run -m ask_repo.chat
    uv run -m ask_repo.chat --repo owner/repo
    uv run -m ask_repo.chat --reranker gte
    uv run -m ask_repo.chat --search hybrid
"""

import argparse

import ollama

from ask_repo.answer import build_prompt, stream_answer
from ask_repo.ask import add_options, show_sources, source_or_exit
from ask_repo.log import logger, setup_logging
from ask_repo.repo import Source
from ask_repo.search import retrieve


def answer_question(version: str, question: str, source: Source, reranker: str | None, search: str) -> None:
    """Find code for one question and show the answer while it is being written.

    Args:
        version: The prompt version, such as "v5".
        question: The question to answer.
        source: The indexed code that the question is about.
        reranker: The reranker to use, or None.
        search: The first search, "embeddings" or "hybrid".

    Raises:
        ollama.ResponseError: If a model is not installed.
        ConnectionError: If Ollama is not running.
    """
    logger.debug("Chat question (prompt %s, %s/%s): %s", version, source.owner, source.repo, question)
    chunks = retrieve(question, source.collection, reranker, search=search)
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

    Raises:
        SystemExit: If the command line arguments are invalid or the repo is not indexed yet.
    """
    setup_logging()
    parser = argparse.ArgumentParser(description="Chat about the code of a repo.")
    add_options(parser)
    args = parser.parse_args()
    source = source_or_exit(args)

    logger.info("Ask a question about %s/%s (folder: %s). Type exit to stop.", source.owner, source.repo, source.folder)
    try:
        while True:
            question = input("\nYou: ").strip()
            if question.lower() in ("exit", "quit"):
                break
            if not question:
                continue
            try:
                answer_question(args.prompt, question, source, args.reranker, args.search)
            except (ollama.ResponseError, ConnectionError) as error:
                logger.error("Could not answer: %s", error)
    except (EOFError, KeyboardInterrupt):  # Ctrl+Z or Ctrl+C
        pass
    logger.info("\nBye!")


if __name__ == "__main__":
    main()
