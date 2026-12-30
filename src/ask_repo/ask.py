"""Answer a question about the code of a repo, with links to the source.

How to run:
    uv run -m ask_repo.ask "your question"
    uv run -m ask_repo.ask --repo owner/repo "your question"
    uv run -m ask_repo.ask --reranker gte "your question"
    uv run -m ask_repo.ask --search hybrid "your question"
"""

import argparse

from ask_repo.answer import build_prompt, generate, list_prompts
from ask_repo.config import DEFAULT_PROMPT, DEFAULT_SEARCH, RERANKERS, SEARCHES
from ask_repo.log import logger, setup_logging
from ask_repo.repo import RepoError, Source, find_source
from ask_repo.search import Chunk, retrieve


def add_options(parser: argparse.ArgumentParser) -> None:
    """Add the options that ask and chat share.

    Args:
        parser: The parser to add them to.
    """
    parser.add_argument(
        "--prompt", choices=list_prompts(), default=DEFAULT_PROMPT, help="prompt version (default: %(default)s)"
    )
    parser.add_argument("--repo", help="an indexed repo as owner/repo (default: DEFAULT_REPO in config.py)")
    parser.add_argument("--folder", help="the indexed folder, if there are several")
    parser.add_argument(
        "--search",
        choices=SEARCHES,
        default=DEFAULT_SEARCH,
        help="hybrid also looks for the same words (default: %(default)s)",
    )
    parser.add_argument("--reranker", choices=RERANKERS, help="sort the found chunks again with this model")


def source_or_exit(args: argparse.Namespace) -> Source:
    """Find the indexed code of --repo and --folder, or stop with a clear message.

    Args:
        args: The parsed command line.

    Returns:
        The indexed code.

    Raises:
        SystemExit: If the repo or folder is not indexed yet.
    """
    try:
        return find_source(args.repo, args.folder)
    except RepoError as error:
        logger.error("%s", error)
        raise SystemExit(1) from None


def show_sources(chunks: list[Chunk], source: Source) -> None:
    """Show a link to the source lines of every chunk.

    Args:
        chunks: The retrieved chunks.
        source: The indexed code that the chunks come from.
    """
    logger.info("\nRETRIEVED CODE")
    for c in chunks:
        logger.info("- %s: %s", c.name, source.link(c.path, c.start, c.end))


def main() -> None:
    """Read the command line, find code and show the answer.

    Raises:
        SystemExit: If the command line arguments are invalid or the repo is not indexed yet.
        ollama.ResponseError: If the model is not installed.
        ConnectionError: If Ollama is not running.
    """
    setup_logging()
    parser = argparse.ArgumentParser(description="Ask a question about the code of a repo.")
    add_options(parser)
    parser.add_argument("question", nargs="+")
    args = parser.parse_args()
    question = " ".join(args.question)
    source = source_or_exit(args)

    logger.info("QUESTION (prompt %s)\n%s", args.prompt, question)
    chunks = retrieve(question, source.collection, args.reranker, search=args.search)
    show_sources(chunks, source)

    answer = generate(build_prompt(args.prompt, question, chunks))
    logger.info("\nANSWER\n%s", answer)


if __name__ == "__main__":
    main()
