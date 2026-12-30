"""Test one prompt version on all test questions and save the answers.

How to run:
    uv run eval/evaluate.py --prompt v5
    uv run eval/evaluate.py --prompt v5 --chunks 5
    uv run eval/evaluate.py --prompt v5 --reranker gte
    uv run eval/evaluate.py --prompt v5 --chunks 5 --unique
    uv run eval/evaluate.py --prompt v5 --search hybrid
    uv run eval/evaluate.py --retrieval-only --search hybrid
"""

import argparse
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from ask_repo.answer import build_prompt, generate, list_prompts
from ask_repo.config import (
    CHAT_MODEL,
    COMMON_WORDS,
    DATA,
    DEFAULT_SEARCH,
    EMBED_MODEL,
    HYBRID_CANDIDATES,
    MAX_REPEATED,
    PROMPTS,
    RERANK_CANDIDATES,
    RERANK_TOP_K,
    RERANKERS,
    RRF_K,
    SEARCHES,
    TOP_K,
    UNIQUE_CANDIDATES,
)
from ask_repo.log import logger, setup_logging
from ask_repo.repo import RepoError, Source, find_source, get_db
from ask_repo.search import Chunk, retrieve

EVAL = Path(__file__).resolve().parent
QUESTIONS = EVAL / "questions.json"
RESULTS = EVAL / "results"
CACHE = DATA / "cache"

# Everything that changes what hybrid search finds, so it is part of the retrieval id and the results file
HYBRID_SETTINGS = {"candidates": HYBRID_CANDIDATES, "rrf_k": RRF_K, "common_words": " ".join(sorted(COMMON_WORDS))}

# The test questions depend on the line numbers of this exact code
TEST_REPO = "scikit-learn/scikit-learn"
TEST_FOLDER = "sklearn/tree"
TEST_COMMIT = "f8b5af7c3b8b4187b2f27417239a2cfda7e332d9"
INDEX_COMMAND = f"uv run -m ask_repo.index https://github.com/{TEST_REPO} --folder {TEST_FOLDER} --commit {TEST_COMMIT}"

# Finds "line 592", "lines 592-593", "lines 265, 267 and 268", "L592-L593" and "_classes.py:592"
NUMBER = r"L?\d+"
SEPARATOR = r"\s*(?:-|–|—|,\s*and|,|&|and|to|through)\s*(?:lines?\s+)?"
CITATION = re.compile(rf"(?:\b[Ll]ines?\s+|\.py:|\b(?=L\d))({NUMBER}(?:{SEPARATOR}{NUMBER})*)")
RANGE = re.compile(r"L?(\d+)(?:\s*(?:-|–|—|to|through)\s*(?:lines?\s+)?L?(\d+))?")
# Finds quoted code that still has its line number, such as "592: if self.ccp_alpha == 0.0:"
QUOTED_LINE = re.compile(r"^\s*(\d+): ", re.MULTILINE)
# Finds a line range above copied code, such as "657-672" or "1955-1960 File: sklearn/tree/_classes.py"
RANGE_ABOVE_CODE = re.compile(r"^\s*(\d+)[-–](\d+)(?=\s*$|\s+File:)", re.MULTILINE)


def find_test_source() -> Source:
    """Find the index of the code that the test questions are about.

    Returns:
        The indexed code.

    Raises:
        SystemExit: If it is not indexed, or indexed at another commit.
    """
    try:
        source = find_source(TEST_REPO, TEST_FOLDER)
    except RepoError:
        source = None
    if source is None or source.commit != TEST_COMMIT:
        logger.error("The test set needs %s at commit %s. Run:\n%s", TEST_FOLDER, TEST_COMMIT, INDEX_COMMAND)
        raise SystemExit(1)
    return source


def name_options(search: str, reranker: str | None, unique: bool) -> str:
    """Create the part of a file name that shows which search options were used.

    Args:
        search: The first search, "embeddings" or "hybrid".
        reranker: The reranker to use, or None.
        unique: Whether to skip chunks that mostly repeat a better match.

    Returns:
        For example "_hybrid_gte", or an empty text without any options.
    """
    return (
        ("_hybrid" if search == "hybrid" else "") + (f"_{reranker}" if reranker else "") + ("_unique" if unique else "")
    )


def create_retrieval_id(
    collection_name: str,
    questions: list[dict[str, Any]],
    chunk_count: int,
    reranker: str | None = None,
    unique: bool = False,
    search: str = DEFAULT_SEARCH,
) -> str:
    """Create a code that changes when the index, the questions or the search settings change.

    Args:
        collection_name: The Chroma collection of the test set.
        questions: The test questions.
        chunk_count: How many chunks to retrieve per question.
        reranker: The reranker to use, or None.
        unique: Whether to skip chunks that mostly repeat a better match.
        search: The first search, "embeddings" or "hybrid".

    Returns:
        A code of 12 characters.

    Raises:
        chromadb.errors.NotFoundError: If the index does not exist yet.
    """
    index = get_db().get_collection(collection_name).get(include=["documents", "embeddings"])
    content = [questions, EMBED_MODEL, chunk_count, index["ids"], index["documents"], index["embeddings"].tolist()]
    # Without these options, the code stays the same as in older results
    if reranker:
        content += [RERANKERS[reranker], RERANK_CANDIDATES]
    if unique:
        content += [UNIQUE_CANDIDATES, MAX_REPEATED]
    if search == "hybrid":
        content += [HYBRID_SETTINGS]
    return hashlib.sha256(json.dumps(content).encode("utf-8")).hexdigest()[:12]


def get_chunks_per_question(
    collection_name: str,
    questions: list[dict[str, Any]],
    chunk_count: int,
    reranker: str | None = None,
    unique: bool = False,
    search: str = DEFAULT_SEARCH,
) -> tuple[str, dict[str, list[Chunk]]]:
    """Get the chunks from the cache if possible, so every prompt version gets identical code.

    Args:
        collection_name: The Chroma collection of the test set.
        questions: The test questions.
        chunk_count: How many chunks to retrieve per question.
        reranker: The reranker to use, or None.
        unique: Whether to skip chunks that mostly repeat a better match.
        search: The first search, "embeddings" or "hybrid".

    Returns:
        The retrieval id, and the chunks for each question id.

    Raises:
        chromadb.errors.NotFoundError: If the index does not exist yet.
        ollama.ResponseError: If the model is not installed.
        ConnectionError: If Ollama is not running.
    """
    current = create_retrieval_id(collection_name, questions, chunk_count, reranker, unique, search)
    file = CACHE / f"retrieval_{chunk_count}{name_options(search, reranker, unique)}.json"
    if file.exists():
        cache = json.loads(file.read_text(encoding="utf-8"))
        if cache["retrieval_id"] == current:
            logger.info("Using cached retrieval %s", current)
            # The cache stores every chunk as [text, metadata], like Chroma does
            chunks = {id: [Chunk.from_index(text, m) for text, m in saved] for id, saved in cache["chunks"].items()}
            return current, chunks

    logger.info("Index or questions are new or changed: retrieving again (%s)", current)
    chunks = {
        q["id"]: retrieve(q["question"], collection_name, reranker, chunk_count, unique, search) for q in questions
    }
    saved = {id: [[c.text, c.metadata] for c in found] for id, found in chunks.items()}
    CACHE.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps({"retrieval_id": current, "chunks": saved}, indent=2), encoding="utf-8")
    return current, chunks


def found_expected_lines(expected: list[dict[str, Any]], chunks: list[Chunk]) -> bool:
    """Check whether at least one chunk overlaps at least one expected line range.

    Args:
        expected: The expected line ranges, each with a file, start and end.
        chunks: The retrieved chunks.

    Returns:
        True if there is any overlap.

    Raises:
        None.
    """
    return any(c.path == e["file"] and c.start <= e["end"] and c.end >= e["start"] for e in expected for c in chunks)


def calculate_recall(expected: list[dict[str, Any]], chunks: list[Chunk]) -> float:
    """Calculate which part of the expected lines was retrieved.

    Args:
        expected: The expected line ranges, each with a file, start and end.
        chunks: The retrieved chunks.

    Returns:
        A number from 0.0 (nothing found) to 1.0 (everything found).

    Raises:
        ZeroDivisionError: If there are no expected lines, as for unanswerable questions.
    """
    wanted = {(e["file"], n) for e in expected for n in range(e["start"], e["end"] + 1)}
    retrieved = {(c.path, n) for c in chunks for n in c.lines}
    return round(len(wanted & retrieved) / len(wanted), 2)


def show_recall(questions: list[dict[str, Any]], chunks_per_question: dict[str, list[Chunk]], chunk_count: int) -> None:
    """Show which part of the expected lines was retrieved, for every answerable question and on average.

    Args:
        questions: The test questions.
        chunks_per_question: The retrieved chunks for each question id.
        chunk_count: How many chunks were retrieved per question.
    """
    logger.info("\nRETRIEVAL (same for every prompt version)")
    hits, recalls = [], []
    for q in questions:
        if not q["expected"]:
            continue
        chunks = chunks_per_question[q["id"]]
        hits.append(found_expected_lines(q["expected"], chunks))
        recalls.append(calculate_recall(q["expected"], chunks))
        logger.info("- %s: %s, recall %.2f", q["id"], "hit" if hits[-1] else "miss", recalls[-1])
    logger.info("Expected lines found: %d of %d", sum(hits), len(hits))
    logger.info("Average recall@%d: %.2f", chunk_count, sum(recalls) / len(recalls))


def find_cited_lines(answer: str) -> list[tuple[int, int]]:
    """Find every line number and line range that the answer refers to.

    Args:
        answer: The answer of the model.

    Returns:
        The citations as (first line, last line), sorted and without duplicates.

    Raises:
        None.
    """
    answer = re.sub(r"[*`]", "", answer)  # so that "lines **592**" is found too
    found = {(int(n), int(n)) for n in QUOTED_LINE.findall(answer)}
    found |= {(int(first), int(last)) for first, last in RANGE_ABOVE_CODE.findall(answer)}
    for citation in CITATION.findall(answer):
        found |= {(int(first), int(last or first)) for first, last in RANGE.findall(citation)}
    return sorted(found)


def was_retrieved(citation: tuple[int, int], chunks: list[Chunk]) -> bool:
    """Check whether all cited lines were in the retrieved code. The file name is not checked.

    Args:
        citation: The cited (first line, last line).
        chunks: The retrieved chunks.

    Returns:
        True if the model received every cited line.

    Raises:
        None.
    """
    first, last = citation
    retrieved = {n for c in chunks for n in c.lines}
    return first <= last and all(n in retrieved for n in range(first, last + 1))


def main() -> None:
    """Answer all questions with one prompt version, then save and summarize the results.

    Args:
        None.

    Returns:
        None.

    Raises:
        SystemExit: If the command line arguments are invalid.
        FileNotFoundError: If tests/questions.json does not exist.
        chromadb.errors.NotFoundError: If the index does not exist yet.
        ollama.ResponseError: If the model is not installed.
        ConnectionError: If Ollama is not running.
    """
    setup_logging()
    parser = argparse.ArgumentParser(description="Test one prompt version on all questions.")
    parser.add_argument("--prompt", choices=list_prompts(), help="required, except with --retrieval-only")
    parser.add_argument(
        "--retrieval-only", action="store_true", help="only show the recall, without asking the chat model"
    )
    parser.add_argument(
        "--chunks", type=int, help=f"chunks per question (default: {TOP_K}, or {RERANK_TOP_K} with a reranker)"
    )
    parser.add_argument(
        "--search",
        choices=SEARCHES,
        default=DEFAULT_SEARCH,
        help="hybrid also looks for the same words (default: %(default)s)",
    )
    parser.add_argument("--reranker", choices=RERANKERS, help="sort the found chunks again with this model")
    parser.add_argument("--unique", action="store_true", help="skip chunks that mostly repeat a better match")
    args = parser.parse_args()
    if not args.prompt and not args.retrieval_only:
        parser.error("--prompt is required, except with --retrieval-only")
    version = args.prompt
    chunk_count = args.chunks or (RERANK_TOP_K if args.reranker else TOP_K)

    source = find_test_source()
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    retrieval_id, chunks_per_question = get_chunks_per_question(
        source.collection, questions, chunk_count, args.reranker, args.unique, args.search
    )
    if args.retrieval_only:
        show_recall(questions, chunks_per_question, chunk_count)
        return

    answers = []
    for number, q in enumerate(questions, start=1):
        logger.info("[%d/%d] %s", number, len(questions), q["question"])
        chunks = chunks_per_question[q["id"]]
        answer = generate(build_prompt(version, q["question"], chunks))
        logger.debug("Answer:\n%s", answer)
        citations = find_cited_lines(answer)
        answers.append(
            {
                "id": q["id"],
                "type": q["type"],
                "question": q["question"],
                "answer": answer,
                "retrieval_hit": found_expected_lines(q["expected"], chunks) if q["expected"] else None,
                "retrieval_recall": calculate_recall(q["expected"], chunks) if q["expected"] else None,
                "retrieved": [c.location for c in chunks],
                "cited_lines": citations,
                "cited_lines_not_retrieved": [c for c in citations if not was_retrieved(c, chunks)],
                "correct": None,  # score by hand: true or false
                "refused": None,  # score by hand: true or false
                "supported": None,  # score by hand: true or false
                "citations_correct": None,  # score by hand: true or false, None if no lines are cited
            }
        )

    now = datetime.now()
    RESULTS.mkdir(exist_ok=True)
    # The time in the name prevents a new run from overwriting scores filled in by hand
    options = name_options(args.search, args.reranker, args.unique)
    file = RESULTS / f"{version}_{chunk_count}-chunks{options}_{now:%Y-%m-%d_%H%M%S}.json"
    file.write_text(
        json.dumps(
            {
                "prompt_version": version,
                "prompt_text": (PROMPTS / f"{version}.txt").read_text(encoding="utf-8"),
                "chat_model": CHAT_MODEL,
                "reranker": args.reranker,
                "unique": args.unique,
                **({"hybrid": HYBRID_SETTINGS} if args.search == "hybrid" else {}),
                "retrieval_id": retrieval_id,
                "date": now.isoformat(timespec="seconds"),
                "answers": answers,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    cited = [a for a in answers if a["cited_lines"]]
    show_recall(questions, chunks_per_question, chunk_count)

    logger.info("\nCITATIONS (prompt %s)", version)
    for a in cited:
        logger.info("- %s: cited %s, not retrieved %s", a["id"], a["cited_lines"], a["cited_lines_not_retrieved"])
    logger.info("Answers that cite lines: %d of %d", len(cited), len(answers))
    logger.info(
        "Of those, all cited lines retrieved: %d of %d",
        sum(not a["cited_lines_not_retrieved"] for a in cited),
        len(cited),
    )
    logger.info("\nSaved to %s. Fill in the empty scores there by hand, then run eval/scores.py.", file)


if __name__ == "__main__":
    main()
