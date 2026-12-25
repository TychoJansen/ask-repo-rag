"""Add up the scores of every results file.

How to run:
    uv run eval/scores.py
"""

import json
from pathlib import Path
from typing import Any

from ask_repo.log import logger, setup_logging

RESULTS = Path(__file__).resolve().parent / "results"


def total(scores: list[bool | None]) -> str:
    """Count how many scores are true.

    Args:
        scores: The scores, with None for a score that still has to be filled in.

    Returns:
        For example "3 of 4", or "not fully scored" if a score is missing.

    Raises:
        None.
    """
    if None in scores:
        return "not fully scored"
    return f"{sum(scores)} of {len(scores)}"


def has_correct_citations(answer: dict[str, Any]) -> bool | None:
    """Check whether an answer has citations and all of them are correct.

    Args:
        answer: One answer from a results file.

    Returns:
        True or False, or None if the citations still have to be scored.

    Raises:
        None.
    """
    if not answer["cited_lines"]:
        return False  # an answer without citations does not show where it comes from
    return answer.get("citations_correct")


setup_logging()
for file in sorted(RESULTS.glob("*.json")):
    result = json.loads(file.read_text(encoding="utf-8"))
    answers = result["answers"]
    answerable = [a for a in answers if a["type"] != "unanswerable"]
    unanswerable = [a for a in answers if a["type"] == "unanswerable"]

    logger.info("\n%s (%d chunks, retrieval id %s)", file.name, len(answers[0]["retrieved"]), result["retrieval_id"])
    logger.info("- Correct:                         %s", total([a["correct"] for a in answerable]))
    logger.info("- Answerable, correct citations:   %s", total([has_correct_citations(a) for a in answerable]))
    logger.info("- Unanswerable, refused:           %s", total([a["refused"] for a in unanswerable]))
    logger.info("- Supported by the retrieved code: %s", total([a.get("supported") for a in answers]))
