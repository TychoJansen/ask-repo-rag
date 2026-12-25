"""Log short messages to the terminal and the whole process to logs.log.

How to use (this file is not run by itself):
    from ask_repo.logger import logger
"""

import logging
import sys
from types import TracebackType

from ask_repo.config import LOG_FILE

logger = logging.getLogger("ask-repo-rag")
logger.setLevel(logging.DEBUG)

# Terminal: only INFO and higher, without timestamps
terminal = logging.StreamHandler(sys.stdout)
terminal.setLevel(logging.INFO)
logger.addHandler(terminal)

# File: everything, including DEBUG. New runs are added at the end.
LOG_FILE.parent.mkdir(exist_ok=True)
file = logging.FileHandler(LOG_FILE, encoding="utf-8")
file.setFormatter(logging.Formatter("%(asctime)s %(levelname)-8s %(module)s: %(message)s"))
logger.addHandler(file)


def log_crash(error_type: type[BaseException], error: BaseException, traceback: TracebackType | None) -> None:
    """Send unexpected errors to the logger, so a failed run is visible in the file too.

    Args:
        error_type: The type of the error.
        error: The error itself.
        traceback: Where the error happened.

    Returns:
        None.

    Raises:
        None.
    """
    logger.critical("Stopped by an error", exc_info=(error_type, error, traceback))


sys.excepthook = log_crash
