"""Log short messages to the terminal and the whole run to data/logs.log.

Every module logs with `from ask_repo.log import logger`. Only the scripts that are run call setup_logging(), so
importing a module (for example in a test) never touches the log file.
"""

import logging
import sys
from types import TracebackType

from ask_repo.config import LOG_FILE

logger = logging.getLogger("ask_repo")
logger.setLevel(logging.DEBUG)


def log_crash(error_type: type[BaseException], error: BaseException, traceback: TracebackType | None) -> None:
    """Send unexpected errors to the logger, so a failed run is visible in the file too.

    Args:
        error_type: The type of the error.
        error: The error itself.
        traceback: Where the error happened.
    """
    logger.critical("Stopped by an error", exc_info=(error_type, error, traceback))


def setup_logging() -> None:
    """Show INFO messages in the terminal and write everything to a new data/logs.log.

    The log file of the previous run is replaced, so the file only shows the current run.
    """
    for handler in logger.handlers[:]:  # so calling this twice does not log every message twice
        logger.removeHandler(handler)
        handler.close()

    # Terminal: only INFO and higher, without timestamps
    terminal = logging.StreamHandler(sys.stdout)
    terminal.setLevel(logging.INFO)
    logger.addHandler(terminal)

    # File: everything, including DEBUG. Mode "w" deletes the old log and starts a new one.
    LOG_FILE.parent.mkdir(exist_ok=True)
    file = logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8")
    file.setFormatter(logging.Formatter("%(asctime)s %(levelname)-8s %(module)s: %(message)s"))
    logger.addHandler(file)

    sys.excepthook = log_crash
