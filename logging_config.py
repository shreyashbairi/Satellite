"""Project-wide logging: console + RotatingFileHandler -> ./logs/satellite.log."""
from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler

from config import LOGS_DIR

_CONFIGURED = False
_LOG_FILE = LOGS_DIR / "satellite.log"
_FMT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def setup_logging(level: int = logging.INFO, *, console: bool = True) -> None:
    """Configure the root logger once (idempotent).

    Adds a rotating file handler (5 MB x 5 backups) writing to
    ``./logs/satellite.log`` and, optionally, a console handler.

    Args:
        level: minimum log level for both handlers.
        console: also echo logs to stderr when ``True``.
    """
    global _CONFIGURED
    if _CONFIGURED:
        return

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(level)
    fmt = logging.Formatter(_FMT)

    fh = RotatingFileHandler(
        _LOG_FILE, maxBytes=5 * 1024 * 1024, backupCount=5, encoding="utf-8"
    )
    fh.setFormatter(fmt)
    fh.setLevel(level)
    root.addHandler(fh)

    if console:
        ch = logging.StreamHandler()
        ch.setFormatter(fmt)
        ch.setLevel(level)
        root.addHandler(ch)

    # Quiet down noisy third-party libraries.
    for noisy in ("urllib3", "alpaca", "httpx", "httpcore", "matplotlib", "numba"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a module logger, ensuring logging has been configured first."""
    if not _CONFIGURED:
        setup_logging()
    return logging.getLogger(name)
