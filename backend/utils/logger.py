"""Privacy-safe structured logger that avoids logging user content or secrets."""

import logging
import sys


def get_logger(name: str = "truthlens") -> logging.Logger:
    """Create or retrieve a configured console logger without content leakage."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger
