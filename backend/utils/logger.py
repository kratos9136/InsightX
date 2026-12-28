"""Logging helper so every tool and agent records clear execution traces."""

import logging
import sys

from backend.utils.config import LOG_LEVEL


def get_logger(name: str) -> logging.Logger:
    """Return a configured console logger for a module."""
    logger = logging.getLogger(name)

    # Prevent duplicate log lines when Streamlit reruns the script
    if logger.handlers:
        return logger

    level = getattr(logging, LOG_LEVEL, logging.INFO)
    logger.setLevel(level)

    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(level)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler.setFormatter(formatter)

    logger.addHandler(handler)
    logger.propagate = False
    return logger
