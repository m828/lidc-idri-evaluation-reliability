"""Logging helpers."""

from __future__ import annotations

import logging
from typing import Optional


def setup_logger(log_path: Optional[str] = None) -> logging.Logger:
    logger = logging.getLogger("experiment")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)

    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(fmt)
    logger.addHandler(stream_handler)

    if log_path:
        file_handler = logging.FileHandler(log_path, mode="a")
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)
    return logger
