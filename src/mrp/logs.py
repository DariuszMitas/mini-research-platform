"""JSON log lines on stdout, for operators (design decision 14)."""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from typing import TextIO

_EXTRA = ("experiment_id", "run_id", "worker_id")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        line = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname.lower(),
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key in _EXTRA:
            if (value := getattr(record, key, None)) is not None:
                line[key] = value
        if record.exc_info:
            line["exc"] = self.formatException(record.exc_info)
        return json.dumps(line, ensure_ascii=False)


class _StdoutHandler(logging.StreamHandler):  # type: ignore[type-arg]
    """Writes to the current `sys.stdout`, also after it was replaced (tests, Uvicorn)."""

    @property
    def stream(self) -> TextIO:
        return sys.stdout

    @stream.setter
    def stream(self, value: TextIO) -> None:
        pass


def setup(level: int = logging.INFO, names: tuple[str, ...] = ("mrp",)) -> None:
    """JSON lines on stdout for the `mrp` loggers (and e.g. `uvicorn` when serving)."""
    for name in names:
        logger = logging.getLogger(name)
        if any(isinstance(h.formatter, JsonFormatter) for h in logger.handlers):
            continue
        handler = _StdoutHandler()
        handler.setFormatter(JsonFormatter())
        logger.handlers = [handler]
        logger.setLevel(level)
        logger.propagate = False
