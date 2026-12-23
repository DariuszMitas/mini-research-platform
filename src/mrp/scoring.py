"""Expected-answer checks and the cold-start rule."""

from __future__ import annotations

import json
import re
from typing import Any

PASS = "pass"
FAIL = "fail"
COLD_START_MS = 1000.0


def check(expect: dict[str, Any] | str | None, answer: str | None) -> str | None:
    """`pass` or `fail` for an answer, or None when the prompt has no check.

    `expect` is the stored JSON or its dict: exactly one of contains, regex, exact.
    """
    if expect is None or answer is None:
        return None
    rule = json.loads(expect) if isinstance(expect, str) else expect
    if "contains" in rule:
        ok = rule["contains"] in answer
    elif "regex" in rule:
        ok = re.search(rule["regex"], answer) is not None
    elif "exact" in rule:
        ok = answer.strip() == str(rule["exact"]).strip()
    else:
        raise ValueError(f"unknown check: {rule!r}")
    return PASS if ok else FAIL


def is_cold_start(load_ms: float | None) -> bool | None:
    if load_ms is None:
        return None
    return load_ms >= COLD_START_MS
