"""Formatting of values for the CLI and the dashboard."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime

DASH = "-"


def ms(value: float | None) -> str:
    if value is None:
        return DASH
    if value < 1000:
        return f"{value:.0f} ms"
    seconds = value / 1000
    if seconds < 60:
        return f"{seconds:.2f} s"
    minutes, rest = divmod(round(seconds), 60)
    return f"{minutes} min {rest} s"


def pct(value: float | None, digits: int = 1) -> str:
    return DASH if value is None else f"{100 * value:.{digits}f}%"


def signed_pct_points(value: float | None) -> str:
    return DASH if value is None else f"{100 * value:+.1f} pp"


def number(value: float | None, digits: int = 1) -> str:
    return DASH if value is None else f"{value:.{digits}f}"


def signed(value: float | None, digits: int = 1) -> str:
    return DASH if value is None else f"{value:+.{digits}f}"


def mb(value: float | None) -> str:
    if value is None:
        return DASH
    return f"{value / 1024:.1f} GB" if value >= 1024 else f"{value:.0f} MB"


def parse_ts(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def span(start: str | None, end: str | None) -> str:
    """Duration between two stored timestamps; until now when `end` is missing."""
    begin = parse_ts(start)
    if begin is None:
        return DASH
    finish = parse_ts(end) or datetime.now(UTC)
    return ms((finish - begin).total_seconds() * 1000)


def short_ts(value: str | None) -> str:
    ts = parse_ts(value)
    return DASH if ts is None else ts.strftime("%Y-%m-%d %H:%M:%S")


def count(n: int, noun: str) -> str:
    """`count(1, "run")` is "1 run", `count(2, "run")` is "2 runs"."""
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def counts(by_status: dict[str, int]) -> str:
    order = ("succeeded", "failed", "cancelled", "running", "queued")
    parts = [f"{by_status[s]} {s}" for s in order if by_status.get(s)]
    return ", ".join(parts) or "no runs"


def table(headers: Sequence[str], rows: Sequence[Sequence[str]], indent: str = "") -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        widths = [max(w, len(c)) for w, c in zip(widths, row, strict=True)]
    lines = [
        indent + "  ".join(c.ljust(w) for c, w in zip(line, widths, strict=True)).rstrip()
        for line in [list(headers), *rows]
    ]
    return "\n".join(lines)
