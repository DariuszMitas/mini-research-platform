"""Time source used by the worker.

Real mode uses the wall clock. Demo mode uses a virtual clock: simulated time
advances only when the simulator sleeps, and the real wait is the simulated time
multiplied by `speed`. Durations, timeouts and resource samples in demo mode are
therefore independent of machine speed and of `MRP_DEMO_SPEED`.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Protocol

TickFn = Callable[[float], None]


class Ticker(Protocol):
    def stop(self) -> None: ...


class Clock(Protocol):
    def now(self) -> float:
        """Seconds on this clock's timeline."""
        ...

    def sleep(self, seconds: float) -> None: ...

    def start_ticker(self, interval: float, fn: TickFn) -> Ticker:
        """Call `fn(now)` every `interval` seconds of this clock until stopped."""
        ...


class WallClock:
    def now(self) -> float:
        return time.monotonic()

    def sleep(self, seconds: float) -> None:
        if seconds > 0:
            time.sleep(seconds)

    def start_ticker(self, interval: float, fn: TickFn) -> Ticker:
        return _ThreadTicker(interval, fn, self.now)


class _ThreadTicker:
    def __init__(self, interval: float, fn: TickFn, now: Callable[[], float]) -> None:
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._loop, args=(interval, fn, now), name="mrp-ticker", daemon=True
        )
        self._thread.start()

    def _loop(self, interval: float, fn: TickFn, now: Callable[[], float]) -> None:
        while not self._stop.wait(interval):
            fn(now())

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)


class VirtualClock:
    """Simulated time. Not thread-safe: one worker thread owns it."""

    def __init__(self, speed: float = 0.0, start: float = 0.0) -> None:
        self.speed = speed
        self._t = start
        self._tickers: list[_VirtualTicker] = []

    def now(self) -> float:
        return self._t

    def sleep(self, seconds: float) -> None:
        if seconds <= 0:
            return
        target = self._t + seconds
        while True:
            due = [t for t in self._tickers if t.next_at <= target]
            if not due:
                break
            ticker = min(due, key=lambda t: t.next_at)
            self._advance(ticker.next_at)
            ticker.fire(self._t)
        self._advance(target)

    def _advance(self, to: float) -> None:
        if to > self._t:
            if self.speed > 0:
                time.sleep((to - self._t) * self.speed)
            self._t = to

    def start_ticker(self, interval: float, fn: TickFn) -> Ticker:
        ticker = _VirtualTicker(self, interval, fn)
        self._tickers.append(ticker)
        return ticker

    def _remove(self, ticker: _VirtualTicker) -> None:
        if ticker in self._tickers:
            self._tickers.remove(ticker)


class _VirtualTicker:
    def __init__(self, clock: VirtualClock, interval: float, fn: TickFn) -> None:
        self._clock = clock
        self.interval = interval
        self.fn = fn
        self.next_at = clock.now() + interval

    def fire(self, now: float) -> None:
        self.next_at = now + self.interval
        self.fn(now)

    def stop(self) -> None:
        self._clock._remove(self)
