"""Settings read from environment variables.

One platform instance runs in one mode. Each mode has its own database file,
so simulated results never appear next to real ones.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

Mode = Literal["demo", "real"]
MODES: tuple[Mode, ...] = ("demo", "real")


class ConfigError(ValueError):
    """An environment variable has an invalid value."""


@dataclass(frozen=True)
class Settings:
    mode: Mode = "demo"
    data_dir: Path = Path("data")
    db_override: Path | None = None
    ollama_url: str = "http://localhost:11434"
    bind: str = "127.0.0.1"
    port: int = 8000
    demo_speed: float = 0.5
    sample_interval: float = 0.5
    gpu_index: int = 0

    @property
    def db_path(self) -> Path:
        """Database file for this mode: `data/demo.db` or `data/real.db` unless `MRP_DB` is set."""
        if self.db_override is not None:
            return self.db_override
        return self.data_dir / f"{self.mode}.db"

    def with_mode(self, mode: Mode) -> Settings:
        return replace(self, mode=mode)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        env = os.environ if env is None else env
        mode = env.get("MRP_MODE", "demo").strip().lower()
        if mode not in MODES:
            raise ConfigError(f"MRP_MODE must be 'demo' or 'real', got {mode!r}")
        db = env.get("MRP_DB")
        return cls(
            mode=mode,
            data_dir=Path(env.get("MRP_DATA_DIR", "data")),
            db_override=Path(db) if db else None,
            ollama_url=env.get("MRP_OLLAMA_URL", "http://localhost:11434").rstrip("/"),
            bind=env.get("MRP_BIND", "127.0.0.1"),
            port=_int(env, "MRP_PORT", 8000, minimum=1),
            demo_speed=_float(env, "MRP_DEMO_SPEED", 0.5, minimum=0.0),
            sample_interval=_float(env, "MRP_SAMPLE_INTERVAL", 0.5, minimum=0.05),
            gpu_index=_int(env, "MRP_GPU_INDEX", 0, minimum=0),
        )


def _int(env: Mapping[str, str], name: str, default: int, minimum: int) -> int:
    raw = env.get(name)
    if raw is None or raw == "":
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from exc
    if value < minimum:
        raise ConfigError(f"{name} must be at least {minimum}, got {value}")
    return value


def _float(env: Mapping[str, str], name: str, default: float, minimum: float) -> float:
    raw = env.get(name)
    if raw is None or raw == "":
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number, got {raw!r}") from exc
    if value < minimum:
        raise ConfigError(f"{name} must be at least {minimum}, got {value}")
    return value
