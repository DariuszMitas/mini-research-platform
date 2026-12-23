"""Environment fingerprint of an experiment and drift between two fingerprints."""

from __future__ import annotations

import functools
import os
import platform
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mrp
from mrp.backends.base import InferenceBackend
from mrp.db import utc_now
from mrp.monitoring.base import ResourceMonitor


@functools.cache
def source_revision() -> str | None:
    """`MRP_REVISION` (set in the Docker image) or the git commit of the source tree."""
    if rev := os.environ.get("MRP_REVISION"):
        return rev
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip() or None


def capture(
    *,
    mode: str,
    models: list[str],
    backend: InferenceBackend,
    monitor: ResourceMonitor,
    server_url: str | None,
) -> dict[str, Any]:
    """Collect the fingerprint. Failures of single parts are recorded, not raised."""
    fp: dict[str, Any] = {
        "captured_at": utc_now(),
        "mode": mode,
        "platform": {"version": mrp.__version__, "revision": source_revision()},
        "python": platform.python_version(),
        "os": platform.platform(),
    }
    server: dict[str, Any] = {"url": server_url}
    try:
        server |= backend.server_info()
    except Exception as e:
        server["error"] = str(e)
    fp["server"] = server

    model_part: dict[str, Any] = {}
    try:
        info = backend.model_info(models)
    except Exception as e:
        info = {}
        fp["models_error"] = str(e)
    for name in models:
        m = info.get(name)
        if m is None:
            model_part[name] = {"tag": name, "installed": False}
            continue
        model_part[name] = {
            "tag": name,  # as written in the experiment, never parsed
            "installed": True,
            "digest": m.digest,
            "size_mb": m.size_mb,
            "parameter_size": m.parameter_size,
            "quantization": m.quantization,  # as reported by the server
            "family": m.family,
            "runner": m.runner,
            **{k: v for k, v in m.extra.items() if v is not None},
        }
    fp["models"] = model_part
    try:
        fp["hardware"] = monitor.info()
    except Exception as e:
        fp["hardware"] = {"error": str(e)}
    return fp


@dataclass(frozen=True)
class Drift:
    field: str
    old: Any
    new: Any


def drift(old: dict[str, Any] | None, new: dict[str, Any] | None) -> list[Drift]:
    """Fields that make results of two executions less comparable."""
    if not old or not new:
        return []
    items: list[Drift] = []

    def compare(name: str, a: Any, b: Any) -> None:
        if a != b:
            items.append(Drift(name, a, b))

    compare(
        "server version", old.get("server", {}).get("version"), new.get("server", {}).get("version")
    )
    old_hw, new_hw = old.get("hardware", {}), new.get("hardware", {})
    compare("GPU", old_hw.get("gpu_name"), new_hw.get("gpu_name"))
    compare("GPU driver", old_hw.get("gpu_driver"), new_hw.get("gpu_driver"))
    # Only models used by both executions: experiments with different model lists
    # are compared through their configuration diff, not as drift.
    old_models, new_models = old.get("models", {}), new.get("models", {})
    for name in sorted(set(old_models) & set(new_models)):
        compare(
            f"digest of {name}",
            old_models[name].get("digest") or "not installed",
            new_models[name].get("digest") or "not installed",
        )
    return items
