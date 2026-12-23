"""Preflight checks before running experiments (`mrp doctor`)."""

from __future__ import annotations

from dataclasses import dataclass

from mrp.backends.base import InferenceBackend, normalize_model_name
from mrp.config import Settings
from mrp.monitoring.base import ResourceMonitor
from mrp.repository import Repository
from mrp.spec import ExperimentSpec

OK, WARN, FAIL = "ok", "warn", "FAIL"


@dataclass(frozen=True)
class Check:
    status: str
    name: str
    detail: str

    def line(self) -> str:
        return f"{self.status:<5} {self.name:<10} {self.detail}"


def run_checks(
    settings: Settings,
    repo: Repository | None,
    backend: InferenceBackend,
    monitor: ResourceMonitor,
    spec: ExperimentSpec | None = None,
) -> list[Check]:
    checks: list[Check] = [_database(settings, repo)]
    server_ok = True
    try:
        info = backend.server_info()
        where = settings.ollama_url if settings.mode == "real" else "built in"
        checks.append(Check(OK, "server", f"{info['server']} {info.get('version')} ({where})"))
    except Exception as e:
        server_ok = False
        checks.append(
            Check(FAIL, "server", f"{settings.ollama_url} does not answer: {e}. Is Ollama running?")
        )

    if monitor.gpu_available:
        hw = monitor.info()
        checks.append(
            Check(
                OK,
                "gpu",
                f"{hw.get('gpu_name')}, driver {hw.get('gpu_driver')}, "
                f"{hw.get('gpu_mem_total_mb')} MB",
            )
        )
    else:
        reason = monitor.info().get("gpu_error", "NVML unavailable")
        checks.append(
            Check(WARN, "gpu", f"GPU metrics unavailable ({reason}); runs record CPU and RAM only")
        )

    if server_ok:
        try:
            loaded = backend.loaded_models()
        except Exception as e:
            checks.append(Check(WARN, "loaded", f"cannot list loaded models: {e}"))
        else:
            if loaded:
                names = ", ".join(f"{m.name} ({m.vram_mb:.0f} MB in GPU)" for m in loaded)
                checks.append(
                    Check(WARN, "loaded", f"models in memory: {names}; GPU may be shared")
                )
            else:
                checks.append(Check(OK, "loaded", "no model in memory"))

    if spec is not None and server_ok:
        checks += _models(settings, backend, spec)
    return checks


def _database(settings: Settings, repo: Repository | None) -> Check:
    if repo is None:
        return Check(FAIL, "database", f"{settings.db_path} cannot be opened")
    try:
        repo.conn.execute("BEGIN IMMEDIATE")
        repo.conn.execute("ROLLBACK")
    except Exception as e:
        return Check(FAIL, "database", f"{settings.db_path} is not writable: {e}")
    return Check(OK, "database", f"{settings.db_path} writable")


def _models(settings: Settings, backend: InferenceBackend, spec: ExperimentSpec) -> list[Check]:
    try:
        installed = {normalize_model_name(m) for m in backend.available_models()}
    except Exception as e:
        return [Check(FAIL, "models", f"cannot list models: {e}")]
    checks = []
    for model in spec.models:
        if normalize_model_name(model) in installed:
            checks.append(Check(OK, "model", model))
        elif settings.mode == "real":
            checks.append(
                Check(FAIL, "model", f"{model} is missing. Install it with: ollama pull {model}")
            )
        else:
            checks.append(
                Check(WARN, "model", f"{model} is not in the simulated catalogue; its runs fail")
            )
    return checks


def exit_code(checks: list[Check]) -> int:
    return 1 if any(c.status == FAIL for c in checks) else 0
