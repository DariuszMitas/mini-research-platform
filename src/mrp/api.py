"""FastAPI application: REST API under /api, health check, and the dashboard."""

from __future__ import annotations

import dataclasses
import json
import logging
import threading
import time
from collections.abc import Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

import yaml
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles

import mrp
from mrp import compare, export, lifecycle, runtime, service
from mrp.config import Settings
from mrp.db import connect
from mrp.repository import ConflictError, NotFoundError, Repository, Row
from mrp.spec import SpecError, parse_experiment

log = logging.getLogger("mrp.api")
WORKER_OFFLINE_AFTER_S = 60.0
STATIC_DIR = Path(__file__).parent / "web" / "static"


# ---- dependencies ------------------------------------------------------------------


def get_settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


def get_repo(settings: Annotated[Settings, Depends(get_settings)]) -> Iterator[Repository]:
    conn = connect(settings.db_path)
    try:
        yield Repository(conn)
    finally:
        conn.close()


SettingsDep = Annotated[Settings, Depends(get_settings)]
RepoDep = Annotated[Repository, Depends(get_repo)]


def experiment_or_404(repo: Repository, exp_id: int, mode: str) -> Row:
    try:
        exp = repo.get_experiment(exp_id)
    except NotFoundError:
        exp = None
    if exp is None or exp["mode"] != mode:
        raise HTTPException(404, f"experiment {exp_id} does not exist in {mode} mode")
    return exp


def run_or_404(repo: Repository, run_id: int, mode: str) -> Row:
    try:
        run = repo.get_run(run_id)
    except NotFoundError:
        raise HTTPException(404, f"run {run_id} does not exist") from None
    experiment_or_404(repo, run["experiment_id"], mode)
    return run


def spec_error_response(exc: SpecError) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={"detail": [dataclasses.asdict(e) for e in exc.errors]},
    )


# ---- serialisation ---------------------------------------------------------------------


def experiment_item(repo: Repository, exp: Row) -> dict[str, Any]:
    return {
        "id": exp["id"],
        "name": exp["name"],
        "description": exp["description"],
        "mode": exp["mode"],
        "status": exp["status"],
        "run_total": exp["run_total"],
        "run_counts": repo.run_counts(exp["id"]),
        "config_hash": exp["config_hash"],
        "parent_id": exp["parent_id"],
        "created_at": exp["created_at"],
        "started_at": exp["started_at"],
        "finished_at": exp["finished_at"],
    }


def run_item(run: Row) -> dict[str, Any]:
    item = {k: run[k] for k in run.keys()}  # noqa: SIM118 - sqlite3.Row
    item["params"] = json.loads(item.pop("params_json"))
    item["expect"] = json.loads(e) if (e := item.pop("expect_json")) else None
    for flag in ("cold_start", "gpu_metrics"):
        if item.get(flag) is not None:
            item[flag] = bool(item[flag])
    return item


def event_item(event: Row) -> dict[str, Any]:
    return {
        "ts": event["ts"],
        "kind": event["kind"],
        "run_id": event["run_id"],
        "message": event["message"],
        "data": json.loads(event["data_json"]) if event["data_json"] else None,
    }


def as_json(value: Any) -> Any:
    """Dataclasses (also nested in lists and dicts) to plain JSON values."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: as_json(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {str(k): as_json(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [as_json(v) for v in value]
    return value


def failure_groups(repo: Repository, mode: str) -> list[dict[str, Any]]:
    rows = repo.conn.execute(
        """SELECT r.id, r.error_type, r.model, r.finished_at, r.experiment_id, r.error_hint
           FROM runs r JOIN experiments e ON e.id = r.experiment_id
           WHERE e.mode = ? AND r.status = 'failed'
           ORDER BY r.finished_at, r.id""",
        (mode,),
    ).fetchall()
    groups: dict[tuple[str, str], dict[str, Any]] = {}
    for r in rows:
        g = groups.setdefault(
            (r["error_type"], r["model"]),
            {
                "error_type": r["error_type"],
                "model": r["model"],
                "count": 0,
                "first_at": r["finished_at"],
                "experiments": [],
            },
        )
        g["count"] += 1
        g["last_at"] = r["finished_at"]
        g["latest_run_id"] = r["id"]
        g["hint"] = r["error_hint"]
        if r["experiment_id"] not in g["experiments"]:
            g["experiments"].append(r["experiment_id"])
    return sorted(groups.values(), key=lambda g: (-g["count"], g["error_type"], g["model"]))


def health(
    repo: Repository | None, settings: Settings, backend_check: bool = True
) -> dict[str, Any]:
    body: dict[str, Any] = {"mode": settings.mode, "version": mrp.__version__}
    if repo is None:
        return body | {"status": "error", "database": "unavailable"}
    now = time.time()
    workers = [
        {
            "id": w["id"],
            "current_run_id": w["current_run_id"],
            "heartbeat_age_s": round(now - w["heartbeat_at"], 1),
        }
        for w in repo.workers()
    ]
    body |= {
        "status": "ok",
        "database": "ok",
        "queue": {
            "queued": repo.count_runs(lifecycle.QUEUED, settings.mode),
            "running": repo.count_runs(lifecycle.RUNNING, settings.mode),
        },
        "workers": workers,
        "worker_online": any(w["heartbeat_age_s"] < WORKER_OFFLINE_AFTER_S for w in workers),
    }
    if backend_check:
        try:
            info = runtime.probe_backend(settings)
            body["backend"] = {"available": True} | info
        except Exception as e:
            body["backend"] = {"available": False, "error": str(e)}
    return body


# ---- API routes ----------------------------------------------------------------------------

api = APIRouter(prefix="/api")


@api.post("/experiments", status_code=201)
async def create_experiment(request: Request, settings: SettingsDep, repo: RepoDep) -> Any:
    raw = (await request.body()).decode("utf-8", errors="replace")
    try:
        if "json" in request.headers.get("content-type", ""):
            try:
                data = json.loads(raw)
            except json.JSONDecodeError as e:
                raise HTTPException(422, f"invalid JSON: {e}") from e
            spec = parse_experiment(data, yaml.safe_dump(data, sort_keys=False))
            result = service.submit_spec(repo, spec, mode=settings.mode)
        else:
            result = service.submit_text(repo, raw, mode=settings.mode)
    except SpecError as exc:
        return spec_error_response(exc)
    return {
        "id": result.experiment_id,
        "run_count": result.run_count,
        "config_hash": result.config_hash,
        "mode": settings.mode,
        "url": f"/experiments/{result.experiment_id}",
    }


@api.get("/experiments")
def list_experiments(
    settings: SettingsDep,
    repo: RepoDep,
    status: str | None = None,
    q: str | None = None,
    limit: Annotated[int, Query(ge=1, le=1000)] = 200,
) -> list[dict[str, Any]]:
    if status is not None and status not in lifecycle.EXPERIMENT_STATUSES:
        raise HTTPException(422, f"unknown status {status!r}")
    rows = repo.list_experiments(settings.mode, status=status, name=q, limit=limit)
    return [experiment_item(repo, e) for e in rows]


@api.get("/experiments/{exp_id}")
def get_experiment(exp_id: int, settings: SettingsDep, repo: RepoDep) -> dict[str, Any]:
    exp = experiment_or_404(repo, exp_id, settings.mode)
    view = compare.load_view(repo, exp_id)
    item = experiment_item(repo, exp)
    item |= {
        "config": json.loads(exp["config_json"]),
        "config_yaml": exp["config_yaml"],
        "fingerprint": view.fingerprint,
        "summary": as_json(view.rows),
        "reruns": [r["id"] for r in repo.reruns(exp_id)],
        "reproducibility": as_json(compare.reproducibility(repo, exp_id)),
        "events": [event_item(e) for e in repo.events(exp_id) if e["run_id"] is None],
    }
    return item


@api.get("/experiments/{exp_id}/runs", response_model=None)
def get_runs(
    exp_id: int,
    settings: SettingsDep,
    repo: RepoDep,
    format: Annotated[str, Query(pattern="^(json|csv)$")] = "json",
) -> Response | list[dict[str, Any]]:
    experiment_or_404(repo, exp_id, settings.mode)
    records = export.run_records(repo, exp_id)
    if format == "csv":
        return PlainTextResponse(
            export.to_csv(records),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="experiment-{exp_id}.csv"'},
        )
    return records


@api.post("/experiments/{exp_id}/rerun", status_code=201)
def rerun_experiment(exp_id: int, settings: SettingsDep, repo: RepoDep) -> dict[str, Any]:
    experiment_or_404(repo, exp_id, settings.mode)
    result = service.rerun(repo, exp_id, mode=settings.mode)
    return {
        "id": result.experiment_id,
        "run_count": result.run_count,
        "config_hash": result.config_hash,
        "parent_id": exp_id,
        "url": f"/experiments/{result.experiment_id}",
    }


@api.post("/experiments/{exp_id}/cancel")
def cancel_experiment(exp_id: int, settings: SettingsDep, repo: RepoDep) -> dict[str, Any]:
    experiment_or_404(repo, exp_id, settings.mode)
    try:
        cancelled = repo.request_cancel(exp_id)
    except ConflictError as exc:
        raise HTTPException(409, str(exc)) from exc
    return {
        "id": exp_id,
        "cancelled_queued_runs": cancelled,
        "status": repo.get_experiment(exp_id)["status"],
    }


@api.get("/runs/{run_id}")
def get_run(run_id: int, settings: SettingsDep, repo: RepoDep) -> dict[str, Any]:
    run = run_or_404(repo, run_id, settings.mode)
    item = run_item(run)
    item["samples"] = [
        {k: s[k] for k in ("t_ms", "baseline", "gpu_util", "gpu_mem_mb", "cpu_util", "ram_mb")}
        for s in repo.samples(run_id)
    ]
    item["events"] = [event_item(e) for e in repo.events(run["experiment_id"], run_id)]
    return item


@api.get("/compare")
def compare_experiments(
    settings: SettingsDep,
    repo: RepoDep,
    ids: Annotated[list[str], Query()],
) -> dict[str, Any]:
    try:
        id_list = [int(x) for part in ids for x in part.split(",") if x.strip()]
    except ValueError:
        raise HTTPException(422, "ids must be experiment ids") from None
    if not compare.MIN_COMPARE <= len(id_list) <= compare.MAX_COMPARE:
        raise HTTPException(422, f"compare takes 2 to 4 experiments, got {len(id_list)}")
    for i in id_list:
        experiment_or_404(repo, i, settings.mode)
    try:
        result = compare.compare_experiments(repo, id_list, mode=settings.mode)
    except compare.CompareError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {
        "experiments": [
            {k: v for k, v in as_json(e).items() if k not in ("runs", "fingerprint")}
            for e in result.experiments
        ],
        "aligned": as_json(result.aligned),
        "config_diff": [{"path": d.path, "values": list(d.values)} for d in result.config_diff],
        "same_config": result.same_config,
        "agreements": as_json(result.agreements),
        "drift": as_json(result.drift),
    }


@api.get("/failures")
def get_failures(settings: SettingsDep, repo: RepoDep) -> list[dict[str, Any]]:
    return failure_groups(repo, settings.mode)


# ---- application -----------------------------------------------------------------------


def create_app(settings: Settings, *, start_worker: bool = False) -> FastAPI:
    stop = threading.Event()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> Any:
        thread = None
        if start_worker:
            thread = threading.Thread(
                target=runtime.run_workers,
                args=(settings, 1, stop),
                name="mrp-worker-loop",
                daemon=True,
            )
            thread.start()
        yield
        stop.set()
        if thread is not None:
            thread.join(timeout=10)

    app = FastAPI(
        title="Mini Research Platform",
        version=mrp.__version__,
        lifespan=lifespan,
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
    )
    app.state.settings = settings
    app.include_router(api)

    @app.get("/healthz", include_in_schema=False)
    def healthz() -> JSONResponse:
        try:
            conn = connect(settings.db_path)
        except Exception:
            log.exception("health check: database unavailable")
            return JSONResponse(health(None, settings), status_code=503)
        try:
            return JSONResponse(health(Repository(conn), settings))
        finally:
            conn.close()

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    from mrp.web.routes import router as web_router

    app.include_router(web_router)
    return app
