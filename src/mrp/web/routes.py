"""Dashboard routes: server-rendered HTML, htmx fragments refreshed every 2 s."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates
from markupsafe import Markup

from mrp import compare, demo, fmt, lifecycle, service
from mrp.api import (
    WORKER_OFFLINE_AFTER_S,
    RepoDep,
    SettingsDep,
    experiment_or_404,
    failure_groups,
    run_or_404,
)
from mrp.compare import RunRow
from mrp.config import Settings
from mrp.repository import ConflictError, Repository, Row
from mrp.spec import SpecError
from mrp.web import charts

router = APIRouter(include_in_schema=False)
TEMPLATES = Jinja2Templates(directory=Path(__file__).parent / "templates")
EXAMPLES_DIR = demo.EXAMPLES_DIR
DEFAULT_EXAMPLE = "model-comparison"
ACTIVE = (lifecycle.QUEUED, lifecycle.RUNNING)

for name in ("ms", "pct", "mb", "number", "short_ts", "signed", "signed_pct_points", "counts"):
    TEMPLATES.env.filters[name] = getattr(fmt, name)
TEMPLATES.env.filters["cfg"] = compare.format_value
TEMPLATES.env.globals["ACTIVE"] = ACTIVE


def _span(exp: Row) -> str:
    return fmt.span(exp["started_at"], exp["finished_at"]) if exp["started_at"] else fmt.DASH


TEMPLATES.env.globals["exp_span"] = _span


# ---- shared context ------------------------------------------------------------------


def header(request: Request, repo: Repository, settings: Settings) -> dict[str, Any]:
    now = time.time()
    workers = repo.workers()
    ages = [now - w["heartbeat_at"] for w in workers]
    gpu: dict[str, Any] | None = None
    sample = repo.latest_running_sample(settings.mode)
    if sample is not None:
        gpu = {"util": sample["gpu_util"], "mem_mb": sample["gpu_mem_mb"], "source": "run"}
    elif settings.mode == "real":
        monitor = getattr(request.app.state, "monitor", None)
        if monitor is None:
            from mrp.monitoring.system import SystemMonitor

            monitor = request.app.state.monitor = SystemMonitor(settings.gpu_index)
        if monitor.gpu_available:
            s = monitor.sample()
            gpu = {"util": s.gpu_util, "mem_mb": s.gpu_mem_mb, "source": "device"}
    return {
        "mode": settings.mode,
        "queued": repo.count_runs(lifecycle.QUEUED, settings.mode),
        "running": repo.count_runs(lifecycle.RUNNING, settings.mode),
        "workers_online": sum(1 for a in ages if a < WORKER_OFFLINE_AFTER_S),
        "workers": [
            {
                "id": w["id"],
                "run_id": w["current_run_id"],
                "age_s": round(age),
                "online": age < WORKER_OFFLINE_AFTER_S,
            }
            for w, age in zip(workers, ages, strict=True)
        ],
        "last_heartbeat_s": round(min(ages)) if ages else None,
        "gpu": gpu,
    }


def render(
    request: Request,
    template: str,
    repo: Repository,
    settings: Settings,
    status_code: int = 200,
    **context: Any,
) -> HTMLResponse:
    context |= {
        "mode": settings.mode,
        "simulated": settings.mode == "demo",
        "header": header(request, repo, settings),
    }
    return TEMPLATES.TemplateResponse(request, template, context, status_code=status_code)


# ---- experiment list -------------------------------------------------------------------


def list_rows(
    repo: Repository, settings: Settings, status: str | None, q: str | None
) -> list[dict[str, Any]]:
    return [
        {"exp": e, "counts": repo.run_counts(e["id"])}
        for e in repo.list_experiments(settings.mode, status=status or None, name=q or None)
    ]


@router.get("/", response_class=HTMLResponse)
def index(
    request: Request,
    settings: SettingsDep,
    repo: RepoDep,
    status: str | None = None,
    q: str | None = None,
) -> HTMLResponse:
    if status and status not in lifecycle.EXPERIMENT_STATUSES:
        status = None
    return render(
        request,
        "index.html",
        repo,
        settings,
        rows=list_rows(repo, settings, status, q),
        status=status or "",
        q=q or "",
        statuses=lifecycle.EXPERIMENT_STATUSES,
    )


@router.get("/fragments/header", response_class=HTMLResponse)
def header_fragment(request: Request, settings: SettingsDep, repo: RepoDep) -> HTMLResponse:
    return render(request, "_header.html", repo, settings)


@router.get("/fragments/workers", response_class=HTMLResponse)
def workers_fragment(request: Request, settings: SettingsDep, repo: RepoDep) -> HTMLResponse:
    return render(request, "_workers.html", repo, settings)


@router.get("/fragments/experiments/{exp_id}/row", response_class=HTMLResponse)
def row_fragment(
    exp_id: int, request: Request, settings: SettingsDep, repo: RepoDep
) -> HTMLResponse:
    exp = experiment_or_404(repo, exp_id, settings.mode)
    return render(
        request, "_exp_status.html", repo, settings, exp=exp, counts=repo.run_counts(exp_id)
    )


# ---- new experiment -------------------------------------------------------------------------


def examples(mode: str) -> dict[str, str]:
    folder = EXAMPLES_DIR / mode
    if not folder.is_dir():
        return {}
    return {p.stem: p.read_text(encoding="utf-8") for p in sorted(folder.glob("*.yaml"))}


FALLBACK_EXAMPLE = """name: my-experiment
models: [sim/small-8b]
prompts:
  - id: arithmetic
    text: What is 17 * 23? Answer with the number only.
    expect: {contains: "391"}
parameters: {temperature: 0, seed: 42}
repetitions: 3
"""


@router.get("/experiments/new", response_class=HTMLResponse)
def new_experiment(
    request: Request, settings: SettingsDep, repo: RepoDep, example: str | None = None
) -> HTMLResponse:
    available = examples(settings.mode)
    default = DEFAULT_EXAMPLE if DEFAULT_EXAMPLE in available else next(iter(available), None)
    chosen = example if example in available else default
    text = available[chosen] if chosen else FALLBACK_EXAMPLE
    return render(
        request,
        "new.html",
        repo,
        settings,
        text=text,
        examples=list(available),
        chosen=chosen,
        errors=[],
    )


@router.post("/experiments/new", response_class=HTMLResponse, response_model=None)
def submit_experiment(
    request: Request, settings: SettingsDep, repo: RepoDep, yaml_text: str = Form(alias="yaml")
) -> Response:
    try:
        result = service.submit_text(repo, yaml_text, mode=settings.mode)
    except SpecError as exc:
        return render(
            request,
            "new.html",
            repo,
            settings,
            status_code=422,
            text=yaml_text,
            examples=list(examples(settings.mode)),
            chosen=None,
            errors=exc.errors,
        )
    return RedirectResponse(f"/experiments/{result.experiment_id}", status_code=303)


# ---- experiment page ----------------------------------------------------------------------


def resource_charts(
    repo: Repository, exp_id: int, runs: Sequence[RunRow], model: str | None
) -> dict[str, Any]:
    """GPU/host memory and utilisation over the runs of one model (or all), end to end."""
    chosen = [r for r in runs if r["attempt"] and (model is None or r["model"] == model)]
    chosen.sort(key=lambda r: (r["started_at"] or "", r["run_index"]))
    by_run: dict[int, list[Row]] = {}
    for s in repo.experiment_samples(exp_id):
        by_run.setdefault(s["run_id"], []).append(s)
    gpu_mem: list[tuple[float, float | None]] = []
    ram: list[tuple[float, float | None]] = []
    gpu_util: list[tuple[float, float | None]] = []
    cpu: list[tuple[float, float | None]] = []
    offset = 0.0
    for r in chosen:
        samples = by_run.get(r["id"], [])
        for s in samples:
            x = (offset + s["t_ms"]) / 1000
            gpu_mem.append((x, s["gpu_mem_mb"] / 1024 if s["gpu_mem_mb"] is not None else None))
            ram.append((x, s["ram_mb"] / 1024 if s["ram_mb"] is not None else None))
            gpu_util.append((x, s["gpu_util"]))
            cpu.append((x, s["cpu_util"]))
        offset += max(r["duration_ms"] or 0, samples[-1]["t_ms"] if samples else 0)
    which = model or "all models"
    memory = charts.line_chart(
        [charts.Series("GPU memory", gpu_mem, 1), charts.Series("Host RAM", ram, 2)],
        title=f"GPU memory and host RAM over the runs of {which}",
        x_label="run time (s, runs end to end)",
        y_label="GB",
    )
    util = charts.line_chart(
        [charts.Series("GPU utilisation", gpu_util, 1), charts.Series("CPU", cpu, 2)],
        title=f"GPU and CPU utilisation over the runs of {which}",
        x_label="run time (s, runs end to end)",
        y_label="%",
        y_max=100,
    )
    return {"memory": memory, "util": util, "runs": len(chosen)}


def bar_chart_if_useful(
    bars: list[charts.Bar], title: str, max_value: float | None = None
) -> Markup | None:
    """A bar chart needs at least two values to compare; the table carries the rest."""
    if sum(1 for b in bars if b.value is not None) < 2:
        return None
    return charts.bar_chart(bars, title=title, max_value=max_value)


def experiment_context(
    repo: Repository, settings: Settings, exp_id: int, model: str | None
) -> dict[str, Any]:
    exp = experiment_or_404(repo, exp_id, settings.mode)
    view = compare.load_view(repo, exp_id)
    models = list(dict.fromkeys(r["model"] for r in view.runs))
    if model not in models:
        model = None
    rows = view.rows
    tps_bars = [charts.Bar(r.title, r.gen_tps_median, fmt.number(r.gen_tps_median)) for r in rows]
    pass_bars = [
        charts.Bar(
            r.title, None if r.pass_rate is None else 100 * r.pass_rate, fmt.pct(r.pass_rate, 0)
        )
        for r in rows
    ]
    labels = compare.sweep_labels(view.runs)
    failures: dict[tuple[str, str], dict[str, Any]] = {}
    for run in view.runs:
        if run["status"] == lifecycle.FAILED:
            group = failures.setdefault(
                (run["error_type"], run["model"]),
                {"error_type": run["error_type"], "model": run["model"], "count": 0,
                 "run_id": run["id"], "hint": run["error_hint"]},
            )  # fmt: skip
            group["count"] += 1
    parent = repo.get_experiment(exp["parent_id"]) if exp["parent_id"] else None
    return {
        "exp": exp,
        "counts": repo.run_counts(exp_id),
        "active": exp["status"] in ACTIVE,
        "view": view,
        "rows": rows,
        "matrix": compare.matrix(view.runs, rows),
        "tps_chart": bar_chart_if_useful(tps_bars, "Median generation tokens per second"),
        "pass_chart": bar_chart_if_useful(pass_bars, "Pass rate", max_value=100),
        "failures": sorted(failures.values(), key=lambda g: -g["count"]),
        "has_checks": any(r.checked for r in rows),
        "resources": resource_charts(repo, exp_id, view.runs, model),
        "models": models,
        "model": model,
        "labels": labels,
        "parent": parent,
        "reruns": repo.reruns(exp_id),
        "repro": compare.reproducibility(repo, exp_id),
        "events": repo.events(exp_id),
        "fingerprint": view.fingerprint,
        "warned": sum(1 for r in view.runs if r["warning"]),
    }


@router.get("/experiments/{exp_id}", response_class=HTMLResponse)
def experiment_page(
    exp_id: int,
    request: Request,
    settings: SettingsDep,
    repo: RepoDep,
    model: str | None = None,
) -> HTMLResponse:
    ctx = experiment_context(repo, settings, exp_id, model)
    return render(request, "experiment.html", repo, settings, **ctx)


@router.get("/experiments/{exp_id}/body", response_class=HTMLResponse)
def experiment_body(
    exp_id: int,
    request: Request,
    settings: SettingsDep,
    repo: RepoDep,
    model: str | None = None,
) -> HTMLResponse:
    ctx = experiment_context(repo, settings, exp_id, model)
    return render(request, "_experiment_body.html", repo, settings, **ctx)


@router.post("/experiments/{exp_id}/rerun")
def rerun_form(exp_id: int, settings: SettingsDep, repo: RepoDep) -> RedirectResponse:
    experiment_or_404(repo, exp_id, settings.mode)
    result = service.rerun(repo, exp_id, mode=settings.mode)
    return RedirectResponse(f"/experiments/{result.experiment_id}", status_code=303)


@router.post("/experiments/{exp_id}/cancel")
def cancel_form(exp_id: int, settings: SettingsDep, repo: RepoDep) -> RedirectResponse:
    experiment_or_404(repo, exp_id, settings.mode)
    try:
        repo.request_cancel(exp_id)
    except ConflictError as exc:
        raise HTTPException(409, str(exc)) from exc
    return RedirectResponse(f"/experiments/{exp_id}", status_code=303)


# ---- run page --------------------------------------------------------------------------


@router.get("/runs/{run_id}", response_class=HTMLResponse)
def run_page(run_id: int, request: Request, settings: SettingsDep, repo: RepoDep) -> HTMLResponse:
    run = run_or_404(repo, run_id, settings.mode)
    exp = repo.get_experiment(run["experiment_id"])
    all_samples = repo.samples(run_id)
    samples = [s for s in all_samples if not s["baseline"]]
    baseline = next((s for s in all_samples if s["baseline"]), None)
    # The baseline (taken just before the request) is the chart's t = 0.
    plotted = ([baseline] if baseline is not None else []) + samples

    def series(column: str, scale: float = 1.0) -> list[tuple[float, float | None]]:
        return [
            (s["t_ms"] / 1000, s[column] / scale if s[column] is not None else None)
            for s in plotted
        ]

    memory = charts.line_chart(
        [charts.Series("GPU memory", series("gpu_mem_mb", 1024), 1),
         charts.Series("Host RAM", series("ram_mb", 1024), 2)],
        title="GPU memory and host RAM during the run",
        x_label="time since the run started (s)",
        y_label="GB",
    )  # fmt: skip
    util = charts.line_chart(
        [charts.Series("GPU utilisation", series("gpu_util"), 1),
         charts.Series("CPU", series("cpu_util"), 2)],
        title="GPU and CPU utilisation during the run",
        x_label="time since the run started (s)",
        y_label="%",
        y_max=100,
    )  # fmt: skip
    return render(
        request,
        "run.html",
        repo,
        settings,
        run=run,
        exp=exp,
        params=json.loads(run["params_json"]),
        expect=json.loads(run["expect_json"]) if run["expect_json"] else None,
        events=repo.events(exp["id"], run_id),
        memory=memory,
        util=util,
        samples=samples,
        baseline=baseline,
        active=run["status"] in ACTIVE,
    )


# ---- comparison and failures ----------------------------------------------------------------


@router.get("/compare", response_class=HTMLResponse)
def compare_page(
    request: Request, settings: SettingsDep, repo: RepoDep, ids: str | None = None
) -> HTMLResponse:
    raw = request.query_params.getlist("ids") if ids is not None else []
    try:
        id_list = [int(x) for part in raw for x in part.split(",") if x.strip()]
    except ValueError:
        id_list = []
    error = None
    result = None
    if not compare.MIN_COMPARE <= len(id_list) <= compare.MAX_COMPARE:
        error = f"Select 2 to 4 experiments to compare (selected: {len(id_list)})."
    else:
        for i in id_list:
            experiment_or_404(repo, i, settings.mode)
        try:
            result = compare.compare_experiments(repo, id_list, mode=settings.mode)
        except compare.CompareError as exc:
            error = str(exc)
    return render(
        request,
        "compare.html",
        repo,
        settings,
        status_code=422 if error else 200,
        error=error,
        c=result,
        ids=id_list,
    )


@router.get("/failures", response_class=HTMLResponse)
def failures_page(request: Request, settings: SettingsDep, repo: RepoDep) -> HTMLResponse:
    return render(
        request, "failures.html", repo, settings, groups=failure_groups(repo, settings.mode)
    )
