"""Command-line interface: `mrp <command>`."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, NoReturn

import typer

from mrp import compare as compare_module
from mrp import export as export_module
from mrp import fmt, lifecycle, service
from mrp.config import ConfigError, Settings
from mrp.db import SchemaVersionError
from mrp.repository import ConflictError, NotFoundError, Repository, Row
from mrp.spec import SpecError, load_experiment

app = typer.Typer(
    help="Mini Research Platform: define, run, monitor and compare LLM experiments.",
    no_args_is_help=True,
    add_completion=False,
)


def settings() -> Settings:
    try:
        return Settings.from_env()
    except ConfigError as exc:
        fail(str(exc))


def repository(s: Settings) -> Repository:
    try:
        return service.open_repository(s)
    except SchemaVersionError as exc:
        fail(str(exc))


def fail(message: str, code: int = 1) -> NoReturn:
    typer.echo(f"error: {message}", err=True)
    raise typer.Exit(code)


def experiment(repo: Repository, exp_id: int, mode: str) -> Row:
    """The experiment, if it exists in this mode's data."""
    try:
        exp = repo.get_experiment(exp_id)
    except NotFoundError:
        exp = None
    if exp is None or exp["mode"] != mode:
        fail(f"experiment {exp_id} does not exist in {mode} mode")
    return exp


def mode_banner(mode: str) -> str:
    return "demo mode (SIMULATED results)" if mode == "demo" else "real mode"


@app.callback()
def main() -> None:
    """Mini Research Platform command group."""


@app.command()
def submit(
    file: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
) -> None:
    """Validate an experiment file and queue its runs."""
    s = settings()
    repo = repository(s)
    try:
        result = service.submit_text(repo, file.read_text(encoding="utf-8"), mode=s.mode)
    except SpecError as exc:
        typer.echo(f"error: {file} is not a valid experiment:", err=True)
        for err in exc.errors:
            typer.echo(f"  {err}", err=True)
        raise typer.Exit(2) from exc
    typer.echo(
        f"Submitted experiment {result.experiment_id} ({s.mode} mode): "
        f"{fmt.count(result.run_count, 'run')}, config {result.config_hash[:12]}"
    )


@app.command()
def worker(
    concurrency: Annotated[
        int, typer.Option(min=1, max=8, help="Runs executed at the same time.")
    ] = 1,
    exit_when_idle: Annotated[
        bool, typer.Option(help="Stop when no run is queued or running.")
    ] = False,
) -> None:
    """Execute queued runs. Stop with Ctrl+C; the current run finishes first."""
    from mrp import logs, runtime

    s = settings()
    repository(s)  # create or check the schema before the loops start
    logs.setup()
    done = runtime.run_workers(s, concurrency, exit_when_idle=exit_when_idle)
    typer.echo(f"Worker stopped after {fmt.count(done, 'run')}.", err=True)


@app.command()
def doctor(
    file: Annotated[
        Path | None,
        typer.Argument(exists=True, dir_okay=False, readable=True, help="Experiment to check."),
    ] = None,
) -> None:
    """Check the database, the inference server, the GPU and the models of an experiment."""
    from mrp import doctor as checks_module
    from mrp import runtime

    s = settings()
    spec = None
    if file is not None:
        try:
            spec = load_experiment(file.read_text(encoding="utf-8"))
        except SpecError as exc:
            typer.echo(f"error: {file} is not a valid experiment:", err=True)
            for err in exc.errors:
                typer.echo(f"  {err}", err=True)
            raise typer.Exit(2) from exc
    try:
        repo: Repository | None = service.open_repository(s)
    except Exception:
        repo = None
    adapters = runtime.adapters(s)
    typer.echo(f"mode: {s.mode}")
    result = checks_module.run_checks(s, repo, adapters.backend, adapters.monitor, spec)
    for check in result:
        typer.echo(check.line())
    raise typer.Exit(checks_module.exit_code(result))


@app.command("ls")
def list_experiments(
    status: Annotated[str | None, typer.Option(help="Only experiments with this status.")] = None,
    name: Annotated[str | None, typer.Option(help="Only names containing this text.")] = None,
    limit: Annotated[int, typer.Option(min=1, max=1000)] = 50,
) -> None:
    """List experiments, newest first."""
    s = settings()
    if status is not None and status not in lifecycle.EXPERIMENT_STATUSES:
        fail(
            f"unknown status {status!r}; use one of {', '.join(lifecycle.EXPERIMENT_STATUSES)}",
            code=2,
        )
    repo = repository(s)
    rows = []
    for exp in repo.list_experiments(s.mode, status=status, name=name, limit=limit):
        rows.append(
            [
                str(exp["id"]),
                exp["name"],
                exp["status"],
                fmt.counts(repo.run_counts(exp["id"])),
                fmt.short_ts(exp["created_at"]),
                fmt.span(exp["started_at"], exp["finished_at"]) if exp["started_at"] else fmt.DASH,
                exp["config_hash"][:12],
                str(exp["parent_id"] or ""),
            ]
        )
    typer.echo(f"{mode_banner(s.mode)}, {fmt.count(len(rows), 'experiment')}")
    if rows:
        headers = ["ID", "NAME", "STATUS", "RUNS", "SUBMITTED", "DURATION", "CONFIG", "RERUN OF"]
        typer.echo(fmt.table(headers, rows))


def summary_table(rows: list[compare_module.SummaryRow]) -> str:
    headers = ["MODEL", "RUNS", "OK", "PASS", "TTFT", "DURATION", "TOK/S", "COLD LOAD",
               "GPU PEAK", "RAM PEAK", "OFF GPU"]  # fmt: skip
    body = [
        [
            r.title,
            str(r.runs),
            str(r.succeeded),
            fmt.pct(r.pass_rate),
            fmt.ms(r.ttft_median_ms),
            fmt.ms(r.duration_median_ms),
            fmt.number(r.gen_tps_median),
            fmt.ms(r.cold_load_median_ms),
            fmt.mb(r.gpu_mem_peak_mb),
            fmt.mb(r.ram_peak_mb),
            fmt.pct(r.offload_share, 0),
        ]
        for r in rows
    ]
    return fmt.table(headers, body, indent="  ")


@app.command()
def show(exp_id: Annotated[int, typer.Argument(metavar="ID")]) -> None:
    """Show an experiment: status, per-model summary, failed runs with hints, reproducibility."""
    s = settings()
    repo = repository(s)
    exp = experiment(repo, exp_id, s.mode)
    view = compare_module.load_view(repo, exp_id)
    typer.echo(f"Experiment {exp_id}: {exp['name']}, {mode_banner(s.mode)}")
    runs = fmt.count(exp["run_total"], "run")
    typer.echo(
        f"Status {exp['status']}; {runs}: {fmt.counts(repo.run_counts(exp_id))}; "
        f"config {exp['config_hash'][:12]}"
    )
    typer.echo(
        f"Submitted {fmt.short_ts(exp['created_at'])}, started {fmt.short_ts(exp['started_at'])}, "
        f"finished {fmt.short_ts(exp['finished_at'])}"
    )
    if exp["parent_id"]:
        typer.echo(f"Rerun of experiment {exp['parent_id']}")
    reruns = [str(r["id"]) for r in repo.reruns(exp_id)]
    if reruns:
        typer.echo(f"Reruns: {', '.join(reruns)}")
    typer.echo("")
    typer.echo(summary_table(view.rows))

    failed = [r for r in view.runs if r["status"] == lifecycle.FAILED]
    if failed:
        typer.echo("")
        typer.echo(f"Failed runs ({len(failed)}):")
        for r in failed:
            typer.echo(
                f"  run {r['id']}  {r['model']}  {r['prompt_id']}  {r['error_type']} "
                f"(attempt {r['attempt']})"
            )
            typer.echo(f"    {r['error_message']}")
            typer.echo(f"    hint: {r['error_hint']}")

    warned = sum(1 for r in view.runs if r["warning"])
    if warned:
        typer.echo("")
        typer.echo(
            f"Warning on {warned} of {len(view.runs)} runs: the GPU was busy or other models "
            "were loaded when they started (see the run warnings)."
        )

    repro = compare_module.reproducibility(repo, exp_id)
    if repro is not None:
        typer.echo("")
        typer.echo(f"Against experiment {repro.original_id}:")
        for d in repro.drift:
            typer.echo(f"  drift: {d.field}: {d.old} -> {d.new}")
        a = repro.agreement
        if a.matched:
            typer.echo(f"  identical answers: {a.identical}/{a.matched} ({fmt.pct(a.share)})")
            for diff in a.differing[:10]:
                typer.echo(
                    f"    differs: {diff.model} {diff.prompt_id} repetition {diff.repetition} "
                    f"(runs {diff.run_a} and {diff.run_b})"
                )
        for title, delta in repro.deltas.items():
            if delta is not None:
                typer.echo(
                    f"  {title}: pass rate {fmt.signed_pct_points(delta.pass_rate)}, "
                    f"tokens/s {fmt.signed(delta.gen_tps)} ({fmt.signed(delta.gen_tps_pct)}%)"
                )


@app.command("compare")
def compare_command(
    ids: Annotated[list[int], typer.Argument(metavar="ID ID [ID [ID]]")],
) -> None:
    """Compare 2 to 4 experiments side by side."""
    s = settings()
    repo = repository(s)
    for i in ids:
        experiment(repo, i, s.mode)
    try:
        c = compare_module.compare_experiments(repo, ids, mode=s.mode)
    except compare_module.CompareError as exc:
        fail(str(exc), code=2)
    base = c.experiments[0]
    typer.echo(f"Comparison in {mode_banner(s.mode)}, against experiment {base.id}")
    for e in c.experiments:
        typer.echo(f"  {e.id}: {e.name}, {e.status}, config {e.config_hash[:12]}")
    typer.echo("")
    if c.same_config:
        typer.echo("Same configuration hash.")
    else:
        typer.echo("Configuration differences:")
        for d in c.config_diff:
            typer.echo(f"  {d.text}")
    for e, drift in zip(c.experiments[1:], c.drift[1:], strict=True):
        for item in drift:
            typer.echo(f"Drift in {e.id}: {item.field}: {item.old} -> {item.new}")
    typer.echo("")
    headers = ["MODEL", "EXPERIMENT", "RUNS", "PASS", "TOK/S", "TTFT", "GPU PEAK", "OFF GPU",
               "DIFF PASS", "DIFF TOK/S"]  # fmt: skip
    body = []
    for aligned in c.aligned:
        title = next(r for r in aligned.rows if r is not None).title
        for e, row, delta in zip(c.experiments, aligned.rows, aligned.deltas, strict=True):
            if row is None:
                body.append([title, str(e.id), "not run"] + [fmt.DASH] * 7)
                continue
            body.append(
                [
                    title,
                    str(e.id),
                    str(row.runs),
                    fmt.pct(row.pass_rate),
                    fmt.number(row.gen_tps_median),
                    fmt.ms(row.ttft_median_ms),
                    fmt.mb(row.gpu_mem_peak_mb),
                    fmt.pct(row.offload_share, 0),
                    fmt.signed_pct_points(delta.pass_rate) if delta else "",
                    f"{fmt.signed(delta.gen_tps)} ({fmt.signed(delta.gen_tps_pct)}%)"
                    if delta
                    else "",
                ]
            )
    typer.echo(fmt.table(headers, body))
    for e, a in zip(c.experiments[1:], c.agreements[1:], strict=True):
        if a is not None and a.matched:
            typer.echo("")
            typer.echo(
                f"Identical answers {base.id} vs {e.id}: {a.identical}/{a.matched} "
                f"({fmt.pct(a.share)})"
            )
            for model, (same, total) in a.per_model.items():
                typer.echo(f"  {model}: {same}/{total} ({fmt.pct(same / total)})")


@app.command()
def rerun(exp_id: Annotated[int, typer.Argument(metavar="ID")]) -> None:
    """Queue a new experiment from the stored snapshot of an experiment."""
    s = settings()
    repo = repository(s)
    experiment(repo, exp_id, s.mode)
    result = service.rerun(repo, exp_id, mode=s.mode)
    typer.echo(
        f"Submitted experiment {result.experiment_id} (rerun of {exp_id}, {s.mode} mode): "
        f"{fmt.count(result.run_count, 'run')}, config {result.config_hash[:12]}"
    )


@app.command()
def cancel(exp_id: Annotated[int, typer.Argument(metavar="ID")]) -> None:
    """Cancel a queued or running experiment."""
    s = settings()
    repo = repository(s)
    experiment(repo, exp_id, s.mode)
    try:
        n = repo.request_cancel(exp_id)
    except ConflictError as exc:
        fail(str(exc))
    running = repo.run_counts(exp_id).get(lifecycle.RUNNING, 0)
    note = "; the running run stops within 5 s" if running else ""
    typer.echo(f"Cancelled {fmt.count(n, 'queued run')} of experiment {exp_id}{note}.")


@app.command("export")
def export_command(
    exp_id: Annotated[int, typer.Argument(metavar="ID")],
    format: Annotated[str, typer.Option("--format", "-f", help="csv or json")] = "csv",
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="File to write; default stdout.")
    ] = None,
    stable: Annotated[
        bool,
        typer.Option(
            "--stable", help="Leave out identifiers and timestamps, to compare two executions."
        ),
    ] = False,
) -> None:
    """Export the runs of an experiment, one record per run."""
    if format not in ("csv", "json"):
        fail("--format must be csv or json", code=2)
    s = settings()
    repo = repository(s)
    experiment(repo, exp_id, s.mode)
    records = export_module.run_records(repo, exp_id, stable=stable)
    text = export_module.to_csv(records) if format == "csv" else export_module.to_json(records)
    if output is None:
        typer.echo(text, nl=False)
    else:
        output.write_text(text, encoding="utf-8")
        typer.echo(f"Wrote {fmt.count(len(records), 'run')} to {output}", err=True)


def dashboard_url(s: Settings) -> str:
    host = "127.0.0.1" if s.bind in ("0.0.0.0", "::") else s.bind
    return f"http://{host}:{s.port}/"


def run_server(s: Settings, *, worker: bool) -> None:
    import uvicorn

    from mrp import logs
    from mrp.api import create_app

    logs.setup(names=("mrp", "uvicorn", "uvicorn.error", "uvicorn.access"))
    typer.echo(f"Dashboard ({mode_banner(s.mode)}): {dashboard_url(s)}", err=True)
    uvicorn.run(create_app(s, start_worker=worker), host=s.bind, port=s.port, log_config=None)


@app.command()
def serve(
    worker: Annotated[
        bool, typer.Option("--worker", help="Also run a worker in the server process.")
    ] = False,
) -> None:
    """Serve the dashboard and the REST API on MRP_BIND:MRP_PORT."""
    s = settings()
    repository(s)
    run_server(s, worker=worker)


@app.command()
def demo(
    no_serve: Annotated[
        bool,
        typer.Option("--no-serve", help="Run the demo to the end, print a summary and check it."),
    ] = False,
) -> None:
    """Reset the demo database, submit the four demonstration experiments and run them."""
    import time

    from mrp import demo as demo_module
    from mrp.runtime import run_workers

    s = settings()
    try:
        demo_module.reset(s)
        repo = repository(s)
        ids = demo_module.submit_all(repo)
    except demo_module.DemoError as exc:
        fail(str(exc))
    typer.echo(mode_banner(s.mode))
    typer.echo(
        f"Recreated {s.db_path} and submitted "
        + ", ".join(f"D{i + 1} = experiment {exp_id}" for i, exp_id in enumerate(ids))
        + "."
    )
    if not no_serve:
        typer.echo(f"Open {dashboard_url(s)} to watch the runs. Stop with Ctrl+C.")
        run_server(s, worker=True)
        return

    started = time.monotonic()
    run_workers(s, exit_when_idle=True)
    elapsed = time.monotonic() - started
    rows = []
    for label, exp_id in zip(("D1", "D2", "D3", "D4"), ids, strict=True):
        exp = repo.get_experiment(exp_id)
        rows.append(
            [label, str(exp_id), exp["name"], exp["status"], fmt.counts(repo.run_counts(exp_id))]
        )
    typer.echo(fmt.table(["", "ID", "NAME", "STATUS", "RUNS"], rows))
    problems = demo_module.check(repo, ids)
    if problems:
        typer.echo("Demo self-check failed:", err=True)
        for problem in problems:
            typer.echo(f"  {problem}", err=True)
        raise typer.Exit(1)
    typer.echo(f"Demo self-check passed in {elapsed:.0f} s.")
