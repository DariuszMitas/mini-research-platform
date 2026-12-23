"""Dashboard pages and htmx fragments through `TestClient` (demo mode)."""

import json
import re
import time
from pathlib import Path

from fastapi.testclient import TestClient

from mrp.api import create_app
from mrp.backends.base import GenerationRequest, GenerationResult
from mrp.backends.simulated import SimulatedBackend, SimulatedMachine
from mrp.clock import Clock, VirtualClock
from mrp.config import Settings
from mrp.db import connect
from mrp.monitoring.simulated import SimulatedMonitor
from mrp.repository import Repository
from mrp.service import submit_text
from mrp.worker import Worker, WorkerConfig
from tests.conftest import drain

COMPARISON = Path("examples/demo/model-comparison.yaml").read_text()
SWEEP = Path("examples/demo/temperature-sweep.yaml").read_text()
FAILURES = Path("examples/demo/failure-investigation.yaml").read_text()
SMALL = """name: small
models: [sim/small-8b]
prompts:
  - {id: arithmetic, text: "What is 17 * 23?", expect: {contains: "391"}}
"""


def submit(client: TestClient, text: str) -> int:
    r = client.post("/experiments/new", data={"yaml": text}, follow_redirects=False)
    assert r.status_code == 303, r.text
    return int(r.headers["location"].rsplit("/", 1)[1])


def section(html: str, heading: str) -> str:
    """The HTML from an <h2> heading to the next one."""
    start = html.index(f"<h2>{heading}")
    end = html.find("<h2>", start + 4)
    return html[start : end if end > 0 else None]


# ---- 7.2 layout, header and list ---------------------------------------------------------


def test_list_shows_demo_labels_and_compare_checkboxes(client: TestClient) -> None:
    first = submit(client, COMPARISON)
    second = submit(client, SWEEP)
    html = client.get("/").text
    assert 'class="badge sim"' in html and ">DEMO<" in html and "SIMULATED" in html
    for exp_id in (first, second):
        assert f'name="ids" value="{exp_id}"' in html
        assert f'href="/experiments/{exp_id}"' in html
    assert 'action="/compare"' in html


def test_list_filters_by_status_and_name(client: TestClient, demo_settings: Settings) -> None:
    submit(client, COMPARISON)
    submit(client, FAILURES)
    drain(demo_settings)
    failed = client.get("/?status=partially_failed").text
    assert "failure-investigation" in failed and "model-comparison" not in failed
    named = client.get("/?q=model-comp").text
    assert "model-comparison" in named and "failure-investigation" not in named
    assert "match the filter" in client.get("/?q=nothing-like-this").text


def test_header_shows_queue_worker_and_simulated_gpu(client: TestClient) -> None:
    submit(client, SMALL)
    header = client.get("/fragments/header").text
    assert 'hx-trigger="every 2s"' in header
    assert re.search(r"<strong>1</strong> queued, <strong>0</strong> running", header)
    assert "offline" in header and "idle (simulated)" in header


def test_worker_list_shows_id_run_and_heartbeat_age(
    client: TestClient, demo_settings: Settings
) -> None:
    exp_id = submit(client, SMALL)
    repo = Repository(connect(demo_settings.db_path))
    now = time.time()
    repo.register_worker("busy-worker", "host", 11, now - 3)
    run = repo.claim_run("busy-worker", now - 3)
    assert run is not None and run["experiment_id"] == exp_id
    repo.register_worker("quiet-worker", "host", 12, now - 90)

    html = client.get("/").text
    workers = section(html, "Workers")
    assert 'hx-get="/fragments/workers"' in html
    busy = workers[
        workers.index("busy-worker") : workers.index("</tr>", workers.index("busy-worker"))
    ]
    assert (
        "online" in busy and f'href="/runs/{run["id"]}"' in busy and re.search(r"[34] s ago", busy)
    )
    quiet = workers[workers.index("quiet-worker") :]
    assert "offline" in quiet[: quiet.index("</tr>")] and "idle" in quiet[: quiet.index("</tr>")]
    assert client.get("/fragments/workers").text.startswith('<section id="workers"')


def test_header_shows_a_silent_worker_as_offline(
    client: TestClient, demo_settings: Settings
) -> None:
    submit(client, SMALL)
    repo = Repository(connect(demo_settings.db_path))
    repo.register_worker("silent", "host", 13, time.time() - 61)
    header = client.get("/fragments/header").text
    assert "offline" in header and "online" not in header
    assert re.search(r"<strong>1</strong> queued", header)


def test_real_mode_has_no_simulated_label(tmp_path: Path) -> None:
    settings = Settings.from_env({"MRP_MODE": "real", "MRP_DATA_DIR": str(tmp_path)})

    class NoGpu:
        gpu_available = False

    with TestClient(create_app(settings)) as client:
        client.app.state.monitor = NoGpu()  # type: ignore[attr-defined]
        html = client.get("/").text
    assert "SIMULATED" not in html and ">REAL<" in html and "metrics unavailable" in html


def test_user_text_is_escaped(client: TestClient) -> None:
    exp_id = submit(client, SMALL.replace("name: small", "name: small\ndescription: <b>x</b>"))
    for path in ("/", f"/experiments/{exp_id}"):
        html = client.get(path).text
        assert "<b>x</b>" not in html and "&lt;b&gt;x&lt;/b&gt;" in html


# ---- 7.3 experiment page --------------------------------------------------------------------


def test_experiment_page_sections(client: TestClient, demo_settings: Settings) -> None:
    exp_id = submit(client, COMPARISON)
    drain(demo_settings)
    html = client.get(f"/experiments/{exp_id}").text
    summary = section(html, "Summary per model")
    for model in ("sim/small-8b", "sim/medium-24b", "sim/moe-35b-q1", "sim/moe-35b-q4"):
        assert model in summary
    assert '100.0% <span class="muted">(15/15)</span>' in summary  # moe-35b-q4
    assert html.count('class="chart bar-chart"') == 2
    assert html.count('class="chart line-chart"') == 2
    matrix = section(html, "Prompts by model")
    assert "3/3" in matrix and "Canberra" in matrix
    assert "Rerun from snapshot" in html and "Cancel" not in html
    assert "hx-trigger" not in section(html, "Summary per model")
    assert "Environment fingerprint" in html and "Simulated GPU (24 GB)" in html
    assert "submitted with 72 runs" in section(html, "Timeline")
    assert "name: model-comparison" in section(html, "Configuration")
    runs = section(html, "Runs")
    assert len(set(re.findall(r'href="/runs/(\d+)"', runs))) == 72


def test_model_selection_limits_the_resource_charts(
    client: TestClient, demo_settings: Settings
) -> None:
    exp_id = submit(client, COMPARISON)
    drain(demo_settings)
    every = client.get(f"/experiments/{exp_id}").text
    one = client.get(f"/experiments/{exp_id}?model=sim/moe-35b-q4").text
    assert "72 runs placed end to end" in every and "18 runs placed end to end" in one
    assert "<strong>sim/moe-35b-q4</strong>" in one
    # An unknown model falls back to all models instead of an empty chart.
    assert "72 runs placed end to end" in client.get(f"/experiments/{exp_id}?model=x").text


def test_running_experiment_refreshes_and_can_be_cancelled(client: TestClient) -> None:
    exp_id = submit(client, SMALL)
    html = client.get(f"/experiments/{exp_id}").text
    assert f'hx-get="/experiments/{exp_id}/body"' in html and 'hx-trigger="every 2s"' in html
    body = client.get(f"/experiments/{exp_id}/body").text
    assert body.lstrip().startswith('<div id="exp-body"') and "<html" not in body
    row = client.get(f"/fragments/experiments/{exp_id}/row").text
    assert "every 2s" in row and "queued" in row
    r = client.post(f"/experiments/{exp_id}/cancel", follow_redirects=False)
    assert r.status_code == 303
    html = client.get(f"/experiments/{exp_id}").text
    assert "cancelled" in html and "every 2s" not in section(html, "Summary per model")
    assert client.post(f"/experiments/{exp_id}/cancel").status_code == 409


def test_rerun_pages_link_each_other(client: TestClient, demo_settings: Settings) -> None:
    original = submit(client, COMPARISON)
    drain(demo_settings)
    r = client.post(f"/experiments/{original}/rerun", follow_redirects=False)
    assert r.status_code == 303
    rerun = int(r.headers["location"].rsplit("/", 1)[1])
    drain(demo_settings)
    rerun_html = client.get(f"/experiments/{rerun}").text
    assert f'Rerun of <a href="/experiments/{original}">' in rerun_html
    assert f"/compare?ids={original}&amp;ids={rerun}" in rerun_html
    repro = section(rerun_html, f"Reproducibility against experiment {original}")
    assert "100.0%</strong> identical answers (72 of 72" in repro
    assert "No environment drift" in repro
    original_html = client.get(f"/experiments/{original}").text
    assert f'Reruns: <a href="/experiments/{rerun}">' in original_html


def test_samples_are_stored_while_a_run_executes(db_path: Path, repo: Repository) -> None:
    """The live view needs samples before the run's final transaction."""
    exp_id = submit_text(repo, SMALL, mode="demo").experiment_id
    seen: list[int] = []

    class Spy(SimulatedBackend):
        def generate(self, request: GenerationRequest, **kw: object) -> GenerationResult:
            result = super().generate(request, **kw)  # type: ignore[arg-type]
            (run,) = repo.runs(exp_id)
            seen.append(len(repo.samples(run["id"])))
            return result

    machine = SimulatedMachine()
    clock: Clock = VirtualClock(0.0)
    Worker(
        Repository(connect(db_path)),
        Spy(machine),
        SimulatedMonitor(machine),
        clock,
        WorkerConfig(mode="demo", worker_id="w1", flush_s=0.0),
    ).run(exit_when_idle=True)
    (run,) = repo.runs(exp_id)
    stored = repo.samples(run["id"])
    assert seen and seen[0] > 1  # baseline and samples taken during generation
    assert sum(s["baseline"] for s in stored) == 1
    times = [s["t_ms"] for s in stored if not s["baseline"]]
    assert times == sorted(times) and len(times) == len(set(times))  # no sample stored twice


# ---- 7.4 run, comparison and failures pages ------------------------------------------------


def test_failures_after_demo(client: TestClient, demo_settings: Settings) -> None:
    exp_id = submit(client, FAILURES)
    drain(demo_settings)
    html = client.get("/failures").text
    for error_type, model in (
        ("timeout", "sim/stalled-8b"),
        ("out_of_memory", "sim/huge-120b"),
        ("model_not_found", "sim/missing"),
    ):
        row = re.search(
            rf"{error_type}</span></td><td class=\"nowrap\">{re.escape(model)}</td>.*?</tr>",
            html,
            re.S,
        )
        assert row, error_type
        assert ">2<" in row.group(0) and f'href="/experiments/{exp_id}"' in row.group(0)
    assert "backend_unavailable" not in html  # the flaky model succeeded on retry
    page = client.get(f"/experiments/{exp_id}").text
    panel = page[page.index('id="failures"') : page.index("Summary per model")]
    assert "6 failed runs" in panel and "Use a smaller quantization" in panel


def test_failed_run_page_shows_the_error_first(
    client: TestClient, demo_settings: Settings, repo: Repository
) -> None:
    exp_id = submit(client, FAILURES)
    drain(demo_settings)
    oom = next(r for r in Repository(connect(demo_settings.db_path)).runs(exp_id)
               if r["error_type"] == "out_of_memory")  # fmt: skip
    html = client.get(f"/runs/{oom['id']}").text
    assert html.index('id="error-panel"') < html.index("<h2>Result")
    assert "model requires more system memory" in html and "Hint:" in html
    assert "Device-level GPU" in html and "GPU metrics unavailable" not in html


def test_run_page_without_gpu_metrics(client: TestClient, demo_settings: Settings) -> None:
    exp_id = submit(client, SMALL)
    drain(demo_settings)
    repo = Repository(connect(demo_settings.db_path))
    (run,) = repo.runs(exp_id)
    repo.conn.execute("UPDATE runs SET gpu_metrics = 0 WHERE id = ?", (run["id"],))
    repo.conn.commit()
    html = client.get(f"/runs/{run['id']}").text
    assert "GPU metrics unavailable" in html and "<pre>" in section(html, "Answer")


def test_comparison_page(client: TestClient, demo_settings: Settings) -> None:
    a = submit(client, COMPARISON)
    b = submit(client, SWEEP)
    drain(demo_settings)
    html = client.get(f"/compare?ids={a}&ids={b}").text
    config = section(html, "Configuration")
    assert "parameters.temperature" in config and "[0.0, 0.7, 1.2]" in config
    against = section(html, f"Experiment {b} against {a}")
    assert "18 of 18 matched runs" in against and "No environment drift" in against
    per_model = section(html, "Per model")
    assert "sim/moe-35b-q4" in per_model and "not in this experiment" in per_model


def test_completed_run_page_shows_request_and_result(
    client: TestClient, demo_settings: Settings
) -> None:
    exp_id = submit(client, SWEEP)
    drain(demo_settings)
    run = next(
        r
        for r in Repository(connect(demo_settings.db_path)).runs(exp_id)
        if r["repetition"] == 1 and r["prompt_id"] == "arithmetic"
    )
    html = client.get(f"/runs/{run['id']}").text
    assert f"seed {run['seed']}" in html and "attempt 1 of 2" in html
    assert run["prompt_text"] in section(html, "Request")
    assert re.search(r'"temperature": 0(\.0)?[,}]', section(html, "Request"))
    duration = section(html, "Result")
    assert "<dt>Duration</dt>" in duration and " ms</dd>" in duration
    assert run["answer"] in section(html, "Answer")


def test_rerun_page_shows_drift_and_differing_answers(
    client: TestClient, demo_settings: Settings
) -> None:
    original = submit(client, COMPARISON)
    drain(demo_settings)
    r = client.post(f"/experiments/{original}/rerun", follow_redirects=False)
    rerun = int(r.headers["location"].rsplit("/", 1)[1])
    drain(demo_settings)
    repo = Repository(connect(demo_settings.db_path))
    # The model was updated between the executions, and two answers changed.
    fp = json.loads(repo.get_experiment(rerun)["fingerprint_json"])
    old = fp["models"]["sim/small-8b"]["digest"]
    fp["models"]["sim/small-8b"]["digest"] = "sha256:" + "e" * 64
    changed = [r["id"] for r in repo.runs(rerun) if r["prompt_id"] == "summary"][:2]
    with repo.tx() as c:
        c.execute(
            "UPDATE experiments SET fingerprint_json = ? WHERE id = ?", (json.dumps(fp), rerun)
        )
        c.executemany("UPDATE runs SET answer = 'changed' WHERE id = ?", [(i,) for i in changed])
    repro = section(client.get(f"/experiments/{rerun}").text, "Reproducibility against")
    assert "environment drift" in repro and old in repro and "e" * 64 in repro
    assert "97.2%</strong> identical answers (70 of 72 matched runs)" in repro
    for run_id in changed:
        assert f'<a href="/runs/{run_id}">run {run_id}</a>' in repro


def test_comparison_page_shows_changes_per_model(
    client: TestClient, demo_settings: Settings
) -> None:
    a = submit(client, COMPARISON)
    b = submit(client, COMPARISON.replace("temperature: 0", "temperature: 1.2"))
    drain(demo_settings)
    per_model = section(client.get(f"/compare?ids={a}&ids={b}").text, "Per model")
    assert "Δ pass rate" in per_model and "Δ tokens/s" in per_model
    row_re = rf'<td><a href="/experiments/{b}">{b}</a></td>(.*?)</tr>'
    second_rows = re.findall(row_re, per_model, re.S)
    assert len(second_rows) == 4
    assert all(re.search(r"[+-]\d+\.\d pp|\+0\.0 pp", row) for row in second_rows)
    assert all(re.search(r"[+-]\d+(\.\d+)?%", row) for row in second_rows)


def test_comparison_refuses_wrong_selection(client: TestClient) -> None:
    ids = [submit(client, SMALL) for _ in range(5)]
    assert client.get(f"/compare?ids={ids[0]}").status_code == 422
    five = "&".join(f"ids={i}" for i in ids)
    r = client.get(f"/compare?{five}")
    assert r.status_code == 422 and "Select 2 to 4 experiments" in r.text
    assert client.get(f"/compare?ids={ids[0]}&ids=999").status_code == 404


# ---- 7.5 new-experiment form ----------------------------------------------------------------


def test_form_is_prefilled_from_an_example(client: TestClient) -> None:
    html = client.get("/experiments/new").text
    assert "name: model-comparison" in html and "<strong>model-comparison</strong>" in html
    sweep = client.get("/experiments/new?example=temperature-sweep").text
    assert "name: temperature-sweep" in sweep


def test_invalid_form_shows_field_errors(client: TestClient) -> None:
    bad = COMPARISON.replace("repetitions: 3", "repetitions: 0")
    r = client.post("/experiments/new", data={"yaml": bad})
    assert r.status_code == 422
    assert "<code>repetitions</code>" in r.text and "repetitions: 0" in r.text  # text kept
    broken = client.post("/experiments/new", data={"yaml": "name: [unclosed\n"})
    assert broken.status_code == 422 and "(line " in broken.text
    assert client.get("/api/experiments").json() == []


def test_valid_form_redirects_to_the_new_experiment(client: TestClient) -> None:
    exp_id = submit(client, SMALL)
    html = client.get(f"/experiments/{exp_id}").text
    assert "<h1>small" in html and "<strong>1 run:</strong> 1 queued" in html
