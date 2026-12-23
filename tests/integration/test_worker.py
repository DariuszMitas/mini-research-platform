"""Worker loop in demo mode (`experiment-execution`, `execution-modes`, `resource-monitoring`)."""

import threading
from collections import Counter
from pathlib import Path

from typer.testing import CliRunner

from mrp import lifecycle
from mrp.backends.base import GenerationRequest
from mrp.cli import app
from mrp.db import connect
from mrp.repository import Repository
from tests.conftest import demo_worker, submit

SMALL = """
name: small
models: [sim/small-8b, sim/medium-24b]
system_prompt: You are a precise assistant.
prompts:
  - id: arithmetic
    text: What is 17 * 23? Answer with the number only.
    expect: {contains: "391"}
  - id: summary
    text: Summarise Ollama in one sentence.
parameters: {temperature: 0, seed: 42, max_tokens: 256}
repetitions: 2
"""

FIFTY = """
name: fifty
models: [sim/small-8b]
prompts:
  - {id: arithmetic, text: "What is 17 * 23?", expect: {contains: "391"}}
  - {id: fact, text: "Capital of Australia?"}
  - {id: date-extraction, text: "Date?"}
  - {id: time-reasoning, text: "Time?"}
  - {id: json-format, text: "JSON?"}
parameters: {temperature: 0.7, seed: 1}
repetitions: 10
"""


def test_demo_experiment_succeeds_with_metrics_and_samples(db_path: Path, repo: Repository) -> None:
    exp_id = submit(repo, SMALL)
    assert demo_worker(db_path).run(exit_when_idle=True) == 8

    exp = repo.get_experiment(exp_id)
    assert exp["status"] == lifecycle.SUCCEEDED
    assert exp["started_at"] and exp["finished_at"]
    runs = repo.runs(exp_id)
    assert {r["status"] for r in runs} == {lifecycle.SUCCEEDED}
    for r in runs:
        assert r["answer"]
        assert r["attempt"] == 1
        assert r["duration_ms"] > 0 and r["ttft_ms"] > 0 and r["ttft_ms"] <= r["duration_ms"]
        assert r["gen_tokens"] > 0 and r["gen_tps"] > 0 and r["prompt_tps"] > 0
        assert r["gpu_mem_peak_mb"] > 0 and r["ram_peak_mb"] > 0
        assert r["offload_share"] == 0 and r["model_size_mb"] > 0
        assert r["warning"] is None
        samples = repo.samples(r["id"])
        assert samples[0]["baseline"] == 1
        offsets = [s["t_ms"] for s in samples[1:]]
        assert offsets and offsets == sorted(offsets)
    by_prompt = {r["prompt_id"]: r["check_result"] for r in runs}
    assert by_prompt["summary"] is None and by_prompt["arithmetic"] in ("pass", "fail")
    # First run of each model is a cold start, the following ones are warm.
    cold = [(r["model"], r["cold_start"]) for r in runs]
    assert cold == [
        ("sim/small-8b", 1),
        ("sim/small-8b", 0),
        ("sim/small-8b", 0),
        ("sim/small-8b", 0),
        ("sim/medium-24b", 1),
        ("sim/medium-24b", 0),
        ("sim/medium-24b", 0),
        ("sim/medium-24b", 0),
    ]


def test_one_run_at_a_time(db_path: Path, repo: Repository) -> None:
    exp_id = submit(repo, SMALL)
    worker = demo_worker(db_path)
    seen: list[int] = []
    original = worker.backend.generate

    def spy(request: GenerationRequest, **kw):  # type: ignore[no-untyped-def]
        seen.append(repo.count_runs(lifecycle.RUNNING))
        return original(request, **kw)

    worker.backend.generate = spy  # type: ignore[method-assign]
    worker.run(exit_when_idle=True)
    assert seen == [1] * 8
    assert repo.get_experiment(exp_id)["status"] == lifecycle.SUCCEEDED


def test_queue_order(db_path: Path, repo: Repository) -> None:
    a, b = submit(repo, SMALL), submit(repo, SMALL)
    demo_worker(db_path).run(exit_when_idle=True)
    started = [
        (e["experiment_id"], e["run_id"])
        for e in repo.conn.execute(
            "SELECT experiment_id, run_id FROM events WHERE kind = 'run.running' ORDER BY id"
        )
    ]
    assert [x for x, _ in started] == [a] * 8 + [b] * 8
    a_runs = [r["id"] for r in repo.runs(a)]
    assert [r for x, r in started if x == a] == a_runs


def test_two_workers_execute_each_run_exactly_once(db_path: Path, repo: Repository) -> None:
    exp_id = submit(repo, FIFTY)
    calls: Counter[tuple[str, int]] = Counter()
    lock = threading.Lock()
    workers = [demo_worker(db_path, f"w{i}", speed=0.0005) for i in (1, 2)]
    for w in workers:
        original = w.backend.generate

        def counted(request: GenerationRequest, _orig=original, **kw):  # type: ignore[no-untyped-def]
            with lock:
                calls[(request.prompt_id, request.params["seed"])] += 1
            return _orig(request, **kw)

        w.backend.generate = counted  # type: ignore[method-assign]

    done: list[int] = []
    threads = [
        threading.Thread(target=lambda w=w: done.append(w.run(exit_when_idle=True)))
        for w in workers
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)

    assert len(calls) == 50 and set(calls.values()) == {1}
    assert sum(done) == 50
    assert all(n > 0 for n in done), f"both workers should take runs, got {done}"
    runs = repo.runs(exp_id)
    assert {r["status"] for r in runs} == {lifecycle.SUCCEEDED}
    running = Counter(
        r[0] for r in repo.conn.execute("SELECT run_id FROM events WHERE kind = 'run.running'")
    )
    assert len(running) == 50 and set(running.values()) == {1}


def _results(db_path: Path) -> list[tuple[object, ...]]:
    conn = connect(db_path)
    cols = [
        "model",
        "prompt_id",
        "seed",
        "status",
        "answer",
        "check_result",
        "duration_ms",
        "ttft_ms",
        "load_ms",
        "prompt_tokens",
        "gen_tokens",
        "gen_tps",
        "prompt_tps",
        "cold_start",
        "gpu_mem_peak_mb",
        "gpu_util_mean",
        "ram_peak_mb",
        "cpu_mean",
        "offload_share",
    ]
    rows = conn.execute(f"SELECT {', '.join(cols)} FROM runs ORDER BY run_index").fetchall()
    samples = conn.execute(
        "SELECT r.run_index, s.t_ms, s.gpu_util, s.gpu_mem_mb, s.cpu_util, s.ram_mb "
        "FROM resource_samples s JOIN runs r ON r.id = s.run_id "
        "ORDER BY r.run_index, s.baseline DESC, s.t_ms"
    ).fetchall()
    return [tuple(r) for r in rows] + [tuple(s) for s in samples]


def test_same_experiment_is_identical_in_two_databases(tmp_path: Path) -> None:
    text = Path("examples/demo/model-comparison.yaml").read_text()
    results = []
    for name, speed in (("a.db", 0.0), ("b.db", 0.0002)):
        path = tmp_path / name
        submit(Repository(connect(path)), text)
        demo_worker(path, speed=speed).run(exit_when_idle=True)
        results.append(_results(path))
    assert results[0] == results[1]
    assert len(results[0]) > 72


def test_cli_worker_processes_the_queue(cli_env: Path) -> None:
    runner = CliRunner()
    assert runner.invoke(app, ["submit", "examples/demo/temperature-sweep.yaml"]).exit_code == 0
    result = runner.invoke(app, ["worker", "--exit-when-idle"])
    assert result.exit_code == 0, result.output
    repo = Repository(connect(cli_env / "demo.db"))
    assert repo.get_experiment(1)["status"] == lifecycle.SUCCEEDED
    assert repo.workers() == []
