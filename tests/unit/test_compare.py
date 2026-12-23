"""Summaries, matrix and comparisons (`experiment-comparison`, `reproducibility`)."""

import json
from itertools import count
from pathlib import Path
from typing import Any

import pytest

from mrp import compare, service
from mrp.repository import Repository
from tests.conftest import demo_worker, submit

_ids = count(1)


def run(
    model: str = "m",
    prompt: str = "p",
    *,
    status: str = "succeeded",
    check: str | None = None,
    duration: float = 1000.0,
    ttft: float = 100.0,
    load: float = 10.0,
    cold: int = 0,
    tps: float = 50.0,
    rep: int = 0,
    params: dict[str, Any] | None = None,
    answer: str = "a",
) -> dict[str, Any]:
    return {
        "id": next(_ids),
        "model": model,
        "prompt_id": prompt,
        "params_json": json.dumps(params or {"temperature": 0, "seed": 42}),
        "repetition": rep,
        "status": status,
        "check_result": check if status == "succeeded" else None,
        "duration_ms": duration,
        "ttft_ms": ttft,
        "load_ms": load,
        "cold_start": cold,
        "gen_tps": tps if status == "succeeded" else None,
        "gpu_mem_peak_mb": 1000.0,
        "ram_peak_mb": 2000.0,
        "cpu_mean": 10.0,
        "offload_share": 0.0,
        "answer": answer if status == "succeeded" else None,
    }


def test_four_models_give_four_rows() -> None:
    runs = [run(m, p) for m in ("a", "b", "c", "d") for p in ("x", "y")]
    rows = compare.summarize(runs)
    assert [r.model for r in rows] == ["a", "b", "c", "d"]
    assert all(r.label == "" and r.runs == 2 for r in rows)


def test_model_overrides_do_not_split_rows() -> None:
    runs = [
        run("gpt", params={"temperature": 0, "think": "low", "seed": 1}),
        run("mistral", params={"temperature": 0, "think": False, "seed": 1}),
    ]
    assert [r.title for r in compare.summarize(runs)] == ["gpt", "mistral"]


def test_temperature_sweep_gives_one_row_per_temperature() -> None:
    runs = [
        run("s", p, params={"temperature": t, "seed": 42 + rep}, rep=rep)
        for t in (0, 0.7, 1.2)
        for p in ("x", "y")
        for rep in range(3)
    ]
    rows = compare.summarize(runs)
    assert [r.label for r in rows] == ["temperature=0", "temperature=0.7", "temperature=1.2"]
    assert all(r.runs == 6 for r in rows)


def test_pass_rate_leaves_out_unchecked_and_failed_runs() -> None:
    runs = [run(check="pass") for _ in range(12)]
    runs += [run(check="fail") for _ in range(3)]
    runs += [run(prompt="summary") for _ in range(3)]
    runs += [run(status="failed")]
    (row,) = compare.summarize(runs)
    assert (row.runs, row.succeeded, row.failed, row.checked, row.passed) == (19, 18, 1, 15, 12)
    assert row.pass_rate == 0.8


def test_cold_starts_are_kept_out_of_latency_medians() -> None:
    runs = [
        run(duration=50_000, ttft=48_000, load=47_000, cold=1),
        run(duration=4_000, ttft=300, load=20),
        run(duration=5_000, ttft=500, load=30),
    ]
    (row,) = compare.summarize(runs)
    assert row.duration_median_ms == 4_500
    assert row.ttft_median_ms == 400
    assert row.cold_load_median_ms == 47_000 and row.cold_starts == 1


def test_matrix_cell() -> None:
    runs = [
        run("m1", "time-reasoning", check=c, rep=i, answer=f"It arrives at {a}.")
        for i, (c, a) in enumerate([("pass", "17:15"), ("fail", "17:05"), ("pass", "17:15")])
    ]
    runs.append(run("m2", "time-reasoning", status="failed"))
    rows = compare.summarize(runs)
    m = compare.matrix(runs, rows)
    cell = m.cell("time-reasoning", rows[0])
    assert cell is not None
    assert cell.text == "2/3" and cell.run_ids == [r["id"] for r in runs[:3]]
    assert cell.answer_start == "It arrives at 17:15."
    other = m.cell("time-reasoning", rows[1])
    assert other is not None and other.text == "-" and other.failed == 1


def test_config_diff_lists_only_the_changed_field() -> None:
    a = {
        "name": "x",
        "parameters": {"temperature": 0, "seed": 42},
        "prompts": [{"id": "p", "text": "t"}],
    }
    b = {
        "name": "x",
        "parameters": {"temperature": 0.7, "seed": 42},
        "prompts": [{"id": "p", "text": "t"}],
    }
    (diff,) = compare.config_diff([a, b])
    assert diff.text == "parameters.temperature: 0 → 0.7"


def test_config_diff_of_prompts_by_id() -> None:
    a = {"prompts": [{"id": "p", "text": "old"}, {"id": "q", "text": "same"}]}
    b = {"prompts": [{"id": "p", "text": "new"}, {"id": "q", "text": "same"}]}
    assert [d.text for d in compare.config_diff([a, b])] == ['prompts.p.text: "old" → "new"']


def test_agreement_counts_identical_answers() -> None:
    a = [run("m", "p", rep=i, answer="391") for i in range(4)]
    b = [run("m", "p", rep=i, answer="391" if i else "381") for i in range(4)]
    agreement = compare.agreement(a, b)
    assert (agreement.matched, agreement.identical, agreement.share) == (4, 3, 0.75)
    assert agreement.differing[0].run_a == a[0]["id"]


# ---- through the repository ---------------------------------------------------------

ONE_MODEL = """
name: sweep-point
models: [sim/small-8b, sim/medium-24b]
prompts:
  - {{id: arithmetic, text: "What is 17 * 23?", expect: {{contains: "391"}}}}
  - {{id: fact, text: "Capital of Australia?", expect: {{regex: "(?i)canberra"}}}}
parameters: {{temperature: {t}, seed: 42}}
repetitions: 3
"""


def test_compare_two_experiments_side_by_side(db_path: Path, repo: Repository) -> None:
    a = submit(repo, ONE_MODEL.format(t=0))
    b = submit(repo, ONE_MODEL.format(t=0.7))
    demo_worker(db_path).run(exit_when_idle=True)
    c = compare.compare_experiments(repo, [a, b])
    assert [d.text for d in c.config_diff] == ["parameters.temperature: 0 → 0.7"]
    assert not c.same_config
    row = next(r for r in c.aligned if r.key == ("sim/small-8b", ""))
    first, second = row.rows
    assert first is not None and second is not None
    delta = row.deltas[1]
    assert delta is not None
    assert delta.pass_rate == pytest.approx(second.pass_rate - first.pass_rate)  # type: ignore[operator]
    assert delta.gen_tps == pytest.approx(second.gen_tps_median - first.gen_tps_median)  # type: ignore[operator]
    assert c.agreements[1] is not None and c.agreements[1].matched == 0  # parameters differ


@pytest.mark.parametrize("n", [1, 5])
def test_compare_refuses_fewer_than_two_or_more_than_four(repo: Repository, n: int) -> None:
    ids = [submit(repo, ONE_MODEL.format(t=0)) for _ in range(n)]
    with pytest.raises(compare.CompareError):
        compare.compare_experiments(repo, ids)


def test_rerun_of_a_demo_experiment_is_identical(db_path: Path, repo: Repository) -> None:
    d1 = submit(repo, Path("examples/demo/model-comparison.yaml").read_text())
    d4 = service.rerun(repo, d1, mode="demo").experiment_id
    demo_worker(db_path).run(exit_when_idle=True)
    c = compare.compare_experiments(repo, [d1, d4])
    assert c.same_config and c.config_diff == []
    agreement = c.agreements[1]
    assert agreement is not None and agreement.matched == 72 and agreement.share == 1.0
    for model in ("sim/small-8b", "sim/medium-24b", "sim/moe-35b-q1", "sim/moe-35b-q4"):
        assert agreement.model_share(model) == 1.0
    assert c.drift[1] == []


def test_reproducibility_summary_with_partly_different_answers(
    db_path: Path, repo: Repository
) -> None:
    r1 = submit(repo, Path("examples/demo/model-comparison.yaml").read_text())
    r2 = service.rerun(repo, r1, mode="demo").experiment_id
    demo_worker(db_path).run(exit_when_idle=True)
    changed = [r["id"] for r in repo.runs(r2)][:2]
    repo.conn.executemany(
        "UPDATE runs SET answer = 'different' WHERE id = ?", [(i,) for i in changed]
    )
    summary = compare.reproducibility(repo, r2)
    assert summary is not None and summary.original_id == r1
    assert (summary.agreement.identical, summary.agreement.matched) == (70, 72)
    assert f"{summary.agreement.share:.1%}" == "97.2%"
    assert sorted(d.run_b for d in summary.agreement.differing) == sorted(changed)
    assert set(summary.deltas) == {
        "sim/small-8b", "sim/medium-24b", "sim/moe-35b-q1", "sim/moe-35b-q4",
    }  # fmt: skip
    assert compare.reproducibility(repo, r1) is None
