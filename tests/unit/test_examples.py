"""The example experiments are valid and share one prompt set across modes."""

from pathlib import Path

import pytest

from mrp.spec import ExperimentSpec, load_experiment

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
ALL = sorted(EXAMPLES.glob("*/*.yaml"))


def load(rel: str) -> ExperimentSpec:
    return load_experiment((EXAMPLES / rel).read_text())


@pytest.mark.parametrize("path", ALL, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_every_example_is_valid(path: Path) -> None:
    load_experiment(path.read_text())


def test_examples_exist() -> None:
    names = {f"{p.parent.name}/{p.name}" for p in ALL}
    assert {
        "demo/model-comparison.yaml",
        "demo/temperature-sweep.yaml",
        "demo/failure-investigation.yaml",
        "real/model-comparison.yaml",
        "real/temperature-sweep.yaml",
    } <= names


def prompt_set(spec: ExperimentSpec) -> list[tuple[str, str, str | None]]:
    return [(p.id, p.text, p.expect.model_dump_json() if p.expect else None) for p in spec.prompts]


def test_demo_and_real_share_the_prompt_set() -> None:
    demo = load("demo/model-comparison.yaml")
    real = load("real/model-comparison.yaml")
    assert prompt_set(demo) == prompt_set(real)
    assert demo.system_prompt == real.system_prompt
    assert [p.id for p in demo.prompts] == [
        "arithmetic",
        "fact",
        "date-extraction",
        "time-reasoning",
        "json-format",
        "summary",
    ]
    assert demo.prompts[-1].expect is None
    for sweep in ("demo/temperature-sweep.yaml", "real/temperature-sweep.yaml"):
        assert prompt_set(load(sweep)) == prompt_set(demo)


def test_failure_prompts_are_a_subset_of_the_shared_set() -> None:
    shared = prompt_set(load("demo/model-comparison.yaml"))
    assert set(prompt_set(load("demo/failure-investigation.yaml"))) <= set(shared)


def test_run_counts_of_the_demo() -> None:
    assert load("demo/model-comparison.yaml").run_count() == 72
    assert load("demo/temperature-sweep.yaml").run_count() == 54
    assert load("demo/failure-investigation.yaml").run_count() == 8
    assert load("real/model-comparison.yaml").run_count() == 72


def test_real_comparison_puts_the_largest_model_last() -> None:
    real = load("real/model-comparison.yaml")
    assert real.models[-1] == "qwen4:35b-a3b-q4_K_M"
    assert real.model_overrides["qwen4:35b-a3b-q4_K_M"] == {"keep_alive": "1m"}
    assert real.model_overrides["gpt-oss:20b"] == {"think": "low"}
    assert real.parameters["num_ctx"] == 4096
